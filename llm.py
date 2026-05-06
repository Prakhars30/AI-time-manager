"""
llm.py — LLM Orchestration layer for AI Day Planner

Responsibilities:
  - Build the system prompt (with live schedule context injected)
  - Manage rolling conversation history
  - Stream responses from Ollama
  - Detect <action> blocks, dispatch them, and feed results back to the model

Usage:
    from llm import Planner

    planner = Planner(model="llama3.2")

    # Non-streaming
    response = planner.chat("Add a dentist appointment Friday at 2pm")
    print(response.text)

    # Streaming (GUI usage)
    for chunk in planner.chat_stream("What's on my schedule today?"):
        print(chunk, end="", flush=True)
"""

import json
import re
from collections.abc import Generator
from dataclasses import dataclass, field
from datetime import datetime
from typing import Callable, Optional

import ollama  # pip install ollama

from tools import dispatch, extract_action, get_context, ToolResult


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DEFAULT_MODEL   = "Qwen2.5:7b"
MAX_HISTORY     = 20       # max messages kept in rolling window (excluding system)
MAX_RETRIES     = 2        # action-dispatch retries before giving up


# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_TEMPLATE = """\
You are a helpful AI day planner and scheduling assistant.
You help the user manage their calendar events, tasks, and reminders.

Today is {datetime_now}.

{schedule_context}

## How to perform calendar actions

When the user asks you to create, update, delete, or list events/tasks/reminders,
respond naturally AND embed a single JSON action block using this exact format:

<action>{{"tool": "<tool_name>", "args": {{...}}}}</action>

Available tools and their arguments:

add_event
  Required: title (str), start_dt (ISO 8601 datetime)
  Optional: end_dt, all_day (bool), notes, location,
            recurrence ({{"freq": "daily|weekly|monthly", "days": ["Mon","Tue"]}}),
            reminder_minutes (int)

update_event
  Required: event_id (int)
  Optional: title, start_dt, end_dt, all_day, notes, location

delete_event
  Required: event_id (int)

list_events
  Optional: start (ISO datetime), end (ISO datetime), limit (int)

add_task
  Required: title (str)
  Optional: due_dt (ISO date or datetime), priority (1=high 2=medium 3=low),
            notes, reminder_minutes (int)

update_task
  Required: task_id (int)
  Optional: title, due_dt, priority, done (bool), notes

delete_task
  Required: task_id (int)

list_tasks
  Optional: include_done (bool), priority (int)

add_reminder
  Required: entity_type ("event"|"task"), entity_id (int), remind_at (ISO datetime)
  Optional: message (str)

## Rules

- Always use ISO 8601 format for all dates and times (e.g. "2026-05-10T14:00:00").
- Infer the year/date from the current date shown above when the user says things
  like "Friday", "next week", "tomorrow".
- Emit at most ONE <action> block per response.
- If the user's intent is unclear, ask a clarifying question — do not guess.
- After an action succeeds, confirm it naturally in your reply.
- For purely conversational questions (no scheduling needed), reply normally
  without any <action> block.
- Keep replies concise. Bullet points are fine for listing events.
"""


def build_system_prompt() -> str:
    """Build a fresh system prompt with the current date and live schedule."""
    now = datetime.now().strftime("%A, %Y-%m-%d %H:%M")
    context_result = get_context()
    return SYSTEM_PROMPT_TEMPLATE.format(
        datetime_now=now,
        schedule_context=context_result.message,
    )


# ---------------------------------------------------------------------------
# Response dataclass
# ---------------------------------------------------------------------------

@dataclass
class PlannerResponse:
    text: str                           # display text (action tags stripped)
    action: Optional[dict] = None       # parsed action, if any
    tool_result: Optional[ToolResult] = None
    raw: str = ""                       # full raw LLM output


# ---------------------------------------------------------------------------
# Main Planner class
# ---------------------------------------------------------------------------

class Planner:
    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        on_tool_call: Optional[Callable[[str, ToolResult], None]] = None,
    ):
        """
        model       — Ollama model name (must be pulled already)
        on_tool_call — optional callback(tool_name, result) fired after each action
        """
        self.model       = model
        self.on_tool_call = on_tool_call
        self._history: list[dict] = []   # {"role": "user"|"assistant", "content": "..."}

    # -----------------------------------------------------------------------
    # Public API
    # -----------------------------------------------------------------------

    def chat(self, user_message: str) -> PlannerResponse:
        """
        Send a message and return a complete PlannerResponse.
        Handles the action dispatch loop internally.
        """
        self._push_history("user", user_message)
        messages = self._build_messages()

        raw = self._call_ollama(messages)
        return self._handle_response(raw)

    def chat_stream(self, user_message: str) -> Generator[str, None, PlannerResponse]:
        """
        Stream token chunks to the caller, suppressing any <action>...</action> block.

        Usage in the GUI:
            for chunk in planner.chat_stream("Remind me about yoga tomorrow"):
                text_widget.insert(chunk)

        The generator's return value (StopIteration.value) is the full PlannerResponse.
        """
        self._push_history("user", user_message)
        messages = self._build_messages()

        raw_chunks: list[str] = []
        buffer = ""       # holds partial text while we watch for <action> start
        in_action = False # True once we've seen <action> but not yet </action>

        stream = ollama.chat(model=self.model, messages=messages, stream=True)
        for chunk in stream:
            token = chunk["message"]["content"]
            raw_chunks.append(token)
            buffer += token

            if in_action:
                # Swallow tokens until we find the closing tag
                if "</action>" in buffer:
                    after = buffer.split("</action>", 1)[1]
                    buffer = after
                    in_action = False
                    if buffer:
                        yield buffer
                        buffer = ""
            else:
                if "<action>" in buffer:
                    # Yield text before the tag, then enter action-suppression mode
                    before, _ = buffer.split("<action>", 1)
                    if before:
                        yield before
                    buffer = ""
                    in_action = True
                elif len(buffer) > 12:
                    # Safe to yield — no partial "<action" hiding at the tail
                    safe = buffer[:-12]
                    yield safe
                    buffer = buffer[-12:]

        # Flush any remaining buffered text
        if buffer and not in_action:
            yield buffer

        raw = "".join(raw_chunks)
        result = self._handle_response(raw, already_in_history=False)
        return result

    def reset(self):
        """Clear conversation history (keeps system prompt fresh on next call)."""
        self._history.clear()

    @property
    def history(self) -> list[dict]:
        return list(self._history)

    # -----------------------------------------------------------------------
    # Internal: message construction
    # -----------------------------------------------------------------------

    def _build_messages(self) -> list[dict]:
        """Assemble [system] + rolling history for the Ollama call."""
        system = {"role": "system", "content": build_system_prompt()}
        return [system] + self._history

    def _push_history(self, role: str, content: str):
        self._history.append({"role": role, "content": content})
        # Trim oldest pairs if we exceed the window
        while len(self._history) > MAX_HISTORY:
            self._history.pop(0)

    # -----------------------------------------------------------------------
    # Internal: Ollama call (non-streaming)
    # -----------------------------------------------------------------------

    def _call_ollama(self, messages: list[dict]) -> str:
        response = ollama.chat(model=self.model, messages=messages, stream=False)
        return response["message"]["content"]

    # -----------------------------------------------------------------------
    # Internal: action dispatch loop
    # -----------------------------------------------------------------------

    def _handle_response(self, raw: str, already_in_history: bool = True) -> PlannerResponse:
        """
        Parse the raw LLM response, dispatch any action, and store in history.
        If an action is found, feed its result back for a follow-up reply.
        """
        action = extract_action(raw)
        tool_result: Optional[ToolResult] = None

        if action:
            tool_result = dispatch(action)

            if self.on_tool_call:
                self.on_tool_call(action.get("tool", ""), tool_result)

            # Strip the <action> block from the assistant's visible text
            display_text = _strip_action(raw).strip()

            # Store the assistant turn (without the action block)
            if not already_in_history:
                self._push_history("assistant", display_text)
            else:
                # Replace the last push (which was the raw text) with cleaned version
                if self._history and self._history[-1]["role"] == "user":
                    self._push_history("assistant", display_text)

            # Feed the tool result back so the model can confirm naturally
            follow_up = self._follow_up(action, tool_result)
            if follow_up:
                display_text = follow_up

            return PlannerResponse(
                text=display_text,
                action=action,
                tool_result=tool_result,
                raw=raw,
            )

        # No action — plain conversational reply
        display_text = raw.strip()
        if not already_in_history:
            self._push_history("assistant", display_text)
        else:
            if self._history and self._history[-1]["role"] == "user":
                self._push_history("assistant", display_text)

        return PlannerResponse(text=display_text, raw=raw)

    def _follow_up(self, action: dict, result: ToolResult) -> Optional[str]:
        """
        After dispatching an action, do one more (non-streaming) Ollama call
        so the model can confirm the outcome in natural language.
        Returns the follow-up text, or None if the original text is fine.
        """
        # If the action failed, always ask the model to explain
        # If it succeeded and the model already wrote a good confirmation, skip
        if result.success and not _needs_follow_up(action):
            return None

        # Tell the model what happened
        outcome = "succeeded" if result.success else "failed"
        tool_note = (
            f"[Tool call {outcome}: {result.message}. "
            "Please confirm this to the user in one sentence.]"
        )
        messages = self._build_messages() + [{"role": "user", "content": tool_note}]

        try:
            reply = self._call_ollama(messages)
            reply = _strip_action(reply).strip()
            self._push_history("assistant", reply)
            return reply
        except Exception:
            # Fall back to the tool result message directly
            return result.message


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _strip_action(text: str) -> str:
    """Remove <action>...</action> blocks from LLM output."""
    return re.sub(r"<action>.*?</action>", "", text, flags=re.DOTALL).strip()


def _needs_follow_up(action: dict) -> bool:
    """
    Heuristic: list/get actions rarely need a follow-up call because
    the model usually weaves the results into its reply.
    Write/delete actions benefit from a confirmation sentence.
    """
    write_tools = {"add_event", "update_event", "delete_event",
                   "add_task", "update_task", "delete_task", "add_reminder"}
    return action.get("tool") in write_tools


# ---------------------------------------------------------------------------
# CLI smoke test  (python llm.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    model = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_MODEL
    print(f"Using model: {model}\n")

    def on_tool(tool_name: str, result: ToolResult):
        status = "✓" if result.success else "✗"
        print(f"\n  [{status} tool:{tool_name}] {result.message}\n")

    planner = Planner(model=model, on_tool_call=on_tool)

    prompts = [
        "What's on my schedule today?",
        "Add a team standup tomorrow at 9am",
        "Remind me to review the report on Friday at 3pm",
        "What tasks do I have open?",
    ]

    for prompt in prompts:
        print(f"User: {prompt}")
        print("Assistant: ", end="", flush=True)

        for chunk in planner.chat_stream(prompt):
            print(chunk, end="", flush=True)

        print("\n" + "-" * 60)