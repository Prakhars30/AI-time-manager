"""
tools.py — Tool / action layer for AI Day Planner

Sits between the LLM and the storage layer.
The LLM emits a JSON action block; dispatch() routes it here.
Results are returned as ToolResult objects (success flag + human-readable message).

Expected LLM action schema:
{
  "tool": "<tool_name>",
  "args": { ... }
}

Available tools:
  add_event       — create a calendar event
  update_event    — modify an existing event
  delete_event    — remove an event by id
  list_events     — list events in a time window
  add_task        — create a to-do task
  update_task     — modify a task (including marking done)
  delete_task     — remove a task
  list_tasks      — list open (or all) tasks
  add_reminder    — attach a reminder to an event or task
  get_context     — build a schedule summary for the LLM system prompt
"""

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, date
from typing import Any, Optional

from storage import Database

# ---------------------------------------------------------------------------
# Shared DB instance (single-user desktop app — one instance is fine)
# ---------------------------------------------------------------------------

db = Database()


# ---------------------------------------------------------------------------
# ToolResult — every tool returns one of these
# ---------------------------------------------------------------------------

@dataclass
class ToolResult:
    success: bool
    message: str                    # human-readable; shown in the GUI chat
    data: dict = field(default_factory=dict)  # optional structured payload

    def __str__(self):
        return self.message


# ---------------------------------------------------------------------------
# Date parsing helpers
# ---------------------------------------------------------------------------

# Tries dateparser if installed, falls back to common ISO formats.
def parse_dt(value: Any) -> Optional[datetime]:
    """
    Convert a string or datetime to a datetime object.
    Accepts ISO 8601 strings or natural-language strings via dateparser.
    """
    if value is None:
        return None
    if isinstance(value, datetime):
        return value

    value = str(value).strip()

    # Try ISO 8601 variants first (fast path)
    for fmt in (
        "%Y-%m-%dT%H:%M:%S.%f",   # with microseconds
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M",
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H:%M",
        "%Y-%m-%d",
    ):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            continue

    # Fall back to dateparser (pip install dateparser) if available
    try:
        import dateparser
        result = dateparser.parse(
            value,
            settings={
                "PREFER_DATES_FROM": "future",
                "RETURN_AS_TIMEZONE_AWARE": False,
            },
        )
        if result:
            return result
    except ImportError:
        pass

    raise ValueError(f"Cannot parse datetime: {value!r}")


def _require(args: dict, *keys: str):
    """Raise ValueError if any required key is missing from args."""
    missing = [k for k in keys if k not in args or args[k] is None]
    if missing:
        raise ValueError(f"Missing required argument(s): {', '.join(missing)}")


# ---------------------------------------------------------------------------
# Event tools
# ---------------------------------------------------------------------------

def add_event(args: dict) -> ToolResult:
    """
    Required: title, start_dt
    Optional: end_dt, all_day, notes, location, recurrence, reminder_minutes
    """
    try:
        _require(args, "title", "start_dt")
        title    = args["title"]
        start_dt = parse_dt(args["start_dt"])
        end_dt   = parse_dt(args.get("end_dt"))
        all_day  = bool(args.get("all_day", False))
        notes    = args.get("notes")
        location = args.get("location")
        recurrence = args.get("recurrence")

        # Default end time: 1 hour after start if not specified and not all-day
        if end_dt is None and not all_day:
            end_dt = start_dt + timedelta(hours=1)

        event_id = db.add_event(
            title=title,
            start_dt=start_dt,
            end_dt=end_dt,
            all_day=all_day,
            notes=notes,
            location=location,
            recurrence=recurrence,
        )

        # Optional: attach a reminder
        reminder_min = args.get("reminder_minutes")
        if reminder_min is not None:
            remind_at = start_dt - timedelta(minutes=int(reminder_min))
            db.add_reminder(
                entity_type="event",
                entity_id=event_id,
                remind_at=remind_at,
                message=f"Reminder: {title}",
            )

        when = _fmt_dt(start_dt, all_day)
        loc  = f" at {location}" if location else ""
        return ToolResult(
            success=True,
            message=f"Added \"{title}\" on {when}{loc}.",
            data={"event_id": event_id},
        )
    except Exception as e:
        return ToolResult(success=False, message=f"Could not add event: {e}")


def update_event(args: dict) -> ToolResult:
    """
    Required: event_id
    Optional: any event field to update
    """
    try:
        _require(args, "event_id")
        event_id = int(args.pop("event_id"))

        # Normalise datetimes in args before passing to db
        for key in ("start_dt", "end_dt"):
            if key in args:
                args[key] = parse_dt(args[key])

        ok = db.update_event(event_id, **args)
        if not ok:
            return ToolResult(success=False, message=f"No event found with id {event_id}.")

        event = db.get_event(event_id)
        return ToolResult(
            success=True,
            message=f"Updated \"{event['title']}\".",
            data={"event": event},
        )
    except Exception as e:
        return ToolResult(success=False, message=f"Could not update event: {e}")


def delete_event(args: dict) -> ToolResult:
    """Required: event_id"""
    try:
        _require(args, "event_id")
        event_id = int(args["event_id"])
        event = db.get_event(event_id)
        if not event:
            return ToolResult(success=False, message=f"No event found with id {event_id}.")

        db.delete_event(event_id)
        return ToolResult(
            success=True,
            message=f"Deleted \"{event['title']}\".",
            data={"deleted_id": event_id},
        )
    except Exception as e:
        return ToolResult(success=False, message=f"Could not delete event: {e}")


def list_events(args: dict) -> ToolResult:
    """
    Optional: start (ISO string), end (ISO string), limit (int)
    Defaults to the next 7 days.
    """
    try:
        start = parse_dt(args.get("start")) or datetime.now()
        end   = parse_dt(args.get("end"))   or (start + timedelta(days=7))
        limit = int(args.get("limit", 20))

        events = db.list_events(start=start, end=end, limit=limit)

        if not events:
            return ToolResult(
                success=True,
                message="No events found in that period.",
                data={"events": []},
            )

        lines = [_format_event(e) for e in events]
        return ToolResult(
            success=True,
            message="\n".join(lines),
            data={"events": events},
        )
    except Exception as e:
        return ToolResult(success=False, message=f"Could not list events: {e}")


# ---------------------------------------------------------------------------
# Task tools
# ---------------------------------------------------------------------------

def add_task(args: dict) -> ToolResult:
    """Required: title. Optional: due_dt, priority (1-3), notes, reminder_minutes"""
    try:
        _require(args, "title")
        title    = args["title"]
        due_dt   = parse_dt(args.get("due_dt"))
        priority = int(args.get("priority", 2))
        notes    = args.get("notes")

        task_id = db.add_task(title=title, due_dt=due_dt, priority=priority, notes=notes)

        reminder_min = args.get("reminder_minutes")
        if reminder_min is not None and due_dt:
            remind_at = due_dt - timedelta(minutes=int(reminder_min))
            db.add_reminder(
                entity_type="task",
                entity_id=task_id,
                remind_at=remind_at,
                message=f"Task due soon: {title}",
            )

        due_str = f", due {_fmt_dt(due_dt)}" if due_dt else ""
        priority_label = {1: "high", 2: "medium", 3: "low"}.get(priority, "medium")
        return ToolResult(
            success=True,
            message=f"Added task \"{title}\"{due_str} [{priority_label} priority].",
            data={"task_id": task_id},
        )
    except Exception as e:
        return ToolResult(success=False, message=f"Could not add task: {e}")


def update_task(args: dict) -> ToolResult:
    """Required: task_id. Optional: title, due_dt, priority, done, notes"""
    try:
        _require(args, "task_id")
        task_id = int(args.pop("task_id"))

        if "due_dt" in args:
            args["due_dt"] = parse_dt(args["due_dt"])

        ok = db.update_task(task_id, **args)
        if not ok:
            return ToolResult(success=False, message=f"No task found with id {task_id}.")

        task = db.get_task(task_id)
        verb = "Completed" if task.get("done") else "Updated"
        return ToolResult(
            success=True,
            message=f"{verb} task \"{task['title']}\".",
            data={"task": task},
        )
    except Exception as e:
        return ToolResult(success=False, message=f"Could not update task: {e}")


def delete_task(args: dict) -> ToolResult:
    """Required: task_id"""
    try:
        _require(args, "task_id")
        task_id = int(args["task_id"])
        task = db.get_task(task_id)
        if not task:
            return ToolResult(success=False, message=f"No task found with id {task_id}.")

        db.delete_task(task_id)
        return ToolResult(
            success=True,
            message=f"Deleted task \"{task['title']}\".",
            data={"deleted_id": task_id},
        )
    except Exception as e:
        return ToolResult(success=False, message=f"Could not delete task: {e}")


def list_tasks(args: dict) -> ToolResult:
    """Optional: include_done (bool), priority (1/2/3)"""
    try:
        include_done = bool(args.get("include_done", False))
        priority     = args.get("priority")
        if priority is not None:
            priority = int(priority)

        tasks = db.list_tasks(include_done=include_done, priority=priority)

        if not tasks:
            label = "No tasks" if include_done else "No open tasks"
            return ToolResult(success=True, message=f"{label} found.", data={"tasks": []})

        lines = [_format_task(t) for t in tasks]
        return ToolResult(
            success=True,
            message="\n".join(lines),
            data={"tasks": tasks},
        )
    except Exception as e:
        return ToolResult(success=False, message=f"Could not list tasks: {e}")


# ---------------------------------------------------------------------------
# Reminder tool
# ---------------------------------------------------------------------------

def add_reminder(args: dict) -> ToolResult:
    """Required: entity_type, entity_id, remind_at. Optional: message"""
    try:
        _require(args, "entity_type", "entity_id", "remind_at")
        rid = db.add_reminder(
            entity_type=args["entity_type"],
            entity_id=int(args["entity_id"]),
            remind_at=parse_dt(args["remind_at"]),
            message=args.get("message"),
        )
        return ToolResult(
            success=True,
            message=f"Reminder set for {args['remind_at']}.",
            data={"reminder_id": rid},
        )
    except Exception as e:
        return ToolResult(success=False, message=f"Could not add reminder: {e}")


# ---------------------------------------------------------------------------
# Context builder — injects schedule into the LLM system prompt
# ---------------------------------------------------------------------------

def get_context(args: dict = {}) -> ToolResult:
    """
    Build a compact schedule summary to inject into the LLM system prompt.
    Covers today + the next 3 days and all open tasks.
    """
    now   = datetime.now()
    today = date.today()
    end   = datetime(today.year, today.month, today.day) + timedelta(days=4)

    events = db.list_events(start=now, end=end, limit=30)
    tasks  = db.list_tasks(include_done=False)

    lines = [
        f"Current date/time: {now.strftime('%A, %Y-%m-%d %H:%M')}",
        "",
        "=== Upcoming events (next 4 days) ===",
    ]

    if events:
        lines += [_format_event(e) for e in events]
    else:
        lines.append("  (none)")

    lines += ["", "=== Open tasks ==="]
    if tasks:
        lines += [_format_task(t) for t in tasks]
    else:
        lines.append("  (none)")

    return ToolResult(success=True, message="\n".join(lines), data={"events": events, "tasks": tasks})


# ---------------------------------------------------------------------------
# Dispatcher — routes LLM JSON action to the right function
# ---------------------------------------------------------------------------

TOOL_MAP = {
    "add_event":    add_event,
    "update_event": update_event,
    "delete_event": delete_event,
    "list_events":  list_events,
    "add_task":     add_task,
    "update_task":  update_task,
    "delete_task":  delete_task,
    "list_tasks":   list_tasks,
    "add_reminder": add_reminder,
    "get_context":  get_context,
}


def dispatch(action: dict | str) -> ToolResult:
    """
    Parse an LLM action (dict or raw JSON string) and call the right tool.

    Expected shape:
        {"tool": "add_event", "args": {"title": "...", "start_dt": "..."}}
    """
    try:
        if isinstance(action, str):
            action = _extract_json(action)

        tool_name = action.get("tool", "").strip()
        args      = dict(action.get("args", {}))

        if tool_name not in TOOL_MAP:
            return ToolResult(
                success=False,
                message=f"Unknown tool \"{tool_name}\". Available: {', '.join(TOOL_MAP)}.",
            )

        return TOOL_MAP[tool_name](args)

    except json.JSONDecodeError as e:
        return ToolResult(success=False, message=f"Could not parse action JSON: {e}")
    except Exception as e:
        return ToolResult(success=False, message=f"Dispatch error: {e}")


def extract_action(llm_response: str) -> Optional[dict]:
    """
    Scan an LLM response for an embedded JSON action block.
    Returns the parsed dict, or None if no action block is found.

    The LLM is prompted to wrap actions in <action>...</action> tags:
        <action>{"tool": "add_event", "args": {...}}</action>
    """
    match = re.search(r"<action>(.*?)</action>", llm_response, re.DOTALL)
    if not match:
        return None
    try:
        return json.loads(match.group(1).strip())
    except json.JSONDecodeError:
        return None


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _format_event(e: dict) -> str:
    start = e.get("start_dt", "")
    end   = e.get("end_dt", "")
    loc   = f" @ {e['location']}" if e.get("location") else ""
    try:
        start_dt = datetime.strptime(start[:16], "%Y-%m-%dT%H:%M")
        end_dt   = datetime.strptime(end[:16],   "%Y-%m-%dT%H:%M") if end else None
        time_str = start_dt.strftime("%a %b %-d, %-I:%M %p")
        if end_dt:
            time_str += f"–{end_dt.strftime('%-I:%M %p')}"
    except (ValueError, KeyError):
        time_str = start
    return f"  [{e['id']}] {e['title']}{loc}  —  {time_str}"


def _format_task(t: dict) -> str:
    priority_label = {1: "!", 2: "·", 3: "○"}.get(t.get("priority", 2), "·")
    due = ""
    if t.get("due_dt"):
        try:
            due_dt = datetime.strptime(t["due_dt"][:10], "%Y-%m-%d")
            due = f"  (due {due_dt.strftime('%a %b %-d')})"
        except ValueError:
            due = f"  (due {t['due_dt']})"
    done = "✓ " if t.get("done") else ""
    return f"  [{t['id']}] {priority_label} {done}{t['title']}{due}"


def _fmt_dt(dt: Optional[datetime], all_day: bool = False) -> str:
    if dt is None:
        return ""
    if all_day:
        return dt.strftime("%A, %B %-d")
    return dt.strftime("%A, %B %-d at %-I:%M %p")


def _extract_json(text: str) -> dict:
    """Extract the first JSON object from a string."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise json.JSONDecodeError("No JSON object found", text, 0)
    return json.loads(match.group())


# ---------------------------------------------------------------------------
# Smoke test  (python tools.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    from datetime import timedelta

    print("=== Context ===")
    print(get_context())

    print("\n=== Add event via dispatch ===")
    result = dispatch({
        "tool": "add_event",
        "args": {
            "title": "Dentist appointment",
            "start_dt": (datetime.now() + timedelta(days=1)).replace(hour=10, minute=0, second=0, microsecond=0).isoformat(),
            "reminder_minutes": 30,
        },
    })
    print(result)

    print("\n=== Add task via dispatch ===")
    result = dispatch({
        "tool": "add_task",
        "args": {
            "title": "Pick up prescription",
            "due_dt": (datetime.now() + timedelta(days=2)).date().isoformat(),
            "priority": 1,
        },
    })
    print(result)

    print("\n=== List events ===")
    print(dispatch({"tool": "list_events", "args": {}}))

    print("\n=== List tasks ===")
    print(dispatch({"tool": "list_tasks", "args": {}}))

    print("\n=== Extract action from LLM response ===")
    fake_llm = 'Sure! I\'ll add that. <action>{"tool": "add_event", "args": {"title": "Yoga", "start_dt": "2025-05-15T07:00:00"}}</action>'
    action = extract_action(fake_llm)
    print("Extracted:", action)
    print("Dispatched:", dispatch(action))