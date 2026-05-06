"""
AI Day Planner — GUI
Minimal tkinter interface with macOS native STT + TTS.

Dependencies:
    pip install pyobjc-framework-Speech pyobjc-framework-AVFoundation
    (Ollama must be running locally)

On first run macOS will prompt for microphone + speech recognition permission.
"""

import tkinter as tk
from tkinter import ttk
import threading
import subprocess
import datetime

from llm import Planner
from storage import Database
from tools import ToolResult

# ── optional imports (fail gracefully if pyobjc not installed yet) ───────────
try:
    from Speech import (
        SFSpeechRecognizer,
        SFSpeechAudioBufferRecognitionRequest,
    )
    from AVFoundation import AVAudioEngine
    import Foundation
    from Foundation import NSRunLoop, NSDate
    MAC_STT_AVAILABLE = True
except ImportError:
    MAC_STT_AVAILABLE = False

# ── colour palette ───────────────────────────────────────────────────────────
C = {
    "bg":        "#111111",
    "panel":     "#1a1a1a",
    "input_bg":  "#222222",
    "border":    "#2e2e2e",
    "accent":    "#6c8ef2",
    "accent_dk": "#4a6bdb",
    "text":      "#e0e0e0",
    "text_dim":  "#666666",
    "text_mute": "#3a3a3a",
    "user_msg":  "#1c2340",
    "bot_msg":   "#1a1a1a",
    "mic_on":    "#e05555",
    "mic_off":   "#2e2e2e",
    "tag_bg":    "#1e2e1e",
}


# ════════════════════════════════════════════════════════════════════════════
#  STT  (macOS SFSpeechRecognizer — same engine as Siri dictation)
# ════════════════════════════════════════════════════════════════════════════
class MacSTT:
    """
    Streaming speech recognition using macOS SFSpeechRecognizer.

    • Partial results update the input box in real time as you speak.
    • Final result is committed automatically when you click mic again.
    • on_partial(text) — called on every interim transcription update.
    • on_final(text)   — called once when recognition task ends.
    """

    LOCALE = "en-US"   # change to e.g. "hi-IN" for Hindi, "fr-FR" for French

    def __init__(self):
        self._recognizer = None
        self._engine     = None
        self._request    = None
        self._task       = None
        self._authorised = False
        self._on_partial = None
        self._on_final   = None

    # ── permission ───────────────────────────────────────────────────────────

    def request_permission(self, callback=None):
        """
        Ask macOS for speech recognition access (triggers system dialog).
        Call once at startup; result is remembered by the OS.
        """
        if not MAC_STT_AVAILABLE:
            return

        def handler(status):
            # status 1 == SFSpeechRecognizerAuthorizationStatusAuthorized
            self._authorised = (status == 1)
            if callback:
                callback(self._authorised)

        SFSpeechRecognizer.requestAuthorization_(handler)

    # ── recording ────────────────────────────────────────────────────────────

    def start(self, on_partial=None, on_final=None):
        """Begin listening. Partial results stream via on_partial(text)."""
        if not MAC_STT_AVAILABLE:
            return

        self._on_partial = on_partial
        self._on_final   = on_final

        locale = Foundation.NSLocale.localeWithLocaleIdentifier_(self.LOCALE)
        self._recognizer = SFSpeechRecognizer.alloc().initWithLocale_(locale)
        self._engine     = AVAudioEngine.alloc().init()
        self._request    = SFSpeechAudioBufferRecognitionRequest.alloc().init()

        # stream partial results so the input box updates while you talk
        self._request.setShouldReportPartialResults_(True)

        # pipe mic audio into the recognition request
        input_node = self._engine.inputNode()
        fmt = input_node.outputFormatForBus_(0)
        input_node.installTapOnBus_bufferSize_format_block_(
            0, 1024, fmt,
            lambda buf, _when: self._request.appendAudioPCMBuffer_(buf),
        )

        error_ptr = Foundation.NSMutableArray.alloc().init()  # unused, just a placeholder
        self._engine.startAndReturnError_(None)

        def _result_handler(result, error):
            if result is None:
                return
            text = result.bestTranscription().formattedString()
            if result.isFinal():
                if self._on_final:
                    self._on_final(text)
            else:
                if self._on_partial:
                    self._on_partial(text)

        self._task = self._recognizer.recognitionTaskWithRequest_resultHandler_(
            self._request, _result_handler
        )

    def stop(self):
        """Stop the audio engine and end the recognition request."""
        if self._engine:
            self._engine.stop()
            self._engine.inputNode().removeTapOnBus_(0)
        if self._request:
            self._request.endAudio()   # signals end-of-speech → triggers isFinal
        # _task cleans itself up after endAudio fires the final result


# ════════════════════════════════════════════════════════════════════════════
#  TTS  (macOS `say` — swap for pyttsx3 or Coqui on other platforms)
# ════════════════════════════════════════════════════════════════════════════
class MacTTS:
    """Speaks text using the macOS built-in `say` command (no install needed)."""

    VOICE = "Samantha"   # run `say -v '?'` in terminal to list voices
    RATE  = 200           # words per minute

    def speak(self, text: str):
        """Non-blocking: fire-and-forget subprocess."""
        clean = text.replace('"', "'")
        subprocess.Popen(
            ["say", "-v", self.VOICE, "-r", str(self.RATE), clean],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

    def stop(self):
        subprocess.run(["killall", "say"], capture_output=True)


# ════════════════════════════════════════════════════════════════════════════
#  Planner backend  (wraps llm.Planner + storage.Database)
# ════════════════════════════════════════════════════════════════════════════
class PlannerBackend:
    """
    Thin wrapper that exposes the streaming chat API and today's events
    to the GUI, delegating to the real Planner (Ollama) and Database (SQLite).
    """

    def __init__(self, on_tool_call=None):
        self._planner = Planner(on_tool_call=on_tool_call)
        self._db      = Database()

    def chat_stream(self, message: str):
        """
        Delegate to Planner.chat_stream().
        Yields text chunks; Planner manages history internally.
        """
        yield from self._planner.chat_stream(message)

    def get_todays_events(self) -> list[dict]:
        """Query SQLite for today's events and return GUI-friendly dicts."""
        rows = self._db.events_today()
        result = []
        for ev in rows:
            start_raw = ev.get("start_dt", "")
            try:
                dt = datetime.datetime.strptime(start_raw[:16], "%Y-%m-%dT%H:%M")
                time_str = dt.strftime("%I:%M %p").lstrip("0")
            except ValueError:
                time_str = start_raw
            result.append({"time": time_str, "title": ev.get("title", "")})
        return result

    def reset(self):
        self._planner.reset()


# ════════════════════════════════════════════════════════════════════════════
#  Main window
# ════════════════════════════════════════════════════════════════════════════
class PlannerApp(tk.Tk):

    def __init__(self):
        super().__init__()
        self.title("Day Planner")
        self.geometry("880x620")
        self.minsize(700, 480)
        self.configure(bg=C["bg"])

        self._tts_enabled = tk.BooleanVar(value=False)
        self.stt          = MacSTT()
        self.tts          = MacTTS()
        self._mic_active  = False

        # Backend wired with a callback that refreshes the sidebar after tool calls
        self.backend = PlannerBackend(on_tool_call=self._on_tool_call)

        self._build_ui()
        self._refresh_events()

        # request mic + speech recognition permission on startup (one-time system dialog)
        self.stt.request_permission()

    # ── layout ──────────────────────────────────────────────────────────────

    def _build_ui(self):
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)

        self._build_sidebar()
        self._build_chat_panel()

    def _build_sidebar(self):
        side = tk.Frame(self, bg=C["panel"], width=220)
        side.grid(row=0, column=0, sticky="nsew")
        side.grid_propagate(False)
        side.columnconfigure(0, weight=1)
        side.rowconfigure(2, weight=1)

        # date header
        today = datetime.date.today()
        tk.Label(
            side,
            text=today.strftime("%A"),
            bg=C["panel"], fg=C["accent"],
            font=("SF Pro Display", 13, "bold"),
            anchor="w", padx=16,
        ).grid(row=0, column=0, sticky="ew", pady=(20, 0))

        tk.Label(
            side,
            text=today.strftime("%d %B %Y"),
            bg=C["panel"], fg=C["text_dim"],
            font=("SF Pro Text", 10),
            anchor="w", padx=16,
        ).grid(row=1, column=0, sticky="ew", pady=(2, 12))

        # events list
        self.events_frame = tk.Frame(side, bg=C["panel"])
        self.events_frame.grid(row=2, column=0, sticky="nsew", padx=10)

        # TTS toggle at bottom
        tts_bar = tk.Frame(side, bg=C["panel"])
        tts_bar.grid(row=3, column=0, sticky="ew", padx=16, pady=16)
        tk.Label(tts_bar, text="Speak replies", bg=C["panel"],
                 fg=C["text_dim"], font=("SF Pro Text", 10)).pack(side="left")
        tk.Checkbutton(
            tts_bar, variable=self._tts_enabled,
            bg=C["panel"], fg=C["accent"],
            activebackground=C["panel"], selectcolor=C["bg"],
            relief="flat", bd=0,
        ).pack(side="right")

    def _build_chat_panel(self):
        chat = tk.Frame(self, bg=C["bg"])
        chat.grid(row=0, column=1, sticky="nsew")
        chat.columnconfigure(0, weight=1)
        chat.rowconfigure(0, weight=1)

        # ── message area ────────────────────────────────────────────────────
        msg_container = tk.Frame(chat, bg=C["bg"])
        msg_container.grid(row=0, column=0, sticky="nsew", padx=0, pady=0)
        msg_container.columnconfigure(0, weight=1)
        msg_container.rowconfigure(0, weight=1)

        self.msg_canvas = tk.Canvas(
            msg_container, bg=C["bg"], bd=0, highlightthickness=0,
        )
        self.msg_canvas.grid(row=0, column=0, sticky="nsew")

        scrollbar = tk.Scrollbar(msg_container, command=self.msg_canvas.yview,
                                 bg=C["panel"], troughcolor=C["bg"])
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.msg_canvas.configure(yscrollcommand=scrollbar.set)

        self.msg_inner = tk.Frame(self.msg_canvas, bg=C["bg"])
        self.msg_win = self.msg_canvas.create_window(
            (0, 0), window=self.msg_inner, anchor="nw"
        )

        self.msg_inner.bind("<Configure>", self._on_msg_configure)
        self.msg_canvas.bind("<Configure>", self._on_canvas_resize)
        self.msg_canvas.bind_all("<MouseWheel>", self._on_mousewheel)

        # ── input row ───────────────────────────────────────────────────────
        input_bar = tk.Frame(chat, bg=C["input_bg"], pady=10)
        input_bar.grid(row=1, column=0, sticky="ew", padx=0)
        input_bar.columnconfigure(1, weight=1)

        # mic button
        self.mic_btn = tk.Button(
            input_bar,
            text="🎙",
            font=("SF Pro Text", 16),
            bg=C["mic_off"], fg=C["text"],
            activebackground=C["mic_on"],
            relief="flat", bd=0, padx=10, pady=6,
            cursor="hand2",
            command=self._toggle_mic,
        )
        self.mic_btn.grid(row=0, column=0, padx=(12, 6))

        self.input_var = tk.StringVar()
        self.entry = tk.Entry(
            input_bar,
            textvariable=self.input_var,
            bg=C["border"], fg=C["text"],
            insertbackground=C["text"],
            font=("SF Pro Text", 13),
            relief="flat", bd=0,
        )
        self.entry.grid(row=0, column=1, sticky="ew", ipady=8, padx=(0, 6))
        self.entry.bind("<Return>", lambda _: self._send())

        tk.Button(
            input_bar,
            text="Send",
            font=("SF Pro Text", 12, "bold"),
            bg=C["accent"], fg="white",
            activebackground=C["accent_dk"], activeforeground="white",
            relief="flat", bd=0, padx=16, pady=6,
            cursor="hand2",
            command=self._send,
        ).grid(row=0, column=2, padx=(0, 12))

        # ── status bar ──────────────────────────────────────────────────────
        self.status_var = tk.StringVar(value="Ready")
        tk.Label(
            chat, textvariable=self.status_var,
            bg=C["bg"], fg=C["text_dim"],
            font=("SF Pro Text", 10), anchor="w", padx=16,
        ).grid(row=2, column=0, sticky="ew", pady=(0, 4))

    # ── events sidebar ───────────────────────────────────────────────────────

    def _refresh_events(self):
        for w in self.events_frame.winfo_children():
            w.destroy()

        events = self.backend.get_todays_events()
        if not events:
            tk.Label(
                self.events_frame, text="No events today",
                bg=C["panel"], fg=C["text_mute"],
                font=("SF Pro Text", 10), anchor="w",
            ).pack(fill="x")
            return

        for ev in events:
            card = tk.Frame(self.events_frame, bg=C["tag_bg"],
                            padx=10, pady=6)
            card.pack(fill="x", pady=3)
            tk.Label(card, text=ev["time"], bg=C["tag_bg"],
                     fg=C["accent"], font=("SF Pro Text", 9, "bold"),
                     anchor="w").pack(anchor="w")
            tk.Label(card, text=ev["title"], bg=C["tag_bg"],
                     fg=C["text"], font=("SF Pro Text", 11),
                     anchor="w", wraplength=180).pack(anchor="w")

    # ── chat messages ────────────────────────────────────────────────────────

    def _add_message(self, role: str, text: str = "") -> tk.Label:
        """Add a message bubble. Returns the Label so we can stream into it."""
        is_user = role == "user"
        bubble_bg = C["user_msg"] if is_user else C["bot_msg"]
        align     = "e"  if is_user else "w"
        padx      = (60, 12) if is_user else (12, 60)

        wrap = tk.Frame(self.msg_inner, bg=C["bg"])
        wrap.pack(fill="x", pady=4, padx=padx, anchor=align)

        lbl = tk.Label(
            wrap,
            text=text,
            bg=bubble_bg, fg=C["text"],
            font=("SF Pro Text", 12),
            justify="left",
            wraplength=480,
            padx=12, pady=8,
            anchor="w",
        )
        lbl.pack(anchor=align)

        self._scroll_bottom()
        return lbl

    def _scroll_bottom(self):
        self.msg_inner.update_idletasks()
        self.msg_canvas.yview_moveto(1.0)

    def _on_msg_configure(self, _event):
        self.msg_canvas.configure(scrollregion=self.msg_canvas.bbox("all"))

    def _on_canvas_resize(self, event):
        self.msg_canvas.itemconfig(self.msg_win, width=event.width)

    def _on_mousewheel(self, event):
        self.msg_canvas.yview_scroll(int(-1 * (event.delta / 120)), "units")

    # ── send / receive ───────────────────────────────────────────────────────

    def _send(self, text: str | None = None):
        message = text or self.input_var.get().strip()
        if not message:
            return
        self.input_var.set("")
        self._add_message("user", message)
        self.status_var.set("Thinking…")
        threading.Thread(target=self._stream_response,
                         args=(message,), daemon=True).start()

    def _stream_response(self, message: str):
        reply_label = self._add_message("assistant", "…")
        full_reply  = ""

        try:
            for chunk in self.backend.chat_stream(message):
                full_reply += chunk
                # Schedule UI update on the main thread
                self.after(0, lambda t=full_reply: reply_label.configure(text=t))
                self.after(0, self._scroll_bottom)
        except Exception as exc:
            full_reply = f"[Error: {exc}]"
            self.after(0, lambda t=full_reply: reply_label.configure(text=t))

        self.after(0, lambda: self.status_var.set("Ready"))

        if self._tts_enabled.get() and full_reply:
            threading.Thread(target=self.tts.speak,
                             args=(full_reply,), daemon=True).start()

    def _on_tool_call(self, tool_name: str, result: ToolResult):
        """Called by Planner after every tool dispatch; refresh sidebar on main thread."""
        self.after(0, self._refresh_events)

    # ── mic / STT ────────────────────────────────────────────────────────────

    def _toggle_mic(self):
        if not MAC_STT_AVAILABLE:
            self.status_var.set(
                "Install pyobjc-framework-Speech for voice input"
            )
            return

        if not self._mic_active:
            # ── start listening ──────────────────────────────────────────────
            self._mic_active = True
            self.mic_btn.configure(bg=C["mic_on"])
            self.status_var.set("Listening… click mic to stop")
            self.input_var.set("")

            def on_partial(text):
                # show live transcription in the input box as you speak
                self.after(0, lambda t=text: self.input_var.set(t))

            def on_final(text):
                self.after(0, lambda t=text: self._commit_voice(t))

            self.stt.start(on_partial=on_partial, on_final=on_final)

        else:
            # ── stop listening → endAudio fires on_final automatically ───────
            self._mic_active = False
            self.mic_btn.configure(bg=C["mic_off"])
            self.status_var.set("Processing…")
            threading.Thread(target=self.stt.stop, daemon=True).start()

    def _commit_voice(self, text: str):
        """Called on the main thread when SFSpeechRecognizer fires isFinal."""
        self.status_var.set("Ready")
        if text:
            self._send(text)
        else:
            self.input_var.set("")
            self.status_var.set("Nothing heard — try again")

    # ── ObjC run-loop pump ───────────────────────────────────────────────────

    def _pump_objc(self):
        """
        Drain pending Objective-C run-loop sources (speech callbacks, etc.)
        without blocking, then reschedule itself.  This keeps pyobjc happy
        alongside tkinter's own event loop.
        """
        if MAC_STT_AVAILABLE:
            NSRunLoop.currentRunLoop().runUntilDate_(
                NSDate.dateWithTimeIntervalSinceNow_(0.05)
            )
        self.after(50, self._pump_objc)


# ════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    app = PlannerApp()
    # Kick off the Objective-C run-loop pump before handing control to tkinter
    app.after(50, app._pump_objc)
    app.mainloop()