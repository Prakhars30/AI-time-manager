"""
storage.py — SQLite storage layer for AI Day Planner
Handles events, tasks, and reminders with a clean Python API.
"""

import sqlite3
import json
from datetime import datetime, date
from pathlib import Path
from typing import Optional
from contextlib import contextmanager


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

DB_PATH = Path.home() / ".ai_planner" / "planner.db"


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT    NOT NULL,
    start_dt    TEXT    NOT NULL,   -- ISO 8601, e.g. "2025-05-10T14:00:00"
    end_dt      TEXT,               -- NULL = no set end time
    all_day     INTEGER NOT NULL DEFAULT 0,
    notes       TEXT,
    location    TEXT,
    recurrence  TEXT,               -- JSON: {"freq": "weekly", "days": ["Mon", "Wed"]}
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    updated_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now'))
);

CREATE TABLE IF NOT EXISTS tasks (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    title       TEXT    NOT NULL,
    due_dt      TEXT,               -- NULL = no due date
    priority    INTEGER NOT NULL DEFAULT 2,  -- 1=high, 2=medium, 3=low
    done        INTEGER NOT NULL DEFAULT 0,
    notes       TEXT,
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now')),
    updated_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now'))
);

CREATE TABLE IF NOT EXISTS reminders (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    entity_type TEXT    NOT NULL,   -- "event" or "task"
    entity_id   INTEGER NOT NULL,
    remind_at   TEXT    NOT NULL,   -- ISO 8601 datetime to fire
    message     TEXT,
    fired       INTEGER NOT NULL DEFAULT 0,
    created_at  TEXT    NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%S', 'now'))
);

CREATE INDEX IF NOT EXISTS idx_events_start    ON events(start_dt);
CREATE INDEX IF NOT EXISTS idx_tasks_due       ON tasks(due_dt);
CREATE INDEX IF NOT EXISTS idx_reminders_fire  ON reminders(remind_at, fired);
"""


# ---------------------------------------------------------------------------
# Connection manager
# ---------------------------------------------------------------------------

class Database:
    """Manages the SQLite connection and exposes all CRUD operations."""

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _init_db(self):
        with self._connect() as conn:
            conn.executescript(SCHEMA)

    @contextmanager
    def _connect(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row          # rows behave like dicts
        conn.execute("PRAGMA journal_mode=WAL")  # safe concurrent reads
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()


    # -----------------------------------------------------------------------
    # Events
    # -----------------------------------------------------------------------

    def add_event(
        self,
        title: str,
        start_dt: datetime,
        end_dt: Optional[datetime] = None,
        all_day: bool = False,
        notes: Optional[str] = None,
        location: Optional[str] = None,
        recurrence: Optional[dict] = None,
    ) -> int:
        """Insert a new event. Returns its new id."""
        with self._connect() as conn:
            cur = conn.execute(
                """
                INSERT INTO events (title, start_dt, end_dt, all_day, notes, location, recurrence)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    title,
                    _dt(start_dt),
                    _dt(end_dt),
                    int(all_day),
                    notes,
                    location,
                    json.dumps(recurrence) if recurrence else None,
                ),
            )
            return cur.lastrowid

    def get_event(self, event_id: int) -> Optional[dict]:
        """Fetch a single event by id."""
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM events WHERE id = ?", (event_id,)
            ).fetchone()
            return _row(row)

    def update_event(self, event_id: int, **kwargs) -> bool:
        """
        Update any subset of event fields.
        Accepted keys: title, start_dt, end_dt, all_day, notes, location, recurrence
        Returns True if a row was updated.
        """
        allowed = {"title", "start_dt", "end_dt", "all_day", "notes", "location", "recurrence"}
        updates = {k: v for k, v in kwargs.items() if k in allowed}
        if not updates:
            return False

        # Normalise datetimes and booleans
        for key in ("start_dt", "end_dt"):
            if key in updates and isinstance(updates[key], datetime):
                updates[key] = _dt(updates[key])
        if "all_day" in updates:
            updates["all_day"] = int(updates["all_day"])
        if "recurrence" in updates and isinstance(updates["recurrence"], dict):
            updates["recurrence"] = json.dumps(updates["recurrence"])

        updates["updated_at"] = _dt(datetime.now())

        set_clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [event_id]

        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE events SET {set_clause} WHERE id = ?", values
            )
            return cur.rowcount > 0

    def delete_event(self, event_id: int) -> bool:
        """Delete an event and its associated reminders. Returns True if deleted."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM reminders WHERE entity_type = 'event' AND entity_id = ?",
                (event_id,),
            )
            cur = conn.execute("DELETE FROM events WHERE id = ?", (event_id,))
            return cur.rowcount > 0

    def list_events(
        self,
        start: Optional[datetime] = None,
        end: Optional[datetime] = None,
        limit: int = 50,
    ) -> list[dict]:
        """
        Return events ordered by start_dt.
        Optionally filter to a date/time window.
        """
        query = "SELECT * FROM events WHERE 1=1"
        params: list = []
        if start:
            query += " AND start_dt >= ?"
            params.append(_dt(start))
        if end:
            query += " AND start_dt <= ?"
            params.append(_dt(end))
        query += " ORDER BY start_dt LIMIT ?"
        params.append(limit)

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [_row(r) for r in rows]

    def events_today(self) -> list[dict]:
        """Convenience: all events starting today."""
        today = date.today()
        start = datetime(today.year, today.month, today.day, 0, 0, 0)
        end   = datetime(today.year, today.month, today.day, 23, 59, 59)
        return self.list_events(start=start, end=end)

    def search_events(self, query: str) -> list[dict]:
        """Full-text search on title, notes, and location."""
        pattern = f"%{query}%"
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM events
                WHERE title LIKE ? OR notes LIKE ? OR location LIKE ?
                ORDER BY start_dt
                """,
                (pattern, pattern, pattern),
            ).fetchall()
            return [_row(r) for r in rows]


    # -----------------------------------------------------------------------
    # Tasks
    # -----------------------------------------------------------------------

    def add_task(
        self,
        title: str,
        due_dt: Optional[datetime] = None,
        priority: int = 2,
        notes: Optional[str] = None,
    ) -> int:
        """Insert a new task. Returns its new id."""
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO tasks (title, due_dt, priority, notes) VALUES (?, ?, ?, ?)",
                (title, _dt(due_dt), priority, notes),
            )
            return cur.lastrowid

    def get_task(self, task_id: int) -> Optional[dict]:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM tasks WHERE id = ?", (task_id,)
            ).fetchone()
            return _row(row)

    def update_task(self, task_id: int, **kwargs) -> bool:
        allowed = {"title", "due_dt", "priority", "done", "notes"}
        updates = {k: v for k, v in kwargs.items() if k in allowed}
        if not updates:
            return False

        if "due_dt" in updates and isinstance(updates["due_dt"], datetime):
            updates["due_dt"] = _dt(updates["due_dt"])
        if "done" in updates:
            updates["done"] = int(updates["done"])

        updates["updated_at"] = _dt(datetime.now())

        set_clause = ", ".join(f"{k} = ?" for k in updates)
        values = list(updates.values()) + [task_id]

        with self._connect() as conn:
            cur = conn.execute(
                f"UPDATE tasks SET {set_clause} WHERE id = ?", values
            )
            return cur.rowcount > 0

    def complete_task(self, task_id: int) -> bool:
        """Mark a task as done."""
        return self.update_task(task_id, done=True)

    def delete_task(self, task_id: int) -> bool:
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM reminders WHERE entity_type = 'task' AND entity_id = ?",
                (task_id,),
            )
            cur = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
            return cur.rowcount > 0

    def list_tasks(
        self,
        include_done: bool = False,
        priority: Optional[int] = None,
    ) -> list[dict]:
        query = "SELECT * FROM tasks WHERE 1=1"
        params: list = []
        if not include_done:
            query += " AND done = 0"
        if priority is not None:
            query += " AND priority = ?"
            params.append(priority)
        query += " ORDER BY priority, due_dt"

        with self._connect() as conn:
            rows = conn.execute(query, params).fetchall()
            return [_row(r) for r in rows]


    # -----------------------------------------------------------------------
    # Reminders
    # -----------------------------------------------------------------------

    def add_reminder(
        self,
        entity_type: str,
        entity_id: int,
        remind_at: datetime,
        message: Optional[str] = None,
    ) -> int:
        """Schedule a reminder for an event or task."""
        assert entity_type in ("event", "task"), "entity_type must be 'event' or 'task'"
        with self._connect() as conn:
            cur = conn.execute(
                "INSERT INTO reminders (entity_type, entity_id, remind_at, message) VALUES (?, ?, ?, ?)",
                (entity_type, entity_id, _dt(remind_at), message),
            )
            return cur.lastrowid

    def due_reminders(self) -> list[dict]:
        """Return all unfired reminders whose remind_at <= now."""
        now = _dt(datetime.now())
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT * FROM reminders WHERE fired = 0 AND remind_at <= ? ORDER BY remind_at",
                (now,),
            ).fetchall()
            return [_row(r) for r in rows]

    def mark_reminder_fired(self, reminder_id: int):
        with self._connect() as conn:
            conn.execute(
                "UPDATE reminders SET fired = 1 WHERE id = ?", (reminder_id,)
            )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _dt(value) -> Optional[str]:
    """Convert datetime → ISO 8601 string, or pass None through."""
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.strftime("%Y-%m-%dT%H:%M:%S")
    return value  # already a string


def _row(row) -> Optional[dict]:
    """Convert sqlite3.Row → plain dict, or None if row is None."""
    if row is None:
        return None
    d = dict(row)
    # Deserialise recurrence JSON if present
    if "recurrence" in d and d["recurrence"]:
        try:
            d["recurrence"] = json.loads(d["recurrence"])
        except (json.JSONDecodeError, TypeError):
            pass
    return d


# ---------------------------------------------------------------------------
# Quick smoke test  (python storage.py)
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import tempfile, os

    with tempfile.TemporaryDirectory() as tmp:
        db = Database(db_path=Path(tmp) / "test.db")

        # Events
        eid = db.add_event(
            "Team standup",
            start_dt=datetime(2025, 5, 10, 9, 0),
            end_dt=datetime(2025, 5, 10, 9, 30),
            notes="Daily sync",
        )
        print("Added event:", db.get_event(eid))

        db.update_event(eid, title="Team standup (updated)", location="Zoom")
        print("Updated event:", db.get_event(eid))

        # Tasks
        tid = db.add_task("Write project README", due_dt=datetime(2025, 5, 12), priority=1)
        print("Added task:", db.get_task(tid))
        db.complete_task(tid)
        print("Completed task done flag:", db.get_task(tid)["done"])

        # Reminders
        rid = db.add_reminder("event", eid, remind_at=datetime(2025, 5, 10, 8, 45), message="Standup in 15 min")
        print("Added reminder id:", rid)

        # List
        print("All open tasks:", db.list_tasks())
        print("Events in window:", db.list_events(
            start=datetime(2025, 5, 10), end=datetime(2025, 5, 10, 23, 59)
        ))

        print("\nAll tests passed.")
