"""Answer history, in sqlite3 from the standard library.

The overlay never had this. An answer existed as text in one label and disappeared when
the window closed, because nothing was ever written down. A web page that reloads and
shows a blank column is worse than the overlay, so answers get persisted here.

sqlite3 rather than a JSON file or another dependency: it is in the standard library, it
handles concurrent writers without me inventing a lock protocol, and `GET /history` wants
"the last N, newest first", which is what an index over a timestamp is for.

Thread notes: FastAPI runs blocking routes on a worker threadpool, so writes come from
several threads. `check_same_thread=False` plus `threading.Lock` around writes is the
honest way to use sqlite3 there -- the library's own default would raise on the first
cross-thread insert. WAL mode so a reader never blocks on a writer.

History is capped. An assistant that runs for a week generates thousands of rows, and
`GET /history` is a UI feature, not an archive. MAX_ROWS keeps the table bounded without
asking you to run a maintenance job you did not know you had.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
from pathlib import Path

from src.config import DB_DIR

MAX_ROWS = 500

_SCHEMA = """
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    asked TEXT NOT NULL,
    text TEXT NOT NULL,
    intent TEXT NOT NULL,
    grounded INTEGER NOT NULL DEFAULT 0,
    sources TEXT NOT NULL DEFAULT '[]',
    hits TEXT NOT NULL DEFAULT '[]',
    channel TEXT NOT NULL DEFAULT 'voice',
    at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS history_at ON history (at DESC);
"""


class HistoryStore:
    def __init__(self, path: Path | None = None) -> None:
        self.path = path or (DB_DIR / "history.sqlite3")
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.executescript(_SCHEMA)
            self._conn.commit()

    def record(self, answer) -> dict:
        """Store an Answer (src/core.py) and return the row as it reads back."""
        with self._lock:
            cursor = self._conn.execute(
                "INSERT INTO history (asked, text, intent, grounded, sources, hits, channel, at)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    answer.query,
                    answer.text,
                    answer.intent,
                    int(answer.grounded),
                    json.dumps(answer.sources),
                    json.dumps(answer.hits),
                    answer.channel,
                    time.time(),
                ),
            )
            row_id = cursor.lastrowid
            self._conn.execute(
                "DELETE FROM history WHERE id NOT IN"
                " (SELECT id FROM history ORDER BY at DESC LIMIT ?)",
                (MAX_ROWS,),
            )
            self._conn.commit()

        return self.get(row_id)

    def get(self, row_id: int) -> dict:
        row = self._conn.execute("SELECT * FROM history WHERE id = ?", (row_id,)).fetchone()
        return self._to_dict(row) if row else {}

    def recent(self, limit: int = 50) -> list[dict]:
        limit = max(1, min(int(limit), MAX_ROWS))
        rows = self._conn.execute(
            "SELECT * FROM history ORDER BY at DESC, id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [self._to_dict(row) for row in rows]

    def count(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM history").fetchone()[0]

    def clear(self) -> int:
        with self._lock:
            removed = self.count()
            self._conn.execute("DELETE FROM history")
            self._conn.commit()
        return removed

    @staticmethod
    def _to_dict(row: sqlite3.Row) -> dict:
        """Hits and sources go back out as parsed JSON, not as a string a client has to decode."""
        data = dict(row)
        data["grounded"] = bool(data["grounded"])
        for key in ("sources", "hits"):
            try:
                data[key] = json.loads(data[key])
            except (TypeError, ValueError):
                data[key] = []
        return data

    def close(self) -> None:
        with self._lock:
            self._conn.close()
