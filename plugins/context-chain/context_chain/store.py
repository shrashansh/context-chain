"""SQLite storage for context-chain.

One database file per project (keyed by the project directory) plus one
global database for instructions that should follow the user everywhere.
Everything lives in plain SQLite: FTS5 for keyword search, BLOB columns for
optional embedding vectors, and ordinary tables for the turn chain, threads
and the instruction store.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from pathlib import Path

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS sessions (
    session_id      TEXT PRIMARY KEY,
    started_at      REAL,
    turn_count      INTEGER DEFAULT 0,
    -- turn_no of the last compaction: turns at or below it are no longer
    -- verbatim in Claude's context window
    compact_boundary INTEGER DEFAULT 0,
    compactions     INTEGER DEFAULT 0,
    recent_injected TEXT DEFAULT '[]'
);

CREATE TABLE IF NOT EXISTS turns (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    turn_no     INTEGER NOT NULL,
    role        TEXT NOT NULL,          -- user | assistant | summary | tool
    text        TEXT NOT NULL,
    ts          REAL NOT NULL,
    thread_id   INTEGER,
    prev_id     INTEGER,                -- chain link to the previous turn
    text_hash   TEXT
);
CREATE INDEX IF NOT EXISTS turns_session ON turns(session_id, turn_no);
CREATE INDEX IF NOT EXISTS turns_thread ON turns(thread_id);
CREATE UNIQUE INDEX IF NOT EXISTS turns_dedupe ON turns(session_id, role, text_hash);

CREATE VIRTUAL TABLE IF NOT EXISTS turns_fts USING fts5(
    text, content='turns', content_rowid='id', tokenize='porter unicode61'
);
CREATE TRIGGER IF NOT EXISTS turns_ai AFTER INSERT ON turns BEGIN
    INSERT INTO turns_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS turns_ad AFTER DELETE ON turns BEGIN
    INSERT INTO turns_fts(turns_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;

CREATE TABLE IF NOT EXISTS threads (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT,
    label       TEXT,
    terms       TEXT DEFAULT '{}',      -- json term -> weight (keyword profile)
    centroid    BLOB,                   -- optional embedding centroid
    n           INTEGER DEFAULT 0,
    root_turn   INTEGER,
    last_turn   INTEGER
);

CREATE TABLE IF NOT EXISTS instructions (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    text          TEXT NOT NULL,
    terms         TEXT NOT NULL,        -- json list of content terms (subject key)
    source        TEXT NOT NULL,        -- auto | pin
    session_id    TEXT,
    turn_no       INTEGER,              -- session turn when it was given
    created_at    REAL NOT NULL,
    active        INTEGER DEFAULT 1,
    superseded_by INTEGER
);

CREATE TABLE IF NOT EXISTS actions (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    turn_no     INTEGER,
    ts          REAL NOT NULL,
    tool        TEXT NOT NULL,
    target      TEXT,                   -- file path or command
    ok          INTEGER NOT NULL,
    error       TEXT
);
CREATE INDEX IF NOT EXISTS actions_session ON actions(session_id, id);

CREATE TABLE IF NOT EXISTS injections (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT,
    ts          REAL NOT NULL,
    event       TEXT NOT NULL,
    chars       INTEGER NOT NULL,
    items       TEXT NOT NULL           -- json [{kind, id, why}]
);

CREATE TABLE IF NOT EXISTS embeddings (
    turn_id INTEGER PRIMARY KEY,
    model   TEXT NOT NULL,
    vec     BLOB NOT NULL
);

CREATE TABLE IF NOT EXISTS embed_cache (
    text_hash TEXT NOT NULL,
    model     TEXT NOT NULL,
    vec       BLOB NOT NULL,
    PRIMARY KEY (text_hash, model)
);
"""


def home() -> Path:
    """Where databases live. Kept outside the plugin data dir on purpose, so
    uninstalling or updating the plugin never deletes the user's memory."""
    root = os.environ.get("CONTEXT_CHAIN_HOME") or os.path.join(
        os.path.expanduser("~"), ".context-chain"
    )
    p = Path(root)
    p.mkdir(parents=True, exist_ok=True)
    return p


def project_key(cwd: str | None) -> str:
    cwd = os.path.realpath(cwd or os.getcwd())
    name = os.path.basename(cwd.rstrip("/")) or "root"
    digest = hashlib.sha1(cwd.encode()).hexdigest()[:10]
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name)
    return f"{safe}-{digest}"


def text_hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8", "ignore")).hexdigest()


class Store:
    def __init__(self, path: str | Path):
        self.path = str(path)
        self.db = sqlite3.connect(self.path, timeout=5, isolation_level=None)
        self.db.row_factory = sqlite3.Row
        self.db.executescript(SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        cols = {r[1] for r in self.db.execute("PRAGMA table_info(instructions)")}
        for name, decl in (("kind", "TEXT DEFAULT 'rule'"), ("cites", "TEXT DEFAULT '[]'"),
                           ("updated_at", "REAL")):
            if name not in cols:
                self.db.execute(f"ALTER TABLE instructions ADD COLUMN {name} {decl}")

    @classmethod
    def for_project(cls, cwd: str | None) -> "Store":
        d = home() / "projects"
        d.mkdir(parents=True, exist_ok=True)
        return cls(d / f"{project_key(cwd)}.db")

    @classmethod
    def global_store(cls) -> "Store":
        return cls(home() / "global.db")

    def close(self) -> None:
        self.db.close()

    # ---- sessions -------------------------------------------------------
    def session(self, session_id: str) -> sqlite3.Row:
        row = self.db.execute(
            "SELECT * FROM sessions WHERE session_id=?", (session_id,)
        ).fetchone()
        if row is None:
            self.db.execute(
                "INSERT OR IGNORE INTO sessions(session_id, started_at) VALUES (?, ?)",
                (session_id, time.time()),
            )
            row = self.db.execute(
                "SELECT * FROM sessions WHERE session_id=?", (session_id,)
            ).fetchone()
        return row

    def mark_compaction(self, session_id: str) -> None:
        s = self.session(session_id)
        if s["compactions"] > 0 and s["compact_boundary"] == s["turn_count"]:
            return  # PostCompact and SessionStart(compact) both report the same event
        self.db.execute(
            "UPDATE sessions SET compact_boundary=?, compactions=compactions+1, "
            "recent_injected='[]' WHERE session_id=?",
            (s["turn_count"], session_id),
        )

    def recent_injected(self, session_id: str) -> list[list[int]]:
        return json.loads(self.session(session_id)["recent_injected"] or "[]")

    def push_injected(self, session_id: str, ids: list[int], keep: int = 3) -> None:
        hist = self.recent_injected(session_id)
        hist.append(ids)
        self.db.execute(
            "UPDATE sessions SET recent_injected=? WHERE session_id=?",
            (json.dumps(hist[-keep:]), session_id),
        )

    # ---- turns ----------------------------------------------------------
    def add_turn(self, session_id: str, role: str, text: str) -> int | None:
        """Append a turn to the session's chain. Returns the new id, or None
        when the same text was already stored for this session and role."""
        from .text import redact

        text = redact(text.strip())
        if not text:
            return None
        h = text_hash(text)
        s = self.session(session_id)
        prev = self.db.execute(
            "SELECT id FROM turns WHERE session_id=? ORDER BY turn_no DESC, id DESC LIMIT 1",
            (session_id,),
        ).fetchone()
        turn_no = s["turn_count"] + 1
        try:
            cur = self.db.execute(
                "INSERT INTO turns(session_id, turn_no, role, text, ts, prev_id, text_hash) "
                "VALUES (?,?,?,?,?,?,?)",
                (session_id, turn_no, role, text, time.time(), prev["id"] if prev else None, h),
            )
        except sqlite3.IntegrityError:
            return None
        self.db.execute(
            "UPDATE sessions SET turn_count=? WHERE session_id=?", (turn_no, session_id)
        )
        return cur.lastrowid

    def turn(self, turn_id: int) -> sqlite3.Row | None:
        return self.db.execute("SELECT * FROM turns WHERE id=?", (turn_id,)).fetchone()

    def last_turn(self, session_id: str, role: str | None = None) -> sqlite3.Row | None:
        q = "SELECT * FROM turns WHERE session_id=?"
        args: list = [session_id]
        if role:
            q += " AND role=?"
            args.append(role)
        q += " ORDER BY turn_no DESC LIMIT 1"
        return self.db.execute(q, args).fetchone()

    def neighbours(self, turn_id: int) -> list[sqlite3.Row]:
        """Previous and next turn in the chain."""
        t = self.turn(turn_id)
        if t is None:
            return []
        out = []
        if t["prev_id"]:
            p = self.turn(t["prev_id"])
            if p is not None:
                out.append(p)
        n = self.db.execute("SELECT * FROM turns WHERE prev_id=? LIMIT 1", (turn_id,)).fetchone()
        if n is not None:
            out.append(n)
        return out

    def stats(self) -> dict:
        q = lambda sql: self.db.execute(sql).fetchone()[0]  # noqa: E731
        return {
            "turns": q("SELECT COUNT(*) FROM turns"),
            "sessions": q("SELECT COUNT(*) FROM sessions"),
            "threads": q("SELECT COUNT(*) FROM threads"),
            "instructions_active": q("SELECT COUNT(*) FROM instructions WHERE active=1"),
            "actions": q("SELECT COUNT(*) FROM actions"),
            "embedded": q("SELECT COUNT(*) FROM embeddings"),
        }
