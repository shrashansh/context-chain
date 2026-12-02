"""The instruction store: standing rules the user typed in chat.

Instructions are detected with cheap rules, stored with a subject key (their
content terms), and a newer instruction on the same subject retires the
older one. Active instructions are always injected after a compaction, and
never decay with recency.
"""
from __future__ import annotations

import json
import os
import time

from .store import Store
from .text import extract_instructions, is_override, jaccard, terms

DUP_THRESHOLD = 0.8        # near-identical restatement: keep the old one
SAME_SUBJECT = 0.5         # same subject: the newer one wins
OVERRIDE_SUBJECT = 0.2     # explicit "actually / instead": looser match


def active(store: Store) -> list[dict]:
    rows = store.db.execute(
        "SELECT * FROM instructions WHERE active=1 ORDER BY created_at, id"
    ).fetchall()
    return [dict(r) for r in rows]


def add(
    store: Store,
    text: str,
    source: str = "auto",
    session_id: str | None = None,
    turn_no: int | None = None,
) -> dict:
    """Add one instruction, retiring any older one it replaces.

    Returns {"id": .., "status": "added"|"duplicate", "superseded": [ids]}.
    """
    t = terms(text)
    tset = set(t)
    override = is_override(text)
    superseded: list[int] = []
    for old in active(store):
        oset = set(json.loads(old["terms"]))
        sim = jaccard(tset, oset)
        if sim >= DUP_THRESHOLD and not override:
            return {"id": old["id"], "status": "duplicate", "superseded": []}
        if sim >= SAME_SUBJECT or (override and sim >= OVERRIDE_SUBJECT):
            superseded.append(old["id"])
    cur = store.db.execute(
        "INSERT INTO instructions(text, terms, source, session_id, turn_no, created_at) "
        "VALUES (?,?,?,?,?,?)",
        (text.strip(), json.dumps(t), source, session_id, turn_no, time.time()),
    )
    new_id = cur.lastrowid
    for oid in superseded:
        store.db.execute(
            "UPDATE instructions SET active=0, superseded_by=? WHERE id=?", (new_id, oid)
        )
    return {"id": new_id, "status": "added", "superseded": superseded}


def harvest(store: Store, text: str, session_id: str, turn_no: int | None) -> list[dict]:
    """Detect and store any standing instructions in a user message."""
    return [add(store, s, "auto", session_id, turn_no) for s in extract_instructions(text)]


def forget(store: Store, ref: str) -> list[int]:
    """Deactivate by id ("3", "#3") or by matching text. Returns ids removed."""
    ref = ref.strip().lstrip("#")
    if ref.isdigit():
        cur = store.db.execute(
            "UPDATE instructions SET active=0 WHERE id=? AND active=1", (int(ref),)
        )
        return [int(ref)] if cur.rowcount else []
    q = set(terms(ref))
    hits = [
        i["id"]
        for i in active(store)
        if ref.lower() in i["text"].lower() or jaccard(q, set(json.loads(i["terms"]))) >= 0.5
    ]
    for i in hits:
        store.db.execute("UPDATE instructions SET active=0 WHERE id=?", (i,))
    return hits


def promote(store: Store, ref: str, cwd: str) -> str | None:
    """Append an instruction to the project's CLAUDE.md, which Claude Code
    itself re-reads after every compaction, and retire it from the store."""
    ref = ref.strip().lstrip("#")
    row = None
    if ref.isdigit():
        row = store.db.execute(
            "SELECT * FROM instructions WHERE id=? AND active=1", (int(ref),)
        ).fetchone()
    if row is None:
        return None
    path = os.path.join(cwd, "CLAUDE.md")
    header = "\n## Rules promoted by context-chain\n"
    existing = open(path, encoding="utf-8").read() if os.path.exists(path) else ""
    with open(path, "a", encoding="utf-8") as f:
        if header.strip() not in existing:
            f.write(header)
        f.write(f"- {row['text']}\n")
    store.db.execute("UPDATE instructions SET active=0 WHERE id=?", (row["id"],))
    return path
