"""The memory store: short, distilled, cited memories.

Three kinds, all detected without an LLM:
  rule      standing instructions the user typed ("never use semicolons")
  decision  project facts and decisions ("staging runs on port 5433")
  attempt   things Claude tried that failed ("`make deploy` -> permission denied")

Each memory keeps a subject key (its content terms); a newer memory of the
same kind on the same subject retires the older one. Memories cite the
project paths they mention, and a memory whose cited file has disappeared
is flagged as possibly stale when it is injected.
"""
from __future__ import annotations

import json
import os
import time

from .store import Store
from .text import (cited_paths, extract_decisions, extract_instructions, is_override, jaccard,
                   redact, snippet, terms)

DUP_THRESHOLD = 0.8        # near-identical restatement: keep the old one
SAME_SUBJECT = 0.5         # same subject: the newer one wins
OVERRIDE_SUBJECT = 0.2     # explicit "actually / instead": looser match
KINDS = ("rule", "decision", "attempt")


def active(store: Store, kind: str | None = None) -> list[dict]:
    q = "SELECT * FROM instructions WHERE active=1"
    args: list = []
    if kind:
        q += " AND COALESCE(kind,'rule')=?"
        args.append(kind)
    rows = store.db.execute(q + " ORDER BY created_at, id", args).fetchall()
    out = []
    for r in rows:
        d = dict(r)
        d["kind"] = d.get("kind") or "rule"
        out.append(d)
    return out


def add(
    store: Store,
    text: str,
    source: str = "auto",
    session_id: str | None = None,
    turn_no: int | None = None,
    kind: str = "rule",
    cwd: str | None = None,
) -> dict:
    """Add one memory, retiring any older one of the same kind it replaces.

    Returns {"id": .., "status": "added"|"duplicate", "superseded": [ids]}.
    """
    text = redact(text.strip())
    t = terms(text)
    tset = set(t)
    override = is_override(text)
    superseded: list[int] = []
    for old in active(store, kind):
        oset = set(json.loads(old["terms"]))
        sim = jaccard(tset, oset)
        if sim >= DUP_THRESHOLD and not override:
            store.db.execute("UPDATE instructions SET updated_at=? WHERE id=?", (time.time(), old["id"]))
            return {"id": old["id"], "status": "duplicate", "superseded": []}
        if sim >= SAME_SUBJECT or (override and sim >= OVERRIDE_SUBJECT):
            superseded.append(old["id"])
    cites = []
    if cwd:
        cites = [p for p in cited_paths(text) if os.path.exists(os.path.join(cwd, p))]
    now = time.time()
    cur = store.db.execute(
        "INSERT INTO instructions(text, terms, source, session_id, turn_no, created_at, kind, "
        "cites, updated_at) VALUES (?,?,?,?,?,?,?,?,?)",
        (text, json.dumps(t), source, session_id, turn_no, now, kind, json.dumps(cites), now),
    )
    new_id = cur.lastrowid
    for oid in superseded:
        store.db.execute(
            "UPDATE instructions SET active=0, superseded_by=? WHERE id=?", (new_id, oid)
        )
    return {"id": new_id, "status": "added", "superseded": superseded}


def harvest(store: Store, text: str, session_id: str, turn_no: int | None,
            cwd: str | None = None) -> list[dict]:
    """Detect and store rules and decisions in a user message."""
    out = [add(store, s, "auto", session_id, turn_no, "rule", cwd) for s in extract_instructions(text)]
    out += [add(store, s, "auto", session_id, turn_no, "decision", cwd) for s in extract_decisions(text)]
    return out


def classify(text: str) -> str:
    """Kind for an explicitly remembered note."""
    if extract_instructions(text):
        return "rule"
    return "decision"


def add_attempt(store: Store, target: str, error: str, session_id: str,
                turn_no: int | None, cwd: str | None) -> dict:
    import re

    lines = [l.strip() for l in error.strip().splitlines() if l.strip()]
    code = next((l for l in lines if re.fullmatch(r"Exit code \d+", l)), None)
    detail = next((l for l in lines if l != code), None)
    err = snippet(" / ".join(x for x in (detail, code and code.lower()) if x) or "failed", 160)
    text = f"Tried `{snippet(target, 120)}`: it failed with {err}"
    return add(store, text, "auto", session_id, turn_no, "attempt", cwd)


def edit(store: Store, ref: str, text: str) -> int | None:
    ref = ref.strip().lstrip("#")
    if not ref.isdigit() or not text.strip():
        return None
    row = store.db.execute("SELECT * FROM instructions WHERE id=? AND active=1", (int(ref),)).fetchone()
    if row is None:
        return None
    store.db.execute(
        "UPDATE instructions SET text=?, terms=?, source='edited', updated_at=? WHERE id=?",
        (redact(text.strip()), json.dumps(terms(text)), time.time(), int(ref)),
    )
    return int(ref)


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


def stale_paths(mem: dict, cwd: str | None) -> list[str]:
    """Cited files that no longer exist: a sign the memory may be out of date."""
    if not cwd:
        return []
    cites = json.loads(mem.get("cites") or "[]")
    return [p for p in cites if not os.path.exists(os.path.join(cwd, p))]


def age(ts: float | None) -> str:
    if not ts:
        return ""
    d = max(0, time.time() - ts)
    if d < 3600:
        return "today"
    if d < 86400:
        return f"{int(d // 3600)}h ago"
    return f"{int(d // 86400)}d ago"


def promote(store: Store, ref: str, cwd: str) -> str | None:
    """Append a rule to the project's CLAUDE.md, which Claude Code itself
    re-reads after every compaction, and retire it from the store."""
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
