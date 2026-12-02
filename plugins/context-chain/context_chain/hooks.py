"""Claude Code hook handlers.

Each handler reads the hook's JSON input and returns what to print on
stdout (or None). They never raise: a memory plugin must not break a turn.
"""
from __future__ import annotations

import json
import os
import time

from . import embed, instructions as I, retrieve as R, threads
from .store import Store, home
from .text import jaccard, snippet, terms
from . import vec as V

BUDGET_CHARS = int(os.environ.get("CONTEXT_CHAIN_BUDGET", "6000"))
INSTR_BUDGET = 2400
SNIPPET_CHARS = 500
K = int(os.environ.get("CONTEXT_CHAIN_K", "5"))
PIN_EVERY = int(os.environ.get("CONTEXT_CHAIN_PIN_EVERY", "8"))
DISABLED = lambda: os.environ.get("CONTEXT_CHAIN", "on").lower() == "off"  # noqa: E731
INSTRUCTIONS = lambda: os.environ.get("CONTEXT_CHAIN_INSTRUCTIONS", "on").lower() != "off"  # noqa: E731
RETRIEVAL = lambda: os.environ.get("CONTEXT_CHAIN_RETRIEVAL", "on").lower() != "off"  # noqa: E731


def _metric(event: str, started: float, **extra) -> None:
    try:
        with open(home() / "metrics.jsonl", "a") as f:
            f.write(json.dumps({"event": event, "ms": round((time.time() - started) * 1000, 1),
                                "ts": time.time(), **extra}) + "\n")
    except OSError:
        pass


def _automated(prompt: str) -> bool:
    p = prompt.lstrip()
    return p.startswith("<") and ("notification" in p[:80] or "system" in p[:40])


# ---- instruction selection ------------------------------------------------

def _out_of_context(inst: dict, session_id: str, boundary: int) -> bool:
    """True when this instruction is no longer verbatim in Claude's context."""
    if inst.get("_global"):
        return True
    if inst["session_id"] != session_id:
        return True
    return (inst["turn_no"] or 0) <= boundary


def _instructions(store: Store, gstore: Store) -> list[dict]:
    if not INSTRUCTIONS():
        return []
    g = [dict(i, _global=True) for i in I.active(gstore)]
    return g + I.active(store)


def _format_instructions(items: list[dict], budget: int) -> str:
    lines, used = [], 0
    for i in items:
        tag = "global" if i.get("_global") else f"#{i['id']}"
        line = f"- [{tag}] {snippet(i['text'], 300)}"
        if used + len(line) > budget:
            break
        lines.append(line)
        used += len(line) + 1
    return "\n".join(lines)


def _format_hits(store: Store, hits: list[R.Hit], budget: int) -> tuple[str, list[int]]:
    rows = [store.turn(h.turn_id) for h in hits]
    rows.sort(key=lambda r: (r["session_id"], r["turn_no"]))
    lines, used, ids = [], 0, []
    for r in rows:
        when = time.strftime("%Y-%m-%d", time.localtime(r["ts"]))
        th = threads.label(store, r["thread_id"])
        head = f"[{when} · turn {r['turn_no']} · {r['role']}" + (f' · thread "{th}"' if th else "") + "]"
        line = f"- {head} {snippet(r['text'], SNIPPET_CHARS)}"
        if used + len(line) > budget:
            break
        lines.append(line)
        ids.append(r["id"])
        used += len(line) + 1
    return "\n".join(lines), ids


def build_context(store: Store, gstore: Store, session_id: str, prompt: str,
                  query_vec=None) -> tuple[str, dict]:
    s = store.session(session_id)
    boundary = s["compact_boundary"]
    info = {"instructions": 0, "recalled": 0}

    # 1. instructions that have left the context window
    away = [i for i in _instructions(store, gstore) if _out_of_context(i, session_id, boundary)]
    users_since = store.db.execute(
        "SELECT COUNT(*) FROM turns WHERE session_id=? AND role='user' AND turn_no>?",
        (session_id, boundary),
    ).fetchone()[0]
    qset = set(terms(prompt))
    if away and users_since > 0 and users_since % max(PIN_EVERY, 1) == 0:
        chosen = away  # periodic full refresh; SessionStart covers the first prompt
    else:
        chosen = [i for i in away if jaccard(qset, set(json.loads(i["terms"]))) >= 0.1
                  or (qset & set(json.loads(i["terms"])) and len(qset) <= 6)]
    parts = []
    if chosen:
        parts.append(
            "Standing instructions the user gave earlier (still in force unless the user "
            "changes them):\n" + _format_instructions(chosen, INSTR_BUDGET)
        )
        info["instructions"] = len(chosen)

    # 2. recalled turns that have left the context window
    if RETRIEVAL():
        recent = {i for ids in store.recent_injected(session_id) for i in ids}
        prev = store.last_turn(session_id, "assistant")
        query = prompt
        if prev is not None and len(terms(prompt)) < 6:
            query += " " + prev["text"][:200]  # resolve "do that again"
        hits = R.retrieve(store, session_id, query, k=K, query_vec=query_vec, exclude=recent)
        if hits:
            used = sum(len(p) for p in parts)
            block, ids = _format_hits(store, hits, max(0, BUDGET_CHARS - used - 200))
            if block:
                parts.append(
                    "Recalled from earlier in this project (older context; the user's "
                    "current message takes precedence):\n" + block
                )
                store.push_injected(session_id, ids)
                info["recalled"] = len(ids)

    if not parts:
        return "", info
    return "<context-chain>\n" + "\n\n".join(parts) + "\n</context-chain>", info


# ---- handlers --------------------------------------------------------------

def _stores(data: dict) -> tuple[Store, Store]:
    return Store.for_project(data.get("cwd")), Store.global_store()


def _index(store: Store, session_id: str, role: str, text: str, vector=None) -> int | None:
    tid = store.add_turn(session_id, role, text)
    if tid is None:
        return None
    if vector is not None:
        store.db.execute(
            "INSERT OR REPLACE INTO embeddings(turn_id, model, vec) VALUES (?,?,?)",
            (tid, embed.model_name(), V.pack(vector)),
        )
    threads.assign(store, tid, vector)
    return tid


def user_prompt_submit(data: dict) -> str | None:
    t0 = time.time()
    prompt = data.get("prompt") or ""
    sid = data.get("session_id") or "unknown"
    if DISABLED() or not prompt.strip() or _automated(prompt):
        return None
    store, gstore = _stores(data)
    try:
        qvec = None
        vecs = embed.embed([prompt[:2000]])
        if vecs:
            qvec = vecs[0]
        is_command = prompt.lstrip().startswith("/")
        ctx, info = build_context(store, gstore, sid, prompt, qvec)
        if not is_command:
            tid = _index(store, sid, "user", prompt, qvec)
            if tid:
                I.harvest(store, prompt, sid, store.turn(tid)["turn_no"])
        _metric("UserPromptSubmit", t0, dense=qvec is not None, **info)
        if not ctx:
            return None
        return json.dumps({"hookSpecificOutput": {
            "hookEventName": "UserPromptSubmit", "additionalContext": ctx}})
    finally:
        store.close()
        gstore.close()


def stop(data: dict) -> str | None:
    t0 = time.time()
    msg = data.get("last_assistant_message") or ""
    if DISABLED() or not msg.strip():
        return None
    store = Store.for_project(data.get("cwd"))
    try:
        sid = data.get("session_id") or "unknown"
        vecs = embed.embed([msg[:4000]], deadline=2)
        _index(store, sid, "assistant", msg, vecs[0] if vecs else None)
        _backfill_embeddings(store)
        _metric("Stop", t0)
    finally:
        store.close()
    return None


def _backfill_embeddings(store: Store, limit: int = 16) -> None:
    """Embed turns stored while the daemon was cold."""
    if not embed.available():
        return
    rows = store.db.execute(
        "SELECT t.id, t.text FROM turns t LEFT JOIN embeddings e ON e.turn_id=t.id "
        "WHERE e.turn_id IS NULL ORDER BY t.id DESC LIMIT ?", (limit,)
    ).fetchall()
    if not rows:
        return
    vecs = embed.embed([r["text"][:4000] for r in rows], deadline=3, spawn=False)
    if not vecs:
        return
    for r, v in zip(rows, vecs):
        store.db.execute(
            "INSERT OR REPLACE INTO embeddings(turn_id, model, vec) VALUES (?,?,?)",
            (r["id"], embed.model_name(), V.pack(v)),
        )


def pre_compact(data: dict) -> str | None:
    """Stdout here becomes extra instructions for the compaction summary."""
    if DISABLED():
        return None
    store, gstore = _stores(data)
    try:
        items = I.active(store) if INSTRUCTIONS() else []
        if not items:
            return None
        return (
            "When summarising, copy these standing user instructions verbatim into the "
            "summary under a heading 'Standing instructions':\n"
            + _format_instructions(items, 6000)
        )
    finally:
        store.close()
        gstore.close()


def post_compact(data: dict) -> str | None:
    if DISABLED():
        return None
    store = Store.for_project(data.get("cwd"))
    try:
        sid = data.get("session_id") or "unknown"
        summary = data.get("compact_summary") or ""
        if summary.strip():
            store.add_turn(sid, "summary", summary)
        store.mark_compaction(sid)
    finally:
        store.close()
    return None


def session_start(data: dict) -> str | None:
    t0 = time.time()
    if DISABLED():
        return None
    source = data.get("source") or "startup"
    sid = data.get("session_id") or "unknown"
    store, gstore = _stores(data)
    try:
        if source == "compact":
            store.mark_compaction(sid)
        else:
            store.session(sid)
        if source in ("startup", "clear", "resume"):
            from . import setup
            setup.start_background()  # first run: install fastembed + model, off the hot path
            embed.embed(["warm up"], deadline=0.05)  # start the daemon early
        s = store.session(sid)
        items = [i for i in _instructions(store, gstore)
                 if _out_of_context(i, sid, s["compact_boundary"])]
        _metric("SessionStart", t0, source=source, instructions=len(items))
        if not items:
            return None
        ctx = ("<context-chain>\nStanding instructions the user gave earlier (still in force "
               "unless the user changes them):\n" + _format_instructions(items, INSTR_BUDGET)
               + "\n</context-chain>")
        return json.dumps({"hookSpecificOutput": {
            "hookEventName": "SessionStart", "additionalContext": ctx}})
    finally:
        store.close()
        gstore.close()


HANDLERS = {
    "UserPromptSubmit": user_prompt_submit,
    "Stop": stop,
    "PreCompact": pre_compact,
    "PostCompact": post_compact,
    "SessionStart": session_start,
}
