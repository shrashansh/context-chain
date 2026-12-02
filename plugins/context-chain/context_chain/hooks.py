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

BUDGET_CHARS = int(os.environ.get("CONTEXT_CHAIN_BUDGET", "4000"))
INSTR_BUDGET = 2400
SNIPPET_CHARS = 500          # verbatim mode only
DISTILL_CHARS = 220          # one sentence per recalled turn
K = int(os.environ.get("CONTEXT_CHAIN_K", "3"))
RECALL_MODE = lambda: os.environ.get("CONTEXT_CHAIN_RECALL", "distilled").lower()  # noqa: E731
EDIT_TOOLS = {"Edit", "Write", "MultiEdit", "NotebookEdit"}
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


def _instructions(store: Store, gstore: Store, kinds=("rule",)) -> list[dict]:
    """Active memories of the given kinds, global ones first."""
    if not INSTRUCTIONS():
        return []
    out = []
    for kind in kinds:
        out += [dict(i, _global=True) for i in I.active(gstore, kind)]
        out += I.active(store, kind)
    return out


HEADINGS = {
    "rule": "Rules the user gave earlier (still in force unless the user changes them):",
    "decision": "Project decisions and facts recorded earlier:",
    "attempt": "Tried earlier in this project and failed (avoid repeating unless something changed):",
}


def _mem_line(i: dict, cwd: str | None) -> str:
    tag = "global" if i.get("_global") else f"#{i['id']}"
    line = f"- [{tag}] {snippet(i['text'], 300)}"
    a = I.age(i.get("updated_at") or i.get("created_at"))
    if a and i["kind"] != "rule":
        line += f" ({a})"
    gone = I.stale_paths(i, cwd)
    if gone:
        line += f" [may be stale: {', '.join(gone[:2])} no longer exists]"
    return line


def _format_memories(items: list[dict], budget: int, cwd: str | None = None) -> tuple[str, list[dict]]:
    """Group by kind under short headings; returns (text, items actually used)."""
    blocks, used, kept = [], 0, []
    for kind in ("rule", "decision", "attempt"):
        lines = []
        for i in items:
            if i.get("kind", "rule") != kind:
                continue
            line = _mem_line(i, cwd)
            if used + len(line) > budget:
                break
            lines.append(line)
            kept.append(i)
            used += len(line) + 1
        if lines:
            blocks.append(HEADINGS[kind] + "\n" + "\n".join(lines))
    return "\n\n".join(blocks), kept


def _format_instructions(items: list[dict], budget: int) -> str:
    return _format_memories(items, budget)[0]


def _relevant(mem: dict, qset: set) -> bool:
    mset = set(json.loads(mem["terms"]))
    shared = qset & mset
    if not shared:
        return False
    return (len(shared) >= 2 or jaccard(qset, mset) >= 0.15
            or any(R._distinctive(t) for t in shared))


def _distill(store: Store, text: str, qset: set) -> str:
    """The single most relevant sentence of a recalled turn, by shared rare terms."""
    from .text import split_sentences

    best, best_score = None, -1.0
    for sent in split_sentences(text):
        shared = qset & set(terms(sent))
        score = R._evidence(store, shared) if shared else 0.0
        if score > best_score:
            best, best_score = sent, score
    return snippet(best or text, DISTILL_CHARS)


def _format_recall(store: Store, hits: list[R.Hit], qset: set, budget: int,
                   avoid: list[set]) -> tuple[str, list[int]]:
    rows = [store.turn(h.turn_id) for h in hits]
    rows.sort(key=lambda r: (r["session_id"], r["turn_no"]))
    lines, used, ids, seen = [], 0, [], []
    for r in rows:
        if RECALL_MODE() == "verbatim":
            body = snippet(r["text"], SNIPPET_CHARS)
        else:
            body = _distill(store, r["text"], qset)
            bset = set(terms(body))
            if any(jaccard(bset, a) >= 0.5 for a in avoid + seen):
                continue  # already said by a memory or another recalled line
            seen.append(bset)
        when = I.age(r["ts"])
        line = f"- ({r['role']}, turn {r['turn_no']}, {when}) {body}"
        if used + len(line) > budget:
            break
        lines.append(line)
        ids.append(r["id"])
        used += len(line) + 1
    return "\n".join(lines), ids


def _log_injection(store: Store, session_id: str, event: str, ctx: str, items: list[dict]) -> None:
    store.db.execute(
        "INSERT INTO injections(session_id, ts, event, chars, items) VALUES (?,?,?,?,?)",
        (session_id, time.time(), event, len(ctx), json.dumps(items)),
    )


def build_context(store: Store, gstore: Store, session_id: str, prompt: str,
                  query_vec=None, cwd: str | None = None) -> tuple[str, dict]:
    s = store.session(session_id)
    boundary = s["compact_boundary"]
    info = {"instructions": 0, "memories": 0, "recalled": 0, "chars": 0}
    log: list[dict] = []
    qset = set(terms(prompt))
    recent = {i for ids in store.recent_injected(session_id) for i in ids}

    # 1. memories that have left the context window
    away = [i for i in _instructions(store, gstore, I.KINDS)
            if _out_of_context(i, session_id, boundary)]
    users_since = store.db.execute(
        "SELECT COUNT(*) FROM turns WHERE session_id=? AND role='user' AND turn_no>?",
        (session_id, boundary),
    ).fetchone()[0]
    refresh = users_since > 0 and users_since % max(PIN_EVERY, 1) == 0
    chosen = []
    for i in away:
        if -i["id"] in recent and not i.get("_global"):
            continue  # injected in the last few prompts already
        if i["kind"] == "rule" and refresh:
            chosen.append((i, "periodic refresh of standing rules"))
        elif _relevant(i, qset):
            chosen.append((i, "shares terms with the prompt"))
    parts = []
    mem_text, kept = _format_memories([c[0] for c in chosen], INSTR_BUDGET, cwd)
    if mem_text:
        parts.append(mem_text)
        why = {id(c[0]): c[1] for c in chosen}
        for i in kept:
            log.append({"kind": i["kind"], "id": i["id"], "global": bool(i.get("_global")),
                        "why": why.get(id(i), "")})
        info["instructions"] = sum(1 for i in kept if i["kind"] == "rule")
        info["memories"] = len(kept)

    # 2. recalled conversation that has left the context window
    if RETRIEVAL() and RECALL_MODE() != "off":
        prev = store.last_turn(session_id, "assistant")
        query = prompt
        if prev is not None and len(terms(prompt)) < 6:
            query += " " + prev["text"][:200]  # resolve "do that again"
        hits = R.retrieve(store, session_id, query, k=K, query_vec=query_vec,
                          exclude={i for i in recent if i > 0})
        if hits:
            used = sum(len(p) for p in parts)
            avoid = [set(json.loads(i["terms"])) for i in kept]
            block, ids = _format_recall(store, hits, qset, max(0, BUDGET_CHARS - used - 200), avoid)
            if block:
                parts.append("From earlier conversation (older context; the user's current "
                             "message takes precedence):\n" + block)
                info["recalled"] = len(ids)
                for tid in ids:
                    log.append({"kind": "turn", "id": tid, "why": "retrieved for the prompt"})
                store.push_injected(session_id, ids + [-i["id"] for i in kept if not i.get("_global")])
    elif kept:
        store.push_injected(session_id, [-i["id"] for i in kept if not i.get("_global")])

    if not parts:
        return "", info
    ctx = "<context-chain>\n" + "\n\n".join(parts) + "\n</context-chain>"
    info["chars"] = len(ctx)
    _log_injection(store, session_id, "UserPromptSubmit", ctx, log)
    return ctx, info


def _anchors(store: Store, session_id: str, cwd: str | None, files: int = 15) -> str:
    """Files touched this session and recent failures: details summaries lose."""
    rows = store.db.execute(
        "SELECT target, MAX(id) m FROM actions WHERE session_id=? AND tool IN "
        "('Edit','Write','MultiEdit','NotebookEdit') AND ok=1 GROUP BY target ORDER BY m DESC LIMIT ?",
        (session_id, files),
    ).fetchall()
    out = []
    if rows:
        out.append("Files changed in this session: " + ", ".join(
            os.path.relpath(r["target"], cwd) if cwd and os.path.isabs(r["target"] or "") else (r["target"] or "")
            for r in rows))
    errs = store.db.execute(
        "SELECT target, error FROM actions WHERE session_id=? AND ok=0 ORDER BY id DESC LIMIT 3",
        (session_id,),
    ).fetchall()
    if errs:
        out.append("Most recent failures: " + "; ".join(
            f"`{snippet(e['target'] or '', 80)}` -> {snippet((e['error'] or 'failed').splitlines()[0] if e['error'] else 'failed', 100)}"
            for e in errs))
    return "\n".join(out)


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
        ctx, info = build_context(store, gstore, sid, prompt, qvec, data.get("cwd"))
        if not is_command:
            tid = _index(store, sid, "user", prompt, qvec)
            if tid:
                I.harvest(store, prompt, sid, store.turn(tid)["turn_no"], data.get("cwd"))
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
        sid = data.get("session_id") or "unknown"
        cwd = data.get("cwd")
        items = I.active(store, "rule") + I.active(store, "decision")[-15:] if INSTRUCTIONS() else []
        mem, _ = _format_memories(items, 6000, cwd)
        anchors = _anchors(store, sid, cwd)
        if not (mem or anchors):
            return None
        return (
            "When summarising, keep the following verbatim in the summary under a heading "
            "'Anchors' (exact file paths, commands, errors, rules and decisions are what later "
            "work depends on):\n" + "\n\n".join(p for p in (mem, anchors) if p)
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
        cwd = data.get("cwd")
        rules = [i for i in _instructions(store, gstore, ("rule",))
                 if _out_of_context(i, sid, s["compact_boundary"])]
        decisions = [i for i in _instructions(store, gstore, ("decision",))
                     if _out_of_context(i, sid, s["compact_boundary"])][-12:]
        mem, kept = _format_memories(rules + decisions, INSTR_BUDGET, cwd)
        anchors = _anchors(store, sid, cwd) if source == "compact" else ""
        body = "\n\n".join(p for p in (mem, anchors) if p)
        _metric("SessionStart", t0, source=source, chars=len(body) + 34 if body else 0,
                instructions=sum(1 for i in kept if i["kind"] == "rule"), memories=len(kept))
        if not body:
            return None
        ctx = "<context-chain>\n" + body + "\n</context-chain>"
        _log_injection(store, sid, f"SessionStart:{source}", ctx,
                       [{"kind": i["kind"], "id": i["id"], "global": bool(i.get("_global")),
                         "why": "out of context at session start"} for i in kept]
                       + ([{"kind": "anchors", "id": 0, "why": "after compaction"}] if anchors else []))
        return json.dumps({"hookSpecificOutput": {
            "hookEventName": "SessionStart", "additionalContext": ctx}})
    finally:
        store.close()
        gstore.close()


def _failed(data: dict) -> tuple[bool, str]:
    if data.get("hook_event_name") == "PostToolUseFailure":
        return True, str(data.get("error") or data.get("tool_response") or "failed")
    resp = data.get("tool_response")
    if isinstance(resp, dict):
        for k in ("exit_code", "exitCode", "returncode", "returnCode"):
            if isinstance(resp.get(k), int) and resp[k] != 0:
                return True, str(resp.get("stderr") or resp.get("stdout") or f"exit {resp[k]}")
        if resp.get("is_error") or resp.get("isError") or resp.get("interrupted"):
            return True, str(resp.get("stderr") or resp.get("error") or "failed")
    return False, ""


def post_tool_use(data: dict) -> str | None:
    """Record what Claude did: files changed, commands run, what failed."""
    t0 = time.time()
    tool = data.get("tool_name") or ""
    if DISABLED() or tool not in EDIT_TOOLS | {"Bash"}:
        return None
    from .text import redact

    store = Store.for_project(data.get("cwd"))
    try:
        sid = data.get("session_id") or "unknown"
        ti = data.get("tool_input") or {}
        if tool in EDIT_TOOLS:
            target = ti.get("file_path") or ti.get("notebook_path")
        else:
            target = ti.get("command")
        target = redact(str(target or ""))[:300]
        failed, err = _failed(data)
        err = redact(err)[:500] if failed else None
        turn_no = store.session(sid)["turn_count"]
        store.db.execute(
            "INSERT INTO actions(session_id, turn_no, ts, tool, target, ok, error) VALUES (?,?,?,?,?,?,?)",
            (sid, turn_no, time.time(), tool, target, 0 if failed else 1, err),
        )
        if failed and target:
            I.add_attempt(store, target, err or "failed", sid, turn_no, data.get("cwd"))
        _metric("PostToolUse", t0, tool=tool, failed=failed)
    finally:
        store.close()
    return None


HANDLERS = {
    "UserPromptSubmit": user_prompt_submit,
    "Stop": stop,
    "PreCompact": pre_compact,
    "PostCompact": post_compact,
    "SessionStart": session_start,
    "PostToolUse": post_tool_use,
    "PostToolUseFailure": post_tool_use,
}
