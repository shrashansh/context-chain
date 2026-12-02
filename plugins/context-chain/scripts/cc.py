#!/usr/bin/env python3
"""context-chain entry point.

  cc.py hook <Event>          run a Claude Code hook (reads JSON on stdin)
  cc.py pin [--global] TEXT   pin a standing rule
  cc.py remember TEXT         store a rule or decision (kind is detected)
  cc.py edit ID TEXT          reword a memory
  cc.py forget REF            retire a memory by id or text
  cc.py promote ID            move a rule into ./CLAUDE.md
  cc.py show                  list memories, threads and stats
  cc.py why [N]               what was injected recently, why, and its token cost
  cc.py search QUERY          search everything stored for this project
  cc.py setup                 install local semantic search (one-time, opt-in)
  cc.py daemon                run the embedding daemon (normally auto-started)
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

from context_chain import embed, hooks, instructions as I, setup  # noqa: E402
from context_chain.store import Store, home  # noqa: E402
from context_chain.text import snippet, terms  # noqa: E402


def run_hook(event: str) -> int:
    try:
        raw = sys.stdin.read()
        data = json.loads(raw) if raw.strip() else {}
        if os.environ.get("CONTEXT_CHAIN_DEBUG"):
            with open(home() / "hook-inputs.jsonl", "a") as f:
                f.write(raw.strip() + "\n")
        out = hooks.HANDLERS[event](data)
        if out:
            sys.stdout.write(out)
    except Exception as e:  # never break the user's turn
        try:
            with open(home() / "errors.log", "a") as f:
                f.write(f"{event}: {type(e).__name__}: {e}\n")
        except OSError:
            pass
    return 0


def _session_id() -> str | None:
    return os.environ.get("CLAUDE_SESSION_ID")


def cmd_pin(args: list[str]) -> int:
    text = " ".join(args).strip()
    glob = text.startswith("--global")
    if glob:
        text = text[len("--global"):].strip()
    if not text:
        print("Usage: /pin [--global] <instruction>")
        return 1
    store = Store.global_store() if glob else Store.for_project(os.getcwd())
    sid = _session_id()
    turn_no = store.session(sid)["turn_count"] if sid and not glob else None
    r = I.add(store, text, "pin", sid, turn_no)
    where = "global" if glob else "this project"
    if r["status"] == "duplicate":
        print(f"Already pinned as #{r['id']} ({where}).")
    else:
        msg = f"Pinned #{r['id']} for {where}: {text}"
        if r["superseded"]:
            msg += f"\nReplaced older instruction(s): {', '.join('#' + str(i) for i in r['superseded'])}"
        print(msg)
    return 0


def cmd_forget(args: list[str]) -> int:
    ref = " ".join(args).strip()
    removed = []
    for store in (Store.for_project(os.getcwd()), Store.global_store()):
        removed += I.forget(store, ref)
    print(f"Retired: {', '.join('#' + str(i) for i in removed)}" if removed
          else f"No active instruction matches '{ref}'.")
    return 0


def cmd_promote(args: list[str]) -> int:
    path = I.promote(Store.for_project(os.getcwd()), " ".join(args), os.getcwd())
    print(f"Moved to {path}. Claude Code re-reads it after every compaction." if path
          else "No active project instruction with that id.")
    return 0


def cmd_remember(args: list[str]) -> int:
    text = " ".join(args).strip()
    if not text:
        print("Usage: /context-chain:remember <rule or decision>")
        return 1
    store = Store.for_project(os.getcwd())
    kind = I.classify(text)
    r = I.add(store, text, "remember", _session_id(), None, kind, os.getcwd())
    print(f"Remembered #{r['id']} as a {kind}: {text}" if r["status"] == "added"
          else f"Already stored as #{r['id']}.")
    if r.get("superseded"):
        print(f"Replaced: {', '.join('#' + str(i) for i in r['superseded'])}")
    return 0


def cmd_edit(args: list[str]) -> int:
    if len(args) == 1:
        args = args[0].split(None, 1)
    if len(args) < 2:
        print("Usage: /context-chain:edit <#id> <new text>")
        return 1
    ok = I.edit(Store.for_project(os.getcwd()), args[0], " ".join(args[1:]))
    print(f"Updated #{ok}." if ok else "No active memory with that id.")
    return 0


def cmd_show(_: list[str]) -> int:
    store, g = Store.for_project(os.getcwd()), Store.global_store()
    cwd = os.getcwd()
    names = {"rule": "Rules", "decision": "Decisions and project facts", "attempt": "Failed attempts"}
    for kind in I.KINDS:
        rows = [dict(i, _global=True) for i in I.active(g, kind)] + I.active(store, kind)
        print(f"{names[kind]} ({len(rows)})")
        if not rows:
            print("  (none)")
        for i in rows[-25:]:
            tag = "global" if i.get("_global") else f"#{i['id']}"
            extra = [i["source"], I.age(i.get("updated_at") or i.get("created_at"))]
            if i.get("turn_no"):
                extra.append(f"from turn {i['turn_no']}")
            old = store.db.execute("SELECT id FROM instructions WHERE superseded_by=?", (i["id"],)).fetchall()
            if old and not i.get("_global"):
                extra.append("replaced " + ", ".join(f"#{o['id']}" for o in old))
            gone = I.stale_paths(i, cwd)
            if gone:
                extra.append("STALE? missing " + ", ".join(gone))
            print(f"  [{tag}] {i['text']}  ({'; '.join(e for e in extra if e)})")
        print()
    print("Recent threads")
    for th in store.db.execute("SELECT * FROM threads ORDER BY id DESC LIMIT 6"):
        print(f"  {th['label']}  ({th['n']} turns)")
    st = store.stats()
    inj = store.db.execute("SELECT COUNT(*), COALESCE(SUM(chars),0) FROM injections").fetchone()
    print(f"\nStored: {st['turns']} turns in {st['sessions']} sessions, {st['actions']} tool actions, "
          f"{st['embedded']} embedded.")
    print(f"Injected so far: {inj[0]} times, about {inj[1] // 4} tokens in total. "
          f"See /context-chain:why for details.")
    print(f"Semantic search: {setup.describe()}")
    print(f"Database: {store.path}")
    return 0


def cmd_why(args: list[str]) -> int:
    n = int(args[0]) if args and args[0].isdigit() else 5
    store, g = Store.for_project(os.getcwd()), Store.global_store()
    rows = store.db.execute("SELECT * FROM injections ORDER BY id DESC LIMIT ?", (n,)).fetchall()
    if not rows:
        print("Nothing injected yet in this project.")
        return 0
    for r in reversed(rows):
        when = I.age(r["ts"])
        print(f"{r['event']} ({when}): {r['chars']} chars, about {r['chars'] // 4} tokens")
        for it in json.loads(r["items"]):
            if it["kind"] == "turn":
                t = store.turn(it["id"])
                label = f"turn {t['turn_no']}: {snippet(t['text'], 90)}" if t else f"turn id {it['id']}"
            elif it["kind"] == "anchors":
                label = "files changed and recent failures"
            else:
                st = g if it.get("global") else store
                m = st.db.execute("SELECT text FROM instructions WHERE id=?", (it["id"],)).fetchone()
                label = f"#{it['id']}: {snippet(m['text'], 90) if m else '(deleted)'}"
            print(f"  - {it['kind']} {label}  <- {it.get('why', '')}")
    tot = store.db.execute("SELECT COUNT(*), COALESCE(SUM(chars),0) FROM injections").fetchone()
    print(f"\nAll time in this project: {tot[0]} injections, about {tot[1] // 4} tokens.")
    return 0


def cmd_search(args: list[str]) -> int:
    store = Store.for_project(os.getcwd())
    q = " OR ".join('"' + t + '"' for t in dict.fromkeys(terms(" ".join(args))))
    if not q:
        print("Usage: /recall <query>")
        return 1
    rows = store.db.execute(
        "SELECT t.* FROM turns_fts f JOIN turns t ON t.id=f.rowid WHERE turns_fts MATCH ? "
        "ORDER BY bm25(turns_fts) LIMIT 8", (q,)
    ).fetchall()
    for r in rows:
        print(f"- [turn {r['turn_no']} · {r['role']}] {snippet(r['text'], 300)}")
    if not rows:
        print("Nothing found.")
    return 0


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 1
    cmd, rest = argv[0], argv[1:]
    if cmd == "hook":
        return run_hook(rest[0])
    if cmd == "setup":
        st = setup.run()
        return 0 if st.get("status") == "ready" else 1
    if cmd == "daemon":
        embed.serve()
        return 0
    fn = {"pin": cmd_pin, "forget": cmd_forget, "promote": cmd_promote, "show": cmd_show,
          "search": cmd_search, "remember": cmd_remember, "edit": cmd_edit, "why": cmd_why}.get(cmd)
    if fn is None:
        print(__doc__)
        return 1
    return fn(rest)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
