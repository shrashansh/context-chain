#!/usr/bin/env python3
"""context-chain entry point.

  cc.py hook <Event>          run a Claude Code hook (reads JSON on stdin)
  cc.py pin [--global] TEXT   pin a standing instruction
  cc.py forget REF            retire an instruction by id or text
  cc.py promote ID            move an instruction into ./CLAUDE.md
  cc.py show                  list instructions, threads and stats
  cc.py search QUERY          search everything stored for this project
  cc.py setup                 install semantic search now (normally automatic)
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


def cmd_show(_: list[str]) -> int:
    store, g = Store.for_project(os.getcwd()), Store.global_store()
    print("Standing instructions")
    any_ = False
    for label, st in (("global", g), ("project", store)):
        for i in I.active(st):
            any_ = True
            tag = "global" if label == "global" else f"#{i['id']}"
            print(f"  [{tag}] {i['text']}  ({i['source']})")
    if not any_:
        print("  (none yet)")
    print("\nRecent threads")
    for th in store.db.execute("SELECT * FROM threads ORDER BY id DESC LIMIT 8"):
        print(f"  {th['label']}  ({th['n']} turns)")
    st = store.stats()
    print(f"\nStored: {st['turns']} turns in {st['sessions']} sessions, "
          f"{st['embedded']} embedded.")
    print(f"Semantic search: {setup.describe()}")
    print(f"Database: {store.path}")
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
    fn = {"pin": cmd_pin, "forget": cmd_forget, "promote": cmd_promote,
          "show": cmd_show, "search": cmd_search}.get(cmd)
    if fn is None:
        print(__doc__)
        return 1
    return fn(rest)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
