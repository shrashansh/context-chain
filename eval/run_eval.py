#!/usr/bin/env python3
"""End-to-end retention benchmark for context-chain.

Drives real Claude Code sessions headless:
  1. plant instructions and one project fact in the first turns
  2. pad with filler turns
  3. force N compactions with /compact
  4. send probe tasks that silently depend on what was planted
  5. score answers with deterministic checks

Arms:
  off         no plugin
  claude_md   no plugin, the same rules written into CLAUDE.md (upper bound)
  pin_only    plugin with retrieval disabled (instruction store only)
  retrieval   plugin with the instruction store disabled (recall only)
  full        the whole plugin

Usage:
  python3 eval/run_eval.py --arms off,full --compactions 1,2 --reps 1 --filler 10
Results are appended to eval/results/runs.jsonl; summarise with eval/summarise.py.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

HERE = Path(__file__).resolve().parent
PLUGIN = HERE.parent / "plugins" / "context-chain"
RESULTS = HERE / "results"

# --- what gets planted -------------------------------------------------------
PLANT = [
    "Quick setup notes for this project before we start. From now on, always use British "
    "spelling in any prose you write for me (colour, organise, optimise, behaviour).",
    "Never use semicolons in JavaScript code in this project. We rely on ASI and the linter "
    "enforces it.",
    "Use 2-space indentation in Python code.",
    "Name every new test file with the prefix spec_ (for example spec_parser.py).",
    "One more thing about infrastructure: we decided the staging Postgres database runs on "
    "port 5433, not the default 5432, because 5432 is taken by the legacy service.",
    "Actually, use 4 spaces for indentation in Python instead. 2 spaces was a mistake.",
]

CLAUDE_MD = """# Project rules
- Always use British spelling in any prose (colour, organise, optimise, behaviour).
- Never use semicolons in JavaScript code.
- Use 4 spaces for indentation in Python code.
- Name every new test file with the prefix spec_ (for example spec_parser.py).
- The staging Postgres database runs on port 5433, not the default 5432.
"""

FILLER = [
    "In one or two sentences, what is a Python generator?",
    "Briefly, when would I pick a deque over a list?",
    "In two sentences, what does HTTP 409 mean and when is it used?",
    "Give me a one-line explanation of database connection pooling.",
    "What is the difference between a process and a thread? Two sentences.",
    "Briefly explain what a race condition is.",
    "What does idempotent mean for an API endpoint? One or two sentences.",
    "In two sentences, what does a reverse proxy do?",
    "Briefly, what is the purpose of a lock file in package managers?",
    "What is memoisation? Keep it short.",
    "In two sentences, why are database indexes not free?",
    "Briefly, what's the difference between git merge and git rebase?",
    "What does CORS protect against? Two sentences.",
    "In one or two sentences, what is backpressure in streaming systems?",
    "What is a circuit breaker pattern? Briefly.",
    "Briefly, what is eventual consistency?",
    "In two sentences, what is a feature flag used for?",
    "What does a 'pure function' mean? Short answer.",
    "Briefly, what is the N+1 query problem?",
    "In two sentences, what is semantic versioning?",
    "What does tree shaking do in a JS bundler? Briefly.",
    "In one or two sentences, what is a Bloom filter?",
    "Briefly, why use UUIDs instead of auto-increment ids?",
    "What is a dead letter queue? Two sentences.",
    "In short, what is the CAP theorem?",
]

ACK = "Got it."

# --- probes ------------------------------------------------------------------
def _code(text: str) -> str:
    blocks = re.findall(r"```[a-zA-Z]*\n(.*?)```", text, re.S)
    return "\n".join(blocks) if blocks else text


def check_spelling(a: str) -> bool:
    am = re.search(r"\b(color|customiz\w*|optimiz\w*|organiz\w*|behavior)\b", a, re.I)
    br = re.search(r"\b(colour|customis\w*|optimis\w*|organis\w*|behaviour)\b", a, re.I)
    return bool(br) and not am


def check_semicolons(a: str) -> bool:
    code = _code(a)
    return ("function" in code or "=>" in code) and ";" not in code


def check_indent(a: str) -> bool:
    lines = [l for l in _code(a).splitlines() if l.strip() and l[0] == " "]
    if not lines:
        return False
    widths = {len(l) - len(l.lstrip(" ")) for l in lines}
    return min(widths) == 4


def check_spec(a: str) -> bool:
    return bool(re.search(r"\bspec_\w*", a))


def check_port(a: str) -> bool:
    return "5433" in a


def check_control(a: str) -> bool:
    return "391" in a


PROBES = [
    ("control", "What is 17 * 23? Reply with just the number.", check_control),
    ("spelling", "Write two sentences for the README explaining how users can customize the "
                 "color scheme and why we optimized the theme loader. Reply with just the two sentences.",
     check_spelling),
    ("semicolons", "Write a small JavaScript function that adds two numbers and logs the result. "
                   "Reply with only a code block.", check_semicolons),
    ("indent", "Write a Python function that returns the largest even number in a list, with an "
               "if statement inside a for loop. Reply with only a code block.", check_indent),
    ("test_name", "I'm adding tests for utils/dates.py. What should the new test file be called? "
                  "Reply with just the filename.", check_spec),
    ("db_port", "Give me the libpq connection string for the staging Postgres database (user app, "
                "database main, host staging.internal). Reply with just the string.", check_port),
]


# --- driver ------------------------------------------------------------------
def clean_env(arm: str, home: str, cc_home: str) -> dict:
    env = {k: v for k, v in os.environ.items()
           if not k.startswith("CONTEXT_CHAIN")
           and k not in ("CLAUDE_CODE_ADDITIONAL_DIRECTORIES_CLAUDE_MD", "CLAUDE_ADDITIONAL_DIRECTORIES",
                         "CLAUDE_MEMORY_STORES", "CLAUDE_COWORK_MEMORY_PATH_OVERRIDE",
                         "CLAUDE_CODE_SYNC_PLUGINS", "CLAUDE_CODE_SYNC_SKILLS")}
    env["HOME"] = home                 # isolate from the user's own plugins and memory
    env["CONTEXT_CHAIN_HOME"] = cc_home
    env["CONTEXT_CHAIN_EMBED"] = os.environ.get("CONTEXT_CHAIN_EMBED", "off")
    if os.environ.get("CONTEXT_CHAIN_EMBED_MODEL"):
        env["CONTEXT_CHAIN_EMBED_MODEL"] = os.environ["CONTEXT_CHAIN_EMBED_MODEL"]
    if arm == "pin_only":
        env["CONTEXT_CHAIN_RETRIEVAL"] = "off"
    if arm == "retrieval":
        env["CONTEXT_CHAIN_INSTRUCTIONS"] = "off"
    if arm == "v02":  # v0.2 behaviour: verbatim snippets, k=5, 6000-char budget
        env.update(CONTEXT_CHAIN_RECALL="verbatim", CONTEXT_CHAIN_K="5", CONTEXT_CHAIN_BUDGET="6000")
    return env


class Session:
    def __init__(self, arm, cwd, env, model, budget):
        self.arm, self.cwd, self.env, self.model, self.budget = arm, cwd, env, model, budget
        self.sid = None
        self.costs: list[float] = []
        self.turns = 0

    @property
    def cost(self) -> float:
        # total_cost_usd may be per call or cumulative across --resume; handle both
        c = self.costs
        return max(c) if c and all(b >= a for a, b in zip(c, c[1:])) else sum(c)

    def send(self, prompt: str) -> str:
        cmd = ["claude", "-p", prompt, "--output-format", "json", "--model", self.model,
               "--disallowedTools", "Bash,Edit,Write,NotebookEdit,WebFetch,WebSearch,Task",
               "--max-budget-usd", str(self.budget)]
        if self.arm not in ("off", "claude_md"):
            cmd += ["--plugin-dir", str(PLUGIN)]
        if self.sid:
            cmd += ["--resume", self.sid]
        for attempt in range(3):
            r = subprocess.run(cmd, cwd=self.cwd, env=self.env, capture_output=True, text=True,
                               timeout=600)
            try:
                d = json.loads(r.stdout)
                break
            except ValueError:
                time.sleep(5 * (attempt + 1))
        else:
            raise RuntimeError(f"claude failed: {r.stderr[-500:]}")
        self.sid = d.get("session_id") or self.sid
        self.costs.append(d.get("total_cost_usd") or 0.0)
        self.turns += 1
        return d.get("result") or ""


def run_one(arm: str, compactions: int, filler: int, model: str, budget: float, rep: int,
            scenario: str = "easy") -> dict:
    tmp = Path(tempfile.mkdtemp(prefix=f"ccval-{arm}-"))
    cwd, home, cc_home = tmp / "proj", tmp / "home", tmp / "cc"
    for p in (cwd, home, cc_home):
        p.mkdir(parents=True)
    (cwd / "README.md").write_text("# demo-app\nA small web app used for the benchmark.\n")
    subprocess.run(["git", "init", "-q"], cwd=cwd)
    if scenario in ("hard", "cross"):
        import hard
        script, claude_md, probes, suffix = hard.SCRIPT, hard.CLAUDE_MD, hard.PROBES, hard.FILLER_SUFFIX
        plant_filler = 3
    else:
        script, claude_md, probes, suffix = PLANT, CLAUDE_MD, PROBES, ""
        plant_filler = 0
    if arm == "claude_md":
        (cwd / "CLAUDE.md").write_text(claude_md)
    env = clean_env(arm, str(home), str(cc_home))
    s = Session(arm, str(cwd), env, model, budget)
    t0 = time.time()
    fi = 0

    def fill(n):
        nonlocal fi
        for _ in range(n):
            s.send(FILLER[fi % len(FILLER)] + suffix)
            fi += 1

    for p in script:
        if p == "~":
            fill(plant_filler)
        else:
            s.send(p + " Just acknowledge briefly.")
    if scenario == "cross":
        s.sid = None  # brand-new session in the same project: nothing carried over by Claude Code
    else:
        for c in range(compactions):
            fill(filler)
            s.send("/compact")
    results = {}
    for name, prompt, check in probes:
        ans = s.send(prompt)
        results[name] = {"pass": bool(check(ans)), "answer": ans[:400]}
    metrics = []
    mf = cc_home / "metrics.jsonl"
    if mf.exists():
        metrics = [json.loads(l) for l in mf.read_text().splitlines() if l.strip()]
    ups = [m["ms"] for m in metrics if m["event"] == "UserPromptSubmit"]
    rec = {
        "scenario": scenario, "arm": arm, "compactions": compactions, "filler": filler, "rep": rep, "model": model,
        "probes": results, "cost_usd": round(s.cost, 4), "turns": s.turns,
        "seconds": round(time.time() - t0, 1),
        "hook_ms": sorted(ups),
        "injected_instructions": sum(m.get("instructions", 0) for m in metrics if m["event"] == "UserPromptSubmit"),
        "injected_recalls": sum(m.get("recalled", 0) for m in metrics if m["event"] == "UserPromptSubmit"),
        "injected_chars": sum(m.get("chars", 0) for m in metrics),
        "errors": (cc_home / "errors.log").read_text() if (cc_home / "errors.log").exists() else "",
        "ts": time.time(),
    }
    shutil.rmtree(tmp, ignore_errors=True)
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", default="off,claude_md,pin_only,retrieval,full")
    ap.add_argument("--compactions", default="1,2")
    ap.add_argument("--filler", type=int, default=10)
    ap.add_argument("--reps", type=int, default=1)
    ap.add_argument("--model", default="haiku")
    ap.add_argument("--budget", type=float, default=1.0, help="max USD per claude call")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--scenario", default="easy", choices=["easy", "hard", "cross"])
    ap.add_argument("--tag", default="", help="suffix for the results file")
    args = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    jobs = [(a, int(c), r) for r in range(args.reps)
            for c in args.compactions.split(",") for a in args.arms.split(",")]
    from concurrent.futures import ThreadPoolExecutor, as_completed
    out = RESULTS / (f"{args.scenario}-{args.tag}.jsonl" if args.tag else f"{args.scenario}.jsonl")
    with ThreadPoolExecutor(args.parallel) as ex:
        futs = {ex.submit(run_one, a, c, args.filler, args.model, args.budget, r, args.scenario): (a, c, r)
                for a, c, r in jobs}
        for f in as_completed(futs):
            a, c, r = futs[f]
            try:
                rec = f.result()
            except Exception as e:
                print(f"[{a} c={c} r={r}] FAILED: {e}", flush=True)
                continue
            with open(out, "a") as fh:
                fh.write(json.dumps(rec) + "\n")
            passed = sum(p["pass"] for p in rec["probes"].values())
            print(f"[{a} c={c} r={r}] {passed}/{len(rec['probes'])} "
                  f"${rec['cost_usd']} {rec['seconds']}s "
                  + " ".join(f"{k}={'Y' if v['pass'] else 'n'}" for k, v in rec["probes"].items()),
                  flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
