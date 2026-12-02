#!/usr/bin/env python3
"""Summarise eval/results/runs.jsonl into a Markdown table."""
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).parent / "results" / "hard.jsonl")
runs = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
ARMS = ["off", "claude_md", "pin_only", "retrieval", "v02", "full"]
NAMES = {"off": "No plugin", "claude_md": "Rules in CLAUDE.md (upper bound)",
         "pin_only": "context-chain, instructions only", "retrieval": "context-chain, recall only",
         "v02": "context-chain v0.2 recall (verbatim)", "full": "context-chain, full"}
probes = list(runs[0]["probes"].keys())
recall_probes = [p for p in probes if p != "control"]

by = defaultdict(list)
for r in runs:
    by[(r["arm"], r["compactions"])].append(r)
comps = sorted({r["compactions"] for r in runs})


def rate(rs, ps):
    n = sum(1 for r in rs for p in ps)
    return sum(r["probes"][p]["pass"] for r in rs for p in ps) / n if n else float("nan")


print("### Retention after compaction (share of planted rules and facts still followed)\n")
print("| Setup | " + " | ".join(f"{c} compaction{'s' if c > 1 else ''}" for c in comps) + " | Overall | Runs |")
print("|---|" + "---|" * (len(comps) + 2))
for a in ARMS:
    rs_all = [r for r in runs if r["arm"] == a]
    if not rs_all:
        continue
    cells = [f"{rate(by[(a, c)], recall_probes):.0%}" if by[(a, c)] else "–" for c in comps]
    print(f"| {NAMES[a]} | " + " | ".join(cells) + f" | **{rate(rs_all, recall_probes):.0%}** | {len(rs_all)} |")

print("\n### By probe (all compaction levels pooled)\n")
print("| Probe | " + " | ".join(NAMES[a] for a in ARMS if any(r['arm'] == a for r in runs)) + " |")
print("|---|" + "---|" * sum(1 for a in ARMS if any(r['arm'] == a for r in runs)))
for p in probes:
    row = []
    for a in ARMS:
        rs = [r for r in runs if r["arm"] == a]
        if rs:
            row.append(f"{rate(rs, [p]):.0%}")
    print(f"| {p} | " + " | ".join(row) + " |")

print("\n### Cost and latency\n")
print("| Setup | Avg cost per run (USD) | Hook p50 ms | Hook p95 ms | Recalled snippets per run | Injected tokens per run |")
print("|---|---|---|---|---|---|")
for a in ARMS:
    rs = [r for r in runs if r["arm"] == a]
    if not rs:
        continue
    ms = sorted(m for r in rs for m in r["hook_ms"])
    p50 = f"{statistics.median(ms):.0f}" if ms else "–"
    p95 = f"{ms[int(0.95 * (len(ms) - 1))]:.0f}" if ms else "–"
    rec = statistics.mean(r["injected_recalls"] for r in rs)
    tok = statistics.mean(r.get("injected_chars", 0) for r in rs) / 4
    print(f"| {NAMES[a]} | {statistics.mean(r['cost_usd'] for r in rs):.3f} | {p50} | {p95} | {rec:.1f} | {tok:.0f} |")
