# context-chain

**Local, LLM-free memory for Claude Code.** The rules you type in chat, the decisions you make and the things that already failed carry over to new sessions and survive compaction. No server, no API calls, no background model. You can see exactly what was injected and what it cost.

```
/plugin marketplace add shrashansh/context-chain
/plugin install context-chain@context-chain
```

That's all. You need Python 3.9+ on your PATH, and nothing else. It works with keyword search out of the box.

**Optional semantic search.** Run `/context-chain:setup` once. It creates a private virtualenv in `~/.context-chain/venv`, installs `fastembed`, downloads a small local embedding model (about 30 MB; about 200 MB on disk in total) and switches semantic search on. Since v0.3 this only happens when you ask, so nothing gets installed behind your back. If you prefer it automatic, set `CONTEXT_CHAIN_AUTO_SETUP=on`.

## What it does

| In your session | What context-chain keeps |
|---|---|
| "Never use semicolons in JavaScript in this project." | A **rule**. It's injected at the start of every later session in this project and after each compaction. |
| "Actually, use 4 spaces instead of 2." | The newer rule **replaces** the older one, so the outdated rule never comes back. |
| "FYI: staging Postgres runs on port 5433." | A **decision**: a short project fact, shown at session start and whenever a prompt touches it. |
| Claude runs `make deploy` and it fails | A **failed attempt**: "Tried `make deploy`: permission denied". It comes back when you're about to try it again. |
| Claude edits `src/auth.py` | A **record** of the file changed. Before compaction, the files changed, recent failures, rules and decisions are handed to the summary to keep word for word, and they're re-injected afterwards. |
| A memory names a file that's since been deleted | Flagged as **"may be stale"** when injected. |

Everything is detected with plain rules. Nothing is sent to an LLM, and nothing runs in the background. Anything still in Claude's context is never re-injected, and a prompt with nothing relevant gets nothing added. API keys, tokens and passwords are **redacted before anything is written to disk**.

## How it works

```
 UserPromptSubmit ──┐                           ┌─> rules · decisions · failed attempts
 Stop ──────────────┤   SQLite (one per project) │     (out-of-context only, relevance-gated,
 PostToolUse(Failure)┼─> turn chain + threads    ┤      stale-path check, age shown)
 PreCompact ────────┤   memories (3 kinds)       ├─> one distilled sentence per recalled turn
 PostCompact ───────┤   tool actions             │     (keyword + optional semantic, IDF gate,
 SessionStart ──────┘   injection log            └─>    chain expansion, MMR, ≤ 3 lines)
```

- **Turn chain.** Every user and assistant message is stored verbatim and linked to the turn before it. Turns are grouped into topic **threads** by keyword profile (or embedding centroid). No LLM is involved.
- **Memories.** Rule-based detection finds rules ("always / never / from now on / use X instead") and decisions ("we decided…", "…runs on port…", "…is stored in…"). Failed tool calls become failed-attempt memories. Each memory gets a subject key, and a newer memory of the same kind on the same subject retires the older one. Memories cite the project files they mention, which is what makes the staleness check possible.
- **Recall.** SQLite FTS5 (BM25) and, if enabled, local embeddings are fused with reciprocal rank fusion. A summed-IDF gate drops weak matches, and each hit pulls in its neighbouring turns and its thread root. Since v0.3, only the single most relevant sentence of each recalled turn is injected, not the whole message. Coding-memory benchmarks found that raw transcript injection does more harm than good.
- **Transparency.** Every injection is logged with its items, the reason for each, and its size. `/context-chain:why` shows that log.
- **Compaction-aware.** Only turns from before the last compaction, or from earlier sessions, can be recalled.
- **Fast.** The hook p50 is about 10 ms and p95 about 35 ms in real sessions (keyword mode). Embeddings run in a warm background daemon on a Unix socket. If it isn't ready, the hook falls back to keyword search rather than waiting.

Data lives in `~/.context-chain/` (one SQLite file per project plus `global.db`). It's kept outside the plugin folder so uninstalling never deletes your memory.

## Commands

| Command | |
|---|---|
| `/context-chain:chain` | Show rules, decisions and failed attempts, with age, source turn, what each replaced, staleness, and total tokens injected |
| `/context-chain:why [n]` | Show the last *n* injections: what went in, why, and the token cost |
| `/context-chain:remember <text>` | Store a rule or decision yourself (the kind is detected) |
| `/context-chain:pin [--global] <rule>` | Pin a rule for this project, or for every project with `--global` |
| `/context-chain:edit <#id> <text>` | Reword a memory |
| `/context-chain:forget <#id or text>` | Retire a memory |
| `/context-chain:promote <#id>` | Move a rule into `./CLAUDE.md` |
| `/context-chain:recall <query>` | Search everything stored for this project |
| `/context-chain:setup` | One-time, opt-in install of local semantic search |

Settings (environment variables): `CONTEXT_CHAIN=off`, `CONTEXT_CHAIN_RECALL=distilled|verbatim|off`, `CONTEXT_CHAIN_AUTO_SETUP=on`, `CONTEXT_CHAIN_EMBED=off|auto`, `CONTEXT_CHAIN_EMBED_MODEL` (default `BAAI/bge-small-en-v1.5`), `CONTEXT_CHAIN_K` (default 3), `CONTEXT_CHAIN_BUDGET` (characters, default 4000), `CONTEXT_CHAIN_HOME`.

## What runs on your machine

- Seven hook events (`hooks/hooks.json`), each a short Python script (`scripts/cc.py`) using only the standard library. They read the hook's JSON input, read and write SQLite files in `~/.context-chain/`, and print text for Claude. Typical run time is 5 to 15 ms.
- No network access and no LLM calls. The only exception is `/context-chain:setup`, which you run yourself. It downloads `fastembed` from PyPI and the embedding model from Hugging Face.
- Credentials are redacted before storage. Delete `~/.context-chain/` to erase everything.

## Results

Every number below comes from real headless Claude Code sessions (`claude -p --resume`, isolated `HOME`), scored with deterministic checks. The harness is in [`eval/`](eval/) and reproduces with one command.

### New session, same project

In session 1, the user states 8 rules (plus one that a later message replaces) and 4 project facts over 28 turns. Session 2 then starts fresh and gets 10 tasks that quietly depend on them.

| Setup | Haiku | Sonnet |
|---|---|---|
| No plugin | **10%** (3 runs) | **10%** (2 runs) |
| Same rules written into CLAUDE.md by hand | 95% (2 runs, v0.1) | – |
| context-chain v0.2 (verbatim recall) | 100% | 95% |
| **context-chain v0.3** | **100%** | **100%** |

### Same session, after compaction

| Setup | Standard test, 1 / 2 / 3 compactions (Haiku, 9 runs each, v0.1) | Harder test: 12 rules and facts, 2 compactions (Haiku, 3 runs) |
|---|---|---|
| No plugin | 100% / 80% / 80% | 87% |
| context-chain v0.2 | – | 97% |
| **context-chain v0.3** | 100% / 100% / 100% (v0.1) | **97%** |

### Tokens injected

v0.3 keeps the same accuracy as v0.2 while injecting **37–42% fewer tokens**. That's about 4,300 instead of 6,900 tokens over a 39-prompt cross-session run, and 8,200 instead of 14,100 over the harder single-session run. That works out to roughly 110 to 210 tokens per prompt on average, and zero on prompts with nothing relevant. The hooks add about 10 ms per prompt (p95 under 40 ms).

The honest takeaways:
- The big win is **across sessions**. Without the plugin, nothing you said in an earlier chat carries over.
- Within one session, Claude Code's own compaction already keeps most explicit rules. The plugin closes the remaining gap; JS style and British spelling were the rules most often dropped.
- These runs are small (2 to 9 per setup) and cover two models. Read them as directional. Claude Code's built-in auto memory wrote nothing in these isolated test homes, so it isn't a factor in the numbers above, but it isn't measured against either.

## Limits

- Detection is rule-based. It misses rules and decisions phrased unusually; `/context-chain:remember` covers the gaps. A command that fails on purpose is still recorded as a failed attempt.
- Recall can't make Claude follow a rule that is already in context and being ignored.
- The benchmark above ran in keyword mode. Auto-setup was tested end to end (venv, fastembed install, daemon running from the venv, semantic recall across sessions) with a built-in test embedder. The real model download couldn't be exercised in the test sandbox because it blocks huggingface.co. In that case setup failed cleanly and stayed in keyword mode, which is what it's designed to do.

## Development

```
python3 -m unittest discover tests
python3 eval/run_eval.py --scenario cross --arms off,v02,full --compactions 0 --reps 3 --tag mine
python3 eval/summarise.py eval/results/cross-mine.jsonl
```

MIT licensed.
