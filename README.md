# context-chain

**Local, LLM-free memory for Claude Code.** Rules and decisions you type in chat carry over to new sessions and survive compaction. No server, no API calls, no extra tokens unless something relevant is found.

```
/plugin marketplace add shrashansh/context-chain
/plugin install context-chain@context-chain
```

That's all. You need Python 3.9+ on your PATH, and nothing else.

**It sets itself up.** On the first session after install, context-chain creates a private virtualenv in `~/.context-chain/venv`, installs `fastembed` into it, downloads a small local embedding model (about 30 MB), checks it works, and switches on semantic search. All of that happens in the background, usually in a minute or two, so your session never waits on it. Until it finishes, and permanently if anything fails (no network, no `venv` module, a blocked model host), the plugin keeps working with keyword search. Failed setups retry after 1 h, 6 h and 24 h, then stop. `/context-chain:setup` retries on demand, and `/context-chain:chain` shows the status. The venv takes about 200 MB on disk. Opt out with `CONTEXT_CHAIN_AUTO_SETUP=off`.

## What it does

| You say in chat | What happens |
|---|---|
| "Never use semicolons in JavaScript in this project." | Detected as a standing instruction and stored. In every later session in this project, it's injected at session start. |
| "Actually, use 4 spaces instead of 2." | The newer rule replaces the older one, so the outdated rule is never brought back. |
| "Staging Postgres runs on port 5433." | Stored as part of the turn chain. When a later prompt is about the staging database, after a compaction or in a new session, that turn is recalled next to the prompt. |
| A long session hits `/compact` | Before: active rules are handed to the compaction summary to keep word for word. After: they're re-injected, and older turns become searchable. |

Turns still in Claude's context are never re-injected, and prompts with no relevant memory get nothing added.

## How it works

```
 UserPromptSubmit ─┐                         ┌─> standing instructions (out of context only)
 Stop ─────────────┼─> SQLite chain of turns ┼─> recalled turns (keyword + optional semantic)
 PreCompact ───────┤   + threads              │      gated by IDF relevance, expanded along
 PostCompact ──────┤   + instruction store    │      the chain (prev/next turn, thread root),
 SessionStart ─────┘                          └─>    MMR de-duplicated, ≤ 6,000 chars
```

- **Turn chain.** Every user and assistant message is stored verbatim and linked to the turn before it. Turns are grouped into topic **threads** by keyword profile (or embedding centroid). No LLM is involved.
- **Instruction store.** Rule-based detection finds "always / never / from now on / use X instead" sentences. Each rule gets a subject key, and a newer rule on the same subject retires the older one.
- **Recall.** SQLite FTS5 (BM25) and, if enabled, local embeddings are fused with reciprocal rank fusion. A summed-IDF gate drops weak matches. Each hit pulls in its neighbouring turns and its thread root.
- **Compaction-aware.** Only turns from before the last compaction, or from earlier sessions, can be recalled.
- **Fast.** The hook p50 is about 10 ms and p95 about 35 ms in real sessions (keyword mode). Embeddings run in a warm background daemon on a Unix socket. If it isn't ready, the hook falls back to keyword search rather than waiting.

Data lives in `~/.context-chain/` (one SQLite file per project plus `global.db`). It's kept outside the plugin folder so uninstalling never deletes your memory.

## Commands

| Command | |
|---|---|
| `/context-chain:pin [--global] <rule>` | Pin a rule for this project, or for every project with `--global` |
| `/context-chain:forget <#id or text>` | Retire a rule |
| `/context-chain:promote <#id>` | Move a rule into `./CLAUDE.md` |
| `/context-chain:chain` | Show stored rules, threads and stats |
| `/context-chain:recall <query>` | Search everything stored for this project |
| `/context-chain:setup` | Install or repair semantic search now (normally automatic) |

Settings (environment variables): `CONTEXT_CHAIN=off`, `CONTEXT_CHAIN_AUTO_SETUP=off`, `CONTEXT_CHAIN_EMBED=off|auto`, `CONTEXT_CHAIN_EMBED_MODEL` (default `BAAI/bge-small-en-v1.5`), `CONTEXT_CHAIN_K` (default 5), `CONTEXT_CHAIN_BUDGET` (characters, default 6000), `CONTEXT_CHAIN_HOME`.

## Results

Every number below comes from real headless Claude Code sessions (`claude -p --resume`, Haiku, isolated `HOME`), scored with deterministic checks. The harness is in [`eval/`](eval/) and reproduces with one command.

### New session, same project

In session 1, the user states 8 rules (plus one that a later message replaces) and 4 project facts over 28 turns. Session 2 then starts fresh and gets 10 tasks that quietly depend on them.

| Setup | Rules and facts followed |
|---|---|
| No plugin | **10%** |
| Same rules written into CLAUDE.md by hand | 95% |
| context-chain | **100%** |

### Same session, after 1 to 3 compactions

| Setup | 1 | 2 | 3 compactions |
|---|---|---|---|
| No plugin | 100% | 80% | 80% |
| Rules in CLAUDE.md | 100% | 100% | 100% |
| context-chain | 100% | 100% | 100% |

The honest takeaway: **Claude Code's own compaction is already good at keeping explicit rules** in sessions of this size. Without the plugin, the only rule that kept getting lost was British spelling, which was dropped in every run with 2 or more compactions. A harder single-session test (12 rules and facts, wordier filler, 2 compactions, 1 run each) also scored 100% with and without the plugin. So the clear win is **across sessions**: without the plugin, nothing you said in chat carries over.

Cost overhead is negligible (±5% per run), since only relevant context is injected.

## Limits

- Instruction detection is rule-based. It catches "always / never / from now on / use X instead" phrasing and misses rules stated as plain facts. `/context-chain:pin` covers the gaps.
- Recall can't make Claude follow a rule that is already in context and being ignored.
- The benchmark above ran in keyword mode. Auto-setup was tested end to end (venv, fastembed install, daemon running from the venv, semantic recall across sessions) with a built-in test embedder. The real model download couldn't be exercised in the test sandbox because it blocks huggingface.co. In that case setup failed cleanly and stayed in keyword mode, which is what it's designed to do.
- The results are small (2 to 9 runs per cell, one model) and should be read as directional.

## Development

```
python3 -m unittest discover tests
python3 eval/run_eval.py --scenario cross --arms off,claude_md,full --compactions 0 --reps 2
python3 eval/summarise.py eval/results/cross.jsonl
```

MIT licensed.
