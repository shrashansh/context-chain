"""Retrieval over the turn chain.

Pipeline: keyword (FTS5/BM25) and, when available, dense candidates ->
reciprocal rank fusion -> relevance gate -> chain expansion (previous/next
turn and thread root) -> recency prior -> MMR for diversity.

Only turns that have left Claude's context window are eligible: turns from
this session at or before the last compaction, and turns from earlier
sessions in the same project. Turns still verbatim in context are never
re-injected.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .store import Store
from .text import jaccard, terms
from . import threads, vec as V

RRF_K = 60
CANDIDATES = 30
SEEDS = 8
NEIGHBOUR_WEIGHT = 0.5
ROOT_WEIGHT = 0.35
RECENCY_TURNS = 200.0
OTHER_SESSION_FACTOR = 0.8
MMR_LAMBDA = 0.7
DENSE_GATE = 0.45
MIN_EVIDENCE = 3.0      # summed IDF of matched terms needed to count as a match


@dataclass
class Hit:
    turn_id: int
    score: float
    why: set = field(default_factory=set)


def _fts_query(qterms: list[str]) -> str:
    uniq = list(dict.fromkeys(qterms))[:24]
    return " OR ".join('"' + t.replace('"', "") + '"' for t in uniq)


def _eligible_clause(store: Store, session_id: str) -> tuple[str, list]:
    s = store.session(session_id)
    return (
        "((t.session_id=? AND t.turn_no<=?) OR t.session_id<>?) AND t.role<>'summary'",
        [session_id, s["compact_boundary"], session_id],
    )


def _distinctive(term: str) -> bool:
    """Identifier-like terms (paths, flags, numbers, snake_case) are strong
    evidence on their own; ordinary words are not."""
    return any(c in term for c in "._/-") or any(c.isdigit() for c in term) or len(term) >= 9


_df_cache: dict = {}


def _min_evidence(store: Store) -> float:
    """IDF needed to count as a match. Lower on tiny stores, where even rare
    terms can't reach a high IDF."""
    n = store.db.execute("SELECT COUNT(*) FROM turns").fetchone()[0] or 1
    return min(MIN_EVIDENCE, 1.5 * math.log(n + 1))


def _evidence(store: Store, matched: set[str]) -> float:
    """Relevance gate: summed inverse document frequency of the query terms a
    turn shares with the prompt. Words that appear in most turns ("code",
    "example") add almost nothing; rare identifiers add a lot."""
    n = store.db.execute("SELECT COUNT(*) FROM turns").fetchone()[0] or 1
    total = 0.0
    for t in matched:
        key = (store.path, t, n)
        if key not in _df_cache:
            _df_cache[key] = store.db.execute(
                "SELECT COUNT(*) FROM turns_fts WHERE turns_fts MATCH ?", ('"' + t.replace('"', "") + '"',)
            ).fetchone()[0]
        df = max(_df_cache[key], 1)
        idf = math.log((n + 1) / df)
        total += idf * (1.5 if _distinctive(t) else 1.0)
    return total


def retrieve(
    store: Store,
    session_id: str,
    query: str,
    k: int = 5,
    query_vec: list[float] | None = None,
    exclude: set[int] | None = None,
) -> list[Hit]:
    exclude = exclude or set()
    qterms = terms(query)
    qset = set(qterms)
    where, args = _eligible_clause(store, session_id)
    ranked: dict[int, Hit] = {}

    # keyword candidates
    if qterms:
        rows = store.db.execute(
            f"SELECT t.id, t.text FROM turns_fts f JOIN turns t ON t.id=f.rowid "
            f"WHERE turns_fts MATCH ? AND {where} ORDER BY bm25(turns_fts) LIMIT ?",
            [_fts_query(qterms), *args, CANDIDATES],
        ).fetchall()
        for rank, r in enumerate(rows):
            matched = qset & set(terms(r["text"]))
            if _evidence(store, matched) < _min_evidence(store):
                continue  # relevance gate: one common word is not a match
            h = ranked.setdefault(r["id"], Hit(r["id"], 0.0))
            h.score += 1.0 / (RRF_K + rank + 1)
            h.why.add("keyword")

    # dense candidates
    if query_vec is not None:
        rows = store.db.execute(
            f"SELECT e.turn_id, e.vec FROM embeddings e JOIN turns t ON t.id=e.turn_id WHERE {where}",
            args,
        ).fetchall()
        if rows:
            sims = V.cosine_many(query_vec, [r["vec"] for r in rows])
            order = sorted(range(len(rows)), key=lambda i: -sims[i])[:CANDIDATES]
            for rank, i in enumerate(order):
                if sims[i] < DENSE_GATE:
                    break
                h = ranked.setdefault(rows[i]["turn_id"], Hit(rows[i]["turn_id"], 0.0))
                h.score += 1.0 / (RRF_K + rank + 1)
                h.why.add("semantic")

    seeds = sorted(ranked.values(), key=lambda h: -h.score)[:SEEDS]
    if not seeds:
        return []

    # chain expansion: pull in the turn before/after and the thread's root,
    # so an answer arrives with the question it answered (and vice versa)
    pool: dict[int, Hit] = {h.turn_id: h for h in seeds}
    for h in seeds:
        t = store.turn(h.turn_id)
        for n in store.neighbours(h.turn_id):
            _bump(pool, n["id"], h.score * NEIGHBOUR_WEIGHT, "chain", store, session_id)
        r = threads.root(store, t["thread_id"])
        if r and r != h.turn_id:
            _bump(pool, r, h.score * ROOT_WEIGHT, "thread", store, session_id)

    # recency prior and exclusions
    s = store.session(session_id)
    for h in list(pool.values()):
        if h.turn_id in exclude:
            pool.pop(h.turn_id)
            continue
        t = store.turn(h.turn_id)
        if t["session_id"] == session_id:
            h.score *= math.exp(-(s["turn_count"] - t["turn_no"]) / RECENCY_TURNS)
        else:
            h.score *= OTHER_SESSION_FACTOR

    return _mmr(store, list(pool.values()), k)


def _bump(pool, tid, score, why, store, session_id):
    t = store.turn(tid)
    if t is None or t["role"] == "summary":
        return
    s = store.session(session_id)
    if t["session_id"] == session_id and t["turn_no"] > s["compact_boundary"]:
        return  # still verbatim in context
    h = pool.get(tid)
    if h is None:
        pool[tid] = Hit(tid, score, {why})
    else:
        h.score = max(h.score, score)
        h.why.add(why)


def _mmr(store: Store, hits: list[Hit], k: int) -> list[Hit]:
    if not hits:
        return []
    top = max(h.score for h in hits) or 1.0
    tsets = {h.turn_id: set(terms(store.turn(h.turn_id)["text"])) for h in hits}
    chosen: list[Hit] = []
    rest = sorted(hits, key=lambda h: -h.score)
    while rest and len(chosen) < k:
        def mmr(h):
            red = max((jaccard(tsets[h.turn_id], tsets[c.turn_id]) for c in chosen), default=0.0)
            return MMR_LAMBDA * (h.score / top) - (1 - MMR_LAMBDA) * red

        best = max(rest, key=mmr)
        chosen.append(best)
        rest.remove(best)
    return chosen
