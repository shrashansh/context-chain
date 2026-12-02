"""Topic threads: groups of related turns, assigned at index time without an LLM.

Each thread keeps a keyword profile (and, when embeddings are on, a vector
centroid). A new turn joins the most similar recent thread in its session,
or opens a new one when nothing is close enough. Short follow-ups ("yes",
"do that") with no content terms stay in the previous turn's thread.
"""
from __future__ import annotations

import json
import math
from collections import Counter

from .store import Store
from .text import terms
from . import vec as V

KEYWORD_JOIN = 0.12     # cosine between term profiles
VECTOR_JOIN = 0.55      # cosine between embedding and thread centroid
PROFILE_SIZE = 60
LOOKBACK = 8            # only consider threads active in the last N threads


def _cos(a: dict, b: dict) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b.get(k, 0.0) for k, v in a.items())
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def label_of(profile: dict) -> str:
    top = sorted(profile.items(), key=lambda kv: -kv[1])[:3]
    return " ".join(k for k, _ in top) or "general"


def assign(store: Store, turn_id: int, vector: list[float] | None = None) -> int:
    t = store.turn(turn_id)
    counts = Counter(terms(t["text"]))
    recent = store.db.execute(
        "SELECT * FROM threads WHERE session_id=? ORDER BY last_turn DESC LIMIT ?",
        (t["session_id"], LOOKBACK),
    ).fetchall()

    best, best_score = None, 0.0
    if counts or vector is not None:
        for th in recent:
            prof = json.loads(th["terms"])
            score = _cos(counts, prof) / KEYWORD_JOIN
            if vector is not None and th["centroid"] is not None:
                score = max(score, V.cosine(vector, V.unpack(th["centroid"])) / VECTOR_JOIN)
            if score > best_score:
                best, best_score = th, score
    elif t["prev_id"]:
        # contentless follow-up: inherit the previous turn's thread
        prev = store.turn(t["prev_id"])
        if prev is not None and prev["thread_id"]:
            best = store.db.execute(
                "SELECT * FROM threads WHERE id=?", (prev["thread_id"],)
            ).fetchone()
            best_score = 1.0

    if best is not None and best_score >= 1.0:
        prof = Counter(json.loads(best["terms"]))
        prof.update(counts)
        prof = dict(prof.most_common(PROFILE_SIZE))
        centroid = best["centroid"]
        if vector is not None:
            centroid = V.pack(
                V.running_mean(V.unpack(centroid) if centroid else None, vector, best["n"])
            )
        store.db.execute(
            "UPDATE threads SET terms=?, label=?, centroid=?, n=n+1, last_turn=? WHERE id=?",
            (json.dumps(prof), label_of(prof), centroid, t["turn_no"], best["id"]),
        )
        tid = best["id"]
    else:
        prof = dict(counts.most_common(PROFILE_SIZE))
        cur = store.db.execute(
            "INSERT INTO threads(session_id, label, terms, centroid, n, root_turn, last_turn) "
            "VALUES (?,?,?,?,1,?,?)",
            (
                t["session_id"],
                label_of(prof),
                json.dumps(prof),
                V.pack(vector) if vector is not None else None,
                turn_id,
                t["turn_no"],
            ),
        )
        tid = cur.lastrowid
    store.db.execute("UPDATE turns SET thread_id=? WHERE id=?", (tid, turn_id))
    return tid


def label(store: Store, thread_id: int | None) -> str:
    if not thread_id:
        return ""
    row = store.db.execute("SELECT label FROM threads WHERE id=?", (thread_id,)).fetchone()
    return row["label"] if row else ""


def root(store: Store, thread_id: int | None) -> int | None:
    if not thread_id:
        return None
    row = store.db.execute("SELECT root_turn FROM threads WHERE id=?", (thread_id,)).fetchone()
    return row["root_turn"] if row else None
