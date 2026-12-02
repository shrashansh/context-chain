"""Tiny vector helpers. Uses numpy when it is installed, plain Python otherwise."""
from __future__ import annotations

import math
import struct

try:  # optional
    import numpy as np
except Exception:  # pragma: no cover
    np = None


def pack(v) -> bytes:
    v = list(map(float, v))
    return struct.pack(f"{len(v)}f", *v)


def unpack(b: bytes) -> list[float]:
    return list(struct.unpack(f"{len(b) // 4}f", b))


def cosine(a, b) -> float:
    if np is not None:
        a, b = np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)
        na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
        return float(a @ b) / (na * nb) if na and nb else 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return dot / (na * nb) if na and nb else 0.0


def cosine_many(q, blobs: list[bytes]) -> list[float]:
    """Cosine of one query against many packed vectors (brute force, which
    is a few milliseconds even at 10k vectors)."""
    if not blobs:
        return []
    if np is not None:
        m = np.frombuffer(b"".join(blobs), dtype=np.float32).reshape(len(blobs), -1)
        qv = np.asarray(q, dtype=np.float32)
        norms = np.linalg.norm(m, axis=1) * (np.linalg.norm(qv) or 1.0)
        norms[norms == 0] = 1.0
        return list((m @ qv) / norms)
    return [cosine(q, unpack(b)) for b in blobs]


def running_mean(mean, v, n: int):
    if mean is None or n <= 0:
        return list(v)
    return [(m * n + x) / (n + 1) for m, x in zip(mean, v)]
