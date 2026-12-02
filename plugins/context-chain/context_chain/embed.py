"""Optional local embeddings, served by a small warm daemon.

Loading an embedding model takes hundreds of milliseconds to seconds, which
is too slow to pay on every prompt. So the model lives in a background
process listening on a Unix socket, and hooks talk to it with a short
deadline. If the daemon is not running yet, the hook starts it in the
background and falls back to keyword search for that one prompt.

Settings (environment variables):
  CONTEXT_CHAIN_EMBED        auto (default) | off
  CONTEXT_CHAIN_EMBED_MODEL  BAAI/bge-small-en-v1.5 (default), any fastembed
                             model name, or "hash" (a dependency-free
                             hashing embedder used by the tests)
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

from .store import home
from .text import terms

DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"
CLIENT_DEADLINE = float(os.environ.get("CONTEXT_CHAIN_EMBED_DEADLINE", "0.4"))
IDLE_EXIT = 30 * 60


def mode() -> str:
    return os.environ.get("CONTEXT_CHAIN_EMBED", "auto").lower()


def model_name() -> str:
    return os.environ.get("CONTEXT_CHAIN_EMBED_MODEL", DEFAULT_MODEL)


def sock_path() -> Path:
    tag = hashlib.sha1(model_name().encode()).hexdigest()[:8]
    return home() / f"embed-{tag}.sock"


# ---- embedders ------------------------------------------------------------

class HashEmbedder:
    """Deterministic bag-of-terms hashing embedder. No downloads, no deps.
    Weaker than a real model but useful for tests and as a last resort."""

    dim = 256

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for t in texts:
            v = [0.0] * self.dim
            for w in terms(t):
                h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                v[h % self.dim] += 1.0 if (h >> 8) & 1 else -1.0
            n = math.sqrt(sum(x * x for x in v)) or 1.0
            out.append([x / n for x in v])
        return out


class FastEmbedder:
    def __init__(self, name: str):
        from fastembed import TextEmbedding  # imported lazily: heavy

        self.model = TextEmbedding(name, cache_dir=str(home() / "models"))

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [list(map(float, v)) for v in self.model.embed(texts)]


def load_embedder(name: str):
    if name == "hash":
        return HashEmbedder()
    return FastEmbedder(name)


def available() -> bool:
    if mode() == "off":
        return False
    if model_name() == "hash":
        return True
    try:
        import importlib.util

        return importlib.util.find_spec("fastembed") is not None
    except Exception:
        return False


# ---- daemon ---------------------------------------------------------------

def serve() -> None:
    """Run the embedding daemon in the foreground."""
    path = sock_path()
    emb = load_embedder(model_name())
    if path.exists():
        path.unlink()
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(str(path))
    srv.listen(16)
    srv.settimeout(60)
    last = time.time()
    try:
        while time.time() - last < IDLE_EXIT:
            try:
                conn, _ = srv.accept()
            except socket.timeout:
                continue
            last = time.time()
            with conn:
                conn.settimeout(10)
                buf = b""
                while not buf.endswith(b"\n"):
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    buf += chunk
                try:
                    req = json.loads(buf or b"{}")
                    if req.get("op") == "ping":
                        resp = {"ok": True, "model": model_name()}
                    else:
                        resp = {"vectors": emb.embed(req.get("texts", []))}
                except Exception as e:  # keep serving
                    resp = {"error": str(e)}
                conn.sendall(json.dumps(resp).encode() + b"\n")
    finally:
        srv.close()
        if path.exists():
            path.unlink()


def _spawn() -> None:
    lock = home() / "embed.spawn"
    try:
        if lock.exists() and time.time() - lock.stat().st_mtime < 120:
            return  # a spawn is already in progress (model may be downloading)
        lock.touch()
    except OSError:
        return
    script = Path(__file__).resolve().parent.parent / "scripts" / "cc.py"
    log = open(home() / "embed.log", "ab")
    subprocess.Popen(
        [sys.executable, str(script), "daemon"],
        stdin=subprocess.DEVNULL,
        stdout=log,
        stderr=log,
        start_new_session=True,
        env=os.environ.copy(),
    )


def embed(texts: list[str], deadline: float | None = None, spawn: bool = True):
    """Embed through the daemon. Returns None when embeddings are off or the
    daemon is not ready in time; callers then fall back to keyword search."""
    if not texts or not available():
        return None
    path = sock_path()
    deadline = CLIENT_DEADLINE if deadline is None else deadline
    try:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(deadline)
        s.connect(str(path))
        s.sendall(json.dumps({"texts": texts}).encode() + b"\n")
        buf = b""
        while not buf.endswith(b"\n"):
            chunk = s.recv(1 << 20)
            if not chunk:
                break
            buf += chunk
        s.close()
        resp = json.loads(buf)
        try:
            (home() / "embed.spawn").unlink()
        except OSError:
            pass
        return resp.get("vectors")
    except (OSError, ValueError):
        if spawn:
            _spawn()
        return None
