"""Self-setup: give context-chain semantic search with no manual steps.

Installing a Claude Code plugin only copies files, so on the first session
the SessionStart hook starts this in the background:

  1. create a private virtualenv in ~/.context-chain/venv
     (or, if venv is unavailable, a private --target folder)
  2. pip install fastembed (+ numpy) into it
  3. download the embedding model once and run a test embedding
  4. record the result in ~/.context-chain/setup.json

Nothing here ever blocks a prompt. Until setup reports "ready", and forever
if it fails, the plugin keeps working in keyword mode. A failed setup is
retried with backoff (1h, 6h, 24h), then left alone; `cc.py setup` retries
on demand.

Since v0.3 this runs only when the user asks (/context-chain:setup), or in
the background if CONTEXT_CHAIN_AUTO_SETUP=on.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

from .store import home

PACKAGES = ["fastembed>=0.3", "numpy"]
BACKOFF = [3600, 6 * 3600, 24 * 3600]
LOCK_STALE = 30 * 60


def state_path() -> Path:
    return home() / "setup.json"


def read_state() -> dict:
    try:
        return json.loads(state_path().read_text())
    except (OSError, ValueError):
        return {}


def _write_state(**kw) -> dict:
    st = read_state()
    st.update(kw, updated_at=time.time())
    tmp = state_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=2))
    tmp.replace(state_path())
    return st


def env_python() -> tuple[str, dict] | None:
    """(python executable, extra env) for running the embedding daemon, or
    None if no environment with fastembed is ready."""
    st = read_state()
    if st.get("status") == "ready" and st.get("python") and os.path.exists(st["python"]):
        extra = {"PYTHONPATH": st["pythonpath"]} if st.get("pythonpath") else {}
        return st["python"], extra
    return None


def auto_enabled() -> bool:
    # Off by default: installing packages from a hook is something the user
    # should choose (and plugin directories review it). /context-chain:setup
    # does it on demand; CONTEXT_CHAIN_AUTO_SETUP=on restores background setup.
    return (os.environ.get("CONTEXT_CHAIN_AUTO_SETUP", "off").lower() == "on"
            and os.environ.get("CONTEXT_CHAIN_EMBED", "auto").lower() != "off")


def should_start() -> bool:
    """Whether a SessionStart hook should kick off setup in the background."""
    if not auto_enabled():
        return False
    st = read_state()
    status = st.get("status")
    if status == "ready":
        return False
    if status == "running":
        return time.time() - st.get("updated_at", 0) > LOCK_STALE
    if status == "failed":
        n = st.get("failures", 1)
        if n > len(BACKOFF):
            return False
        return time.time() - st.get("updated_at", 0) > BACKOFF[n - 1]
    return True  # never attempted


def start_background() -> bool:
    """Launch `cc.py setup` detached. Returns True if launched."""
    if not should_start():
        return False
    _write_state(status="running", step="starting", pid=None)
    script = Path(__file__).resolve().parent.parent / "scripts" / "cc.py"
    log = open(home() / "setup.log", "ab")
    p = subprocess.Popen([sys.executable, str(script), "setup"], stdin=subprocess.DEVNULL,
                         stdout=log, stderr=log, start_new_session=True, env=os.environ.copy())
    _write_state(pid=p.pid)
    return True


def _run(cmd: list[str], env: dict | None = None, timeout: int = 1800, what: str = "") -> None:
    print("$", " ".join(cmd)[:300], flush=True)
    r = subprocess.run(cmd, env=env, timeout=timeout, stdout=sys.stdout, stderr=sys.stderr)
    if r.returncode != 0:
        raise RuntimeError(f"{what or cmd[0]} failed (exit {r.returncode})")


def _make_env() -> tuple[str, str | None]:
    """Create the private environment. Returns (python, pythonpath)."""
    venv = home() / "venv"
    py = venv / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    try:
        if not py.exists():
            _run([sys.executable, "-m", "venv", str(venv)], timeout=300, what="creating the venv")
        _run([str(py), "-m", "pip", "install", "--quiet", "--upgrade", "pip"], timeout=600)
        _run([str(py), "-m", "pip", "install", "--quiet", *PACKAGES], what="installing fastembed")
        return str(py), None
    except Exception as e:  # e.g. Debian without python3-venv
        print(f"venv route failed ({e}); trying a private --target folder", flush=True)
        lib = home() / "pylib"
        _run([sys.executable, "-m", "pip", "install", "--quiet", "--target", str(lib), *PACKAGES],
             what="installing fastembed")
        return sys.executable, str(lib)


def run(model: str | None = None) -> dict:
    """Do the whole setup in the foreground. Safe to re-run."""
    from . import embed

    model = model or embed.model_name()
    t0 = time.time()
    try:
        _write_state(status="running", step="installing fastembed", model=model, pid=os.getpid())
        py, pythonpath = _make_env()
        _write_state(step="downloading model")
        env = os.environ.copy()
        if pythonpath:
            env["PYTHONPATH"] = pythonpath
        env["CONTEXT_CHAIN_HOME"] = str(home())
        check = (
            "import sys; sys.path.insert(0, %r)\n"
            "import fastembed\n"
            "from context_chain.embed import load_embedder\n"
            "v = load_embedder(%r).embed(['context-chain setup check'])[0]\n"
            "print('dim', len(v))\n"
        ) % (str(Path(__file__).resolve().parent.parent), model)
        _run([py, "-c", check], env=env, timeout=1800,
             what=f"downloading the model {model} (is huggingface.co reachable?)")
        st = _write_state(status="ready", step="done", python=py, pythonpath=pythonpath,
                          model=model, failures=0, error=None,
                          seconds=round(time.time() - t0, 1))
        for f in home().glob("embed-*.failed"):
            f.unlink(missing_ok=True)  # let the daemon start right away
        print("context-chain: semantic search is ready", flush=True)
        return st
    except Exception as e:
        failures = read_state().get("failures", 0) + 1
        st = _write_state(status="failed", error=str(e)[:500], failures=failures)
        print(f"context-chain: setup failed ({e}); staying in keyword mode", flush=True)
        return st


def describe() -> str:
    st = read_state()
    s = st.get("status")
    if os.environ.get("CONTEXT_CHAIN_EMBED", "auto").lower() == "off":
        return "off (keyword search only)"
    if s == "ready":
        return f"on ({st.get('model')})"
    if s == "running":
        return f"setting up in the background: {st.get('step', '')} (keyword search until then)"
    if s == "failed":
        return (f"setup failed: {st.get('error')}. Keyword search is in use. "
                "Run /context-chain:setup to retry; details in ~/.context-chain/setup.log")
    if auto_enabled():
        return "not set up yet (starts automatically at the next session start)"
    return ("off: keyword search in use. Run /context-chain:setup once to install it "
            "(private venv + fastembed + ~30 MB model, about 200 MB on disk)")
