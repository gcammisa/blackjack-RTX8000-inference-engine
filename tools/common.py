"""What the engine tools share: where things are, how to start the engine, the token protocol."""

import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "service"))
import site_config  # noqa: E402

FIXTURES = ROOT / "tools/fixtures"


def packs():
    """Matrix pack, expert pack and index of this installation, as absolute paths."""
    return site_config.pack_paths()


def engine_env(**settings):
    """The environment of an engine process: the caller's, without engine settings of its own, plus `settings`."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("BJN_")}
    env.update(BJN_SM75_DRAFT_VOCAB=str(site_config.path("draft_vocab")))
    env.update({k: str(v) for k, v in settings.items()})
    return env


def die_with_parent():
    """preexec_fn for the engine: a tool killed while it holds the GPU must not leave an engine behind."""
    import ctypes
    import signal

    ctypes.CDLL(None).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG


def command(binary, context, pack_set=None):
    return [str(binary), *(pack_set or packs()), str(context)]


def start(binary, context, env, stderr=subprocess.DEVNULL, pack_set=None):
    """Start the engine and wait until it is ready."""
    child = subprocess.Popen(
        command(binary, context, pack_set),
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=stderr,
        text=True,
        env=env,
        preexec_fn=die_with_parent,
    )
    if child.stdout.readline().strip() != f"READY bjn-sm75 context={context}":
        child.kill()
        raise RuntimeError("engine did not become ready")
    return child


def prompt(filename, label):
    """Token IDs of a canonical prompt."""
    data = json.loads((FIXTURES / filename).read_text())
    return next(case["ids"] for case in data["cases"] if case["label"] == label)


def history():
    """Token IDs of the recorded agentic session (private, optional: site_config key `history`)."""
    import numpy as np

    return np.fromfile(site_config.path("history"), dtype=np.int32)
