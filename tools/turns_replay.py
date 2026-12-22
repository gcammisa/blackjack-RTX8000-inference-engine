#!/usr/bin/env python3
"""Acceptance of the drafts over many turns of a real agentic conversation, greedy: the conversation is cut
where an assistant turn begins, the engine generates that turn, then the next cut is read (the prefix cache
resumes from the previous one). The emitted tokens do not depend on the drafter, so two engine settings can be
compared turn by turn. Needs a long real agentic session as token IDs (`history` in service/site_config.py; private, not part of the repository).
usage: turns_replay.py BINARY OUT LABEL FIRST_CUT TURNS LIMIT [ENV=VALUE ...]"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from common import ROOT, engine_env, history, packs


def main():
    binary, out, label = Path(sys.argv[1]).resolve(strict=True), ROOT / ".build" / sys.argv[2], sys.argv[3]
    first, turns, limit = int(sys.argv[4]), int(sys.argv[5]), int(sys.argv[6])
    out.mkdir(mode=0o700, exist_ok=True)
    full = history()
    cuts = [i + 1 for i in range(first, len(full)) if full[i] == 248068 and full[i - 2] == 74455][:turns]
    env = engine_env(BJN_SM75_LEDGER="1")
    env.update(dict(a.split("=", 1) for a in sys.argv[7:]))
    pool = int(env.pop("POOL", 131072))
    pack_set = packs()
    p = subprocess.Popen(
        [str(binary), *pack_set, str(pool)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=(out / f"{label}.log").open("w"),
        env=env,
        text=True,
    )
    assert p.stdout.readline().startswith("READY"), "handshake"
    emitted = []
    seconds = 0.0
    try:
        for cut in cuts:
            p.stdin.write(f"S replay SPEC {limit} " + " ".join(map(str, full[:cut].tolist())) + "\n")
            p.stdin.flush()
            got = []
            first_at = None
            while True:
                a = p.stdout.readline().split()
                if not a:
                    raise RuntimeError("engine ended")
                if a[0].startswith("@"):
                    a = a[1:]
                if a[0] == "TOKEN":
                    got.append(int(a[1]))
                    last = time.monotonic()
                    first_at = first_at or last
                elif a[0] == "DONE":
                    break
                else:
                    raise RuntimeError(" ".join(a))
            emitted.append(got)
            seconds += last - first_at
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.wait(180)
    finally:
        if p.poll() is None:
            p.kill()
    led = [
        dict(x.split("=", 1) for x in l.split()[1:] if "=" in x)
        for l in (out / f"{label}.log").read_text().splitlines()
        if l.startswith("ledger")
    ]
    a, d, k = (sum(int(l[n]) for l in led) for n in ("attempts", "drafted", "kept"))
    tokens = sum(map(len, emitted))
    (out / f"{label}.json").write_text(json.dumps(emitted))
    print(
        f"{label}: turns {len(cuts)} (prompts {cuts[0]}..{cuts[-1]}), tokens {tokens}, cycles {a}, drafts kept {k}/{d} = {k/max(1, d):.3f}, "
        f"tokens per cycle {tokens/max(1, a):.3f}, decode {(tokens-len(cuts))/seconds:.1f} tok/s",
        flush=True,
    )


main()
