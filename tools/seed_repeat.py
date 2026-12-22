#!/usr/bin/env python3
"""The same seeded request three times in one session (the second and third resume from the prefix cache):
are the emitted tokens the same?  usage: seed_repeat.py BINARY [ENV=VALUE ...]"""

import json
import subprocess
import sys
from common import FIXTURES, engine_env, packs

corpus = {c["label"]: c["ids"] for c in json.loads((FIXTURES / "prompts.json").read_text())["cases"]}
env = engine_env()
env.update(dict(a.split("=", 1) for a in sys.argv[2:]))
pack_set = packs()
p = subprocess.Popen(
    [sys.argv[1], *pack_set, "16384"],
    stdin=subprocess.PIPE,
    stdout=subprocess.PIPE,
    stderr=subprocess.DEVNULL,
    env=env,
    text=True,
)
assert p.stdout.readline().startswith("READY")
for label in ("it-math", "en-lookup", "p1-512"):
    runs = []
    for _ in range(3):
        p.stdin.write(f"S {label} SPEC 200 t=0.5 k=20 p=0.95 s=5 l=2 " + " ".join(map(str, corpus[label])) + "\n")
        p.stdin.flush()
        got = []
        while True:
            a = p.stdout.readline().split()
            if a[0].startswith("@"):
                a = a[1:]
            if a[0] == "TOKEN":
                got.append(int(a[1]))
            elif a[0] == "DONE":
                break
            else:
                raise RuntimeError(" ".join(a))
        runs.append(got)
    first = lambda x, y: next(
        (i for i, (u, v) in enumerate(zip(x, y)) if u != v), None if len(x) == len(y) else min(len(x), len(y))
    )
    print(
        f"{label}: tokens {[len(r) for r in runs]}, first difference of run 2 and 3 from run 1: {first(runs[0], runs[1])}, {first(runs[0], runs[2])}"
    )
p.stdin.write("QUIT\n")
p.stdin.flush()
p.wait(60)
