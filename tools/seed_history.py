#!/usr/bin/env python3
"""Does a seeded request depend on what the session generated before it? For each prompt: K sessions, each
first generates with a different seed (the history), then repeats the same seeded request twice. The seeded
answers must be the same in every session.  usage: seed_history.py BINARY [ENV=VALUE ...]"""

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


def ask(session, ids, seed):
    p.stdin.write(f"S {session} SPEC 200 t=0.8 k=20 p=0.95 s={seed} l=1.5 " + " ".join(map(str, ids)) + "\n")
    p.stdin.flush()
    got = []
    while True:
        a = p.stdout.readline().split()
        if a[0].startswith("@"):
            a = a[1:]
        if a[0] == "TOKEN":
            got.append(int(a[1]))
        elif a[0] == "DONE":
            return got
        else:
            raise RuntimeError(" ".join(a))


bad = 0
for label in ("p1-512", "p2-512", "p1-2048"):
    answers = []
    for k in range(4):
        ask(f"{label}-{k}", corpus[label], 1000 + k)
        answers += [ask(f"{label}-{k}", corpus[label], 5), ask(f"{label}-{k}", corpus[label], 5)]
    same = [a == answers[0] for a in answers]
    bad += same.count(False)
    print(
        f'{label}: seeded answers equal to the first: {same.count(True)} of {len(same)}  {"".join("=" if s else "x" for s in same)}'
    )
p.stdin.write("QUIT\n")
p.stdin.flush()
p.wait(60)
print("SEED STABLE" if not bad else "SEED DEPENDS ON THE SESSION HISTORY")
