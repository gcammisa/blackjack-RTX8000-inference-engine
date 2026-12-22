#!/usr/bin/env python3
"""Why does a long agentic conversation stay in its reasoning? One real prompt, variants of it and of the
engine, each read cold in a fresh engine; then sampled continuations with the service's default settings.
Reported per continuation: whether the reasoning closed, whether a tool call followed, repetition.
usage: loop_diag.py BINARY OUT LABEL STRIP(none|all|old|loops|high) SEEDS LENGTH [ENV=VALUE ...]
Names in capitals without the BJN_ prefix are settings of this script: POOL, SETTINGS (sampling words of the
engine protocol, comma separated, added to t=1 k=20 p=0.95), PACKS (matrix,expert,index), CUT (earlier cut of the conversation), GREEDY=1, SEEDLIST (seeds, comma separated, instead of the first SEEDS from 100).
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from common import ROOT, engine_env, history, packs

CUT, IM_START, THINK, END_THINK, TOOL_CALL = 158499, 248045, 248068, 248069, 248058


def repetition(x):
    """Share of tokens whose 6-gram already occurred earlier in x."""
    seen = set()
    hits = 0
    for i in range(5, len(x)):
        g = tuple(x[i - 5 : i + 1])
        hits += g in seen
        seen.add(g)
    return hits / max(1, len(x) - 5)


def variant(ids, strip):
    """strip='all': earlier turns keep answers and tool calls but not their reasoning.
    strip='old': the same, only for turns before the last user message (the template's preserve_thinking=false).
    strip='loops': only the reasoning blocks that repeat themselves (share of repeated 6-grams >= 0.25)."""
    if strip == "none":
        return ids
    if strip == "high":  # the model's own default effort instead of the "low" this client's requests carried
        from chat_bpe import reference

        tok = reference()
        low, high = tok.encode("Reasoning effort is set to low."), tok.encode("Reasoning effort is set to high.")
        head = ids[:40].tolist()
        at = next(i for i in range(40) if head[i : i + len(low)] == low)
        return np.concatenate([ids[:at], np.array(high, dtype=np.int32), ids[at + len(low) :]])
    starts = [int(s) for s in np.flatnonzero(ids == IM_START)] + [len(ids)]
    users = [s for s in starts[:-1] if ids[s + 1] == 846]  # "user"
    limit = users[-1] if strip == "old" else len(ids)
    keep = np.ones(len(ids), bool)
    for s, e in zip(starts, starts[1:]):
        seg = ids[s:e]
        if s >= limit or THINK not in seg[:6]:
            continue
        close = np.flatnonzero(seg == END_THINK)
        if strip == "loops" and (not len(close) or repetition(seg[: int(close[0])].tolist()) < 0.25):
            continue
        if len(close):
            keep[s + int(np.flatnonzero(seg == THINK)[0]) + 1 : s + int(close[0])] = False
    return ids[keep]


def main():
    binary, out, label, strip = (
        Path(sys.argv[1]).resolve(strict=True),
        ROOT / ".build" / sys.argv[2],
        sys.argv[3],
        sys.argv[4],
    )
    seeds, length = int(sys.argv[5]), int(sys.argv[6])
    out.mkdir(mode=0o700, exist_ok=True)
    opts = dict(a.split("=", 1) for a in sys.argv[7:])
    full = history()
    cut = CUT
    if "CUT" in opts:  # the first place at or after CUT where an assistant turn begins
        want = int(opts.pop("CUT"))
        cut = next(i + 1 for i in range(want, len(full)) if full[i] == THINK and full[i - 2] == 74455)
    greedy = opts.pop("GREEDY", "")
    full = full[:cut]
    assert full[-1] == THINK
    ids = variant(full, strip)
    prompt = " ".join(map(str, ids.tolist()))
    env = engine_env(BJN_SM75_LEDGER="1")
    env.update(opts)
    pool = int(env.pop("POOL", 262144))
    env_seeds = env.pop("SEEDLIST", "")
    settings = "" if greedy else " ".join(["t=1", "k=20", "p=0.95", *filter(None, env.pop("SETTINGS", "").split(","))])
    pack_set = env.pop("PACKS").split(",") if "PACKS" in env else packs()
    log = (out / f"{label}.log").open("w")
    p = subprocess.Popen(
        [str(binary), *pack_set, str(pool)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=log,
        env=env,
        text=True,
    )
    assert p.stdout.readline().startswith("READY"), "handshake"

    def ask(line):
        p.stdin.write(line + "\n")
        p.stdin.flush()
        got = []
        while True:
            a = p.stdout.readline().split()
            if not a:
                raise RuntimeError("engine ended")
            if a[0].startswith("@"):
                a = a[1:]
            if a[0] == "TOKEN":
                got.append(int(a[1]))
            elif a[0] == "DONE":
                return got
            else:
                raise RuntimeError(" ".join(a))

    res = dict(label=label, strip=strip, prompt=len(ids), env=sys.argv[7:], settings=settings, runs=[])
    try:
        t0 = time.monotonic()
        ask(f"SPEC 1 {settings} s=1 {prompt}")
        res["read_s"] = round(time.monotonic() - t0, 1)
        print(label, "prompt", len(ids), "read_s", res["read_s"], flush=True)
        turns = [int(x) for x in env.pop("TURNS", "").split(",") if x]
        for s in [int(x) - 100 for x in env_seeds.split(",")] if env_seeds else range(seeds):
            t0 = time.monotonic()
            got = ask(f"SPEC {length} {settings} s={100+s} {prompt}")
            grams = set()
            rep = []
            for i in range(5, len(got)):
                g = tuple(got[i - 5 : i + 1])
                rep.append(g in grams)
                grams.add(g)
            close = got.index(END_THINK) if END_THINK in got else -1
            after = got[close + 1 :] if close >= 0 else []
            run = dict(
                seed=100 + s,
                tokens=len(got),
                after_think=len(after),
                ended=bool(got) and got[-1] in (248046, 248044),
                tps=round(len(got) / (time.monotonic() - t0), 1),
                think_closed_at=close,
                tool_call=TOOL_CALL in got,
                repeated=round(sum(rep) / max(1, len(rep)), 3),
                repeated_tail=round(sum(rep[-800:]) / max(1, len(rep[-800:])), 3),
            )
            res["runs"].append(run)
            (out / f"{label}-seed{100+s}.i32").write_bytes(np.array(got, dtype=np.int32).tobytes())
            print(label, run, flush=True)
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.wait(120)
    finally:
        if p.poll() is None:
            p.kill()
    ledger = [
        dict(x.split("=", 1) for x in l.split()[1:] if "=" in x)
        for l in (out / f"{label}.log").read_text().splitlines()
        if l.startswith("ledger")
    ][1:]
    for r, l in zip(res["runs"], ledger):
        r["loop_at"] = int(l.get("loop_at", -1))
        r["closed_at"] = int(l.get("closed_at", -1))
        r["accepted"] = round(int(l["accepted"]) / max(1, int(l["attempts"])), 3)
    done = sum(r["tool_call"] for r in res["runs"])
    res["tool_calls"] = f'{done}/{len(res["runs"])}'
    (out / f"{label}.json").write_text(json.dumps(res, indent=1))
    print(
        label,
        "loop penalty began at",
        [r.get("loop_at") for r in res["runs"]],
        "reasoning closed at",
        [r.get("closed_at") for r in res["runs"]],
        "accepted",
        [r.get("accepted") for r in res["runs"]],
    )
    print(
        label,
        "SUMMARY tool calls",
        res["tool_calls"],
        "median reasoning of finished",
        sorted(r["think_closed_at"] for r in res["runs"] if r["tool_call"])[done // 2] if done else "-",
        flush=True,
    )


main()
