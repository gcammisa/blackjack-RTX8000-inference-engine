#!/usr/bin/env python3
"""Rough comparison of two MTP draft heads on the same main model: share of drafts accepted, greedy.
The main model is the same in both pack sets, so the emitted tokens must be identical; only the acceptance
(and with it the speed) may differ. Acceptance does not depend on how busy the card is.
An arm may carry its own engine settings: LABEL=MATRICES,EXPERTS,INDEX@BJN_SM75_DRAFTS=2.
The same label may appear more than once (e.g. new old new) to bracket thermal drift when timing.
Settings after --: MODE=GEN times the single-row step, LONG=1 adds three long continuation prompts of the
standard speed suite (512, 2048 and 8000 IDs), any BJN_SM75_* goes to the engine.
usage: mtp_compare.py BINARY OUT LIMIT LABEL=MATRICES,EXPERTS,INDEX [LABEL=...] [-- ENV=VALUE ... SETTINGS=t=1,k=20,p=0.95,s=7]
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from common import FIXTURES, ROOT, engine_env, packs
from chat_tokens import renderer
from chat_bpe import reference

PROMPTS = [
    (
        "code",
        "high",
        "Write a Python function that merges overlapping intervals, with a short docstring and two test cases.",
    ),
    ("explain", "high", "Explain how a hash table handles collisions, comparing chaining and open addressing."),
    ("italiano", "low", "Scrivi una breve email formale per chiedere il rinvio di una riunione a giovedì prossimo."),
    (
        "math",
        "high",
        "A train leaves at 9:40 and travels 210 km at 84 km/h. At what time does it arrive? Show the steps.",
    ),
    ("list", "off", "List ten practical tips for writing readable shell scripts, one line each."),
    ("story", "off", "Write a short story about a lighthouse keeper who finds a message in a bottle."),
    (
        "json",
        "off",
        "Produce a JSON array of five fictional books, each with title, author, year and a one-sentence summary.",
    ),
    (
        "agent",
        "low",
        "You are debugging a failing unit test in a large repository. Describe step by step how you would find the cause.",
    ),
]


def main():
    cut = sys.argv.index("--") if "--" in sys.argv else len(sys.argv)
    binary, out, limit = Path(sys.argv[1]).resolve(strict=True), ROOT / ".build" / sys.argv[2], int(sys.argv[3])
    arms = [a.split("=", 1) for a in sys.argv[4:cut]]
    extra = dict(a.split("=", 1) for a in sys.argv[cut + 1 :])
    settings = " ".join(extra.pop("SETTINGS", "").split(",")) + " " if "SETTINGS" in extra else ""
    mode = extra.pop("MODE", "SPEC")
    long = extra.pop("LONG", "")
    out.mkdir(mode=0o700, exist_ok=True)
    enc, tok = renderer(), reference()

    def ids(text, effort):
        r = []
        for s in enc.encode(
            [{"role": "user", "content": text}], None, add_generation_prompt=True, reasoning_effort=effort
        ):
            r += (
                tok.encode(s.text, allowed_special="all")
                if s.allow_special
                else tok.encode(s.text, disallowed_special=())
            )
        return r

    prompts = [(name, ids(text, effort)) for name, effort, text in PROMPTS]
    if long == "suite":  # the seven prompts of the standard speed suite only
        corpus = {c["label"]: c["ids"] for c in json.loads((FIXTURES / "prompts.json").read_text())["cases"]}
        hold = {c["label"]: c["ids"] for c in json.loads((FIXTURES / "holdout.json").read_text())["cases"]}
        base = corpus["p1-2048"]
        middle = base[32:-96]
        ext = lambda n: base[:32] + (middle * ((n - 128) // len(middle) + 1))[: n - 128] + base[-96:]
        prompts = [
            ("it-chat", hold["it-chat"]),
            *[(k, corpus[k]) for k in ("p1-512", "p2-512", "p1-2048", "p2-2048")],
            ("ext-4200", ext(4200)),
            ("ext-8000", ext(8000)),
        ]
    elif long:
        corpus = {c["label"]: c["ids"] for c in json.loads((FIXTURES / "prompts.json").read_text())["cases"]}
        base = corpus["p1-2048"]
        middle = base[32:-96]
        prompts += [
            ("p1-512", corpus["p1-512"]),
            ("p1-2048", base),
            ("ext-8000", base[:32] + (middle * (7872 // len(middle) + 1))[:7872] + base[-96:]),
        ]
    result = {}
    for turn, (label, arm) in enumerate(arms):
        key = f"{label}#{turn}"
        env = engine_env(BJN_SM75_PREFIX_CACHE="0", BJN_SM75_LEDGER="1", **extra)
        chosen, *own = arm.split("@")
        pack_set = packs() if chosen == "site" else chosen.split(",")
        env.update(dict(x.split("=", 1) for x in own))
        log = (out / f"{label}-{turn}.log").open("w")
        p = subprocess.Popen(
            [str(binary), *pack_set, "16384"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            env=env,
            text=True,
        )
        assert p.stdout.readline().startswith("READY"), "handshake"
        rows = []
        try:
            for name, prompt in prompts:
                p.stdin.write(f"{mode} {limit} {settings}" + " ".join(map(str, prompt)) + "\n")
                p.stdin.flush()
                got = []
                first = last = None
                while True:
                    a = p.stdout.readline().split()
                    if not a:
                        raise RuntimeError("engine ended")
                    if a[0] == "TOKEN":
                        got.append(int(a[1]))
                        last = time.monotonic()
                        first = first or last
                    elif a[0] == "DONE":
                        break
                    else:
                        raise RuntimeError(" ".join(a))
                rows.append(dict(name=name, ids=got, decode_s=last - first))
            p.stdin.write("QUIT\n")
            p.stdin.flush()
            p.wait(120)
        finally:
            if p.poll() is None:
                p.kill()
        ledger = [
            dict(x.split("=", 1) for x in l.split()[1:] if "=" in x)
            for l in (out / f"{label}-{turn}.log").read_text().splitlines()
            if l.startswith("ledger")
        ]
        for r, l in zip(rows, ledger):
            r.update(
                attempts=int(l["attempts"]),
                accepted=int(l["accepted"]),
                drafted=int(l.get("drafted", 0)),
                kept=int(l.get("kept", 0)),
                draft_ms=float(l["draft_host_ms"]),
                verify_ms=float(l["verify_host_ms"]),
            )
        result[key] = rows
        tps = (sum(len(r["ids"]) for r in rows) - len(rows)) / sum(r["decode_s"] for r in rows)
        a, b = sum(r["attempts"] for r in rows), sum(r["accepted"] for r in rows)
        text = (out / f"{label}-{turn}.log").read_text()
        if "parts steps" in text:
            steps = [int(x) for x in next(l for l in text.splitlines() if l.startswith("parts steps")).split()[2:]]
            print(f"{key:8} device time per verify cycle, by part (ms), cycles {a}:")
            for l in sorted(
                (l.split() for l in text.splitlines() if l.startswith("part ")), key=lambda x: -sum(map(float, x[2:]))
            ):
                print(f"           {l[1]:22} {sum(map(float, l[2:]))/a:6.3f}")
        if not a:
            print(f"{key:8} {mode} decode {tps:6.1f} tok/s = {1000/tps:.2f} ms per single-row step", flush=True)
            continue
        drafted, kept = sum(r["drafted"] for r in rows), sum(r["kept"] for r in rows)
        print(
            f'{key:8} per cycle: draft {sum(r["draft_ms"] for r in rows)/a:.2f} ms, verify {sum(r["verify_ms"] for r in rows)/a:.2f} ms'
            f" | drafts kept {kept}/{drafted} = {kept/max(1, drafted):.3f}, tokens per cycle {1+kept/a:.3f}",
            flush=True,
        )
        print(
            f'{key:8} decode {tps:6.1f} tok/s | first draft accepted {b}/{a} = {b/a:.3f}; tokens per verify cycle {sum(len(r["ids"]) for r in rows)/a:.3f} | per prompt',
            " ".join(f"{r['name']}:{r['accepted']/max(1, r['attempts']):.2f}" for r in rows),
            flush=True,
        )
    labels = list(result)
    same = all(x["ids"] == y["ids"] for l in labels[1:] for x, y in zip(result[labels[0]], result[l]))
    print("emitted tokens identical between the arms:", same, "| tokens", sum(len(r["ids"]) for r in result[labels[0]]))
    (out / "result.json").write_text(json.dumps(result))


main()
