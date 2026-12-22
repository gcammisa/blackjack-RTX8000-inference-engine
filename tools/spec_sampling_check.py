#!/usr/bin/env python3
"""Speculative sampling must not change what the model says: the same request with many seeds, with the
draft drawn and verified by rejection (on) and with plain sampling of every row (off). The sequences of
the first tokens must follow the same distribution in the two arms (chi-square test of homogeneity).
ARMS: two settings of the engine to compare, as NAME=VALUE,NAME=VALUE (default: speculative sampling on, off).
usage: spec_sampling_check.py BINARY OUT SEEDS [ARM_A ARM_B]"""

import os
import subprocess
import sys
from collections import Counter
from pathlib import Path
from common import ROOT, engine_env, packs
from chat_tokens import renderer
from chat_bpe import reference


def main():
    binary, out, seeds = Path(sys.argv[1]).resolve(strict=True), ROOT / ".build" / sys.argv[2], int(sys.argv[3])
    arms = sys.argv[4:6] if len(sys.argv) >= 6 else ["BJN_SM75_SPEC_SAMPLING=1", "BJN_SM75_SPEC_SAMPLING=0"]
    out.mkdir(mode=0o700, exist_ok=True)
    enc, tok = renderer(), reference()

    def ids(text):
        r = []
        for s in enc.encode(
            [{"role": "user", "content": text}], None, add_generation_prompt=True, reasoning_effort="off"
        ):
            r += (
                tok.encode(s.text, allowed_special="all")
                if s.allow_special
                else tok.encode(s.text, disallowed_special=())
            )
        return " ".join(map(str, r))

    prompts = dict(
        animals=ids("Name three animals, separated by commas. Nothing else."),
        sentence=ids("Write one short sentence about the weather."),
    )
    pack_set = packs()
    seen = {}
    for arm, setting in zip(("on", "off"), arms):
        env = engine_env(BJN_SM75_LEDGER="1")
        env.update(dict(x.split("=", 1) for x in setting.split(",") if x))
        p = subprocess.Popen(
            [str(binary), *pack_set, "16384"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=(out / f"{arm}.log").open("w"),
            env=env,
            text=True,
        )
        assert p.stdout.readline().startswith("READY"), "handshake"
        for name, prompt in prompts.items():
            rows = []
            for s in range(seeds):
                p.stdin.write(f"SPEC 8 t=1 k=20 p=0.95 s={5000+s} {prompt}\n")
                p.stdin.flush()
                got = []
                while True:
                    a = p.stdout.readline().split()
                    if a[0] == "TOKEN":
                        got.append(int(a[1]))
                    elif a[0] == "DONE":
                        break
                    else:
                        raise RuntimeError(" ".join(a))
                rows.append(got)
            seen[(arm, name)] = rows
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.wait(120)
        led = [
            dict(x.split("=", 1) for x in l.split()[1:] if "=" in x)
            for l in (out / f"{arm}.log").read_text().splitlines()
            if l.startswith("ledger")
        ]
        print(
            f'{arm} ({setting}): drafts kept {sum(int(l["kept"]) for l in led)}/{sum(int(l["drafted"]) for l in led)}'
        )
    ok = True
    for name in prompts:
        for depth in (2, 3, 4, 5):  # tokens from the second on are produced with drafts; token 1 never is
            a = Counter(tuple(r[:depth]) for r in seen[("on", name)])
            b = Counter(tuple(r[:depth]) for r in seen[("off", name)])
            chi = 0.0
            dof = -1
            rare = [0, 0]
            for key in set(a) | set(b):
                x, y = a[key], b[key]
                if x + y < 10:
                    rare[0] += x
                    rare[1] += y
                    continue
                exp = (x + y) / 2
                chi += (x - exp) ** 2 / exp + (y - exp) ** 2 / exp
                dof += 1
            if sum(rare) >= 10:
                exp = sum(rare) / 2
                chi += (rare[0] - exp) ** 2 / exp + (rare[1] - exp) ** 2 / exp
                dof += 1
            dof = max(1, dof)
            z = (chi - dof) / (2 * dof) ** 0.5
            print(
                f"{name}: first {depth} tokens, {len(a)} and {len(b)} distinct sequences, chi2 {chi:.1f} with {dof} dof (z {z:+.2f})"
            )
            ok &= z < 3.5
            top = a.most_common(1)[0][0]
            print(f"   most common: {tok.decode(list(top))!r} on {a[top]/seeds:.3f} off {b[top]/seeds:.3f}")
    print("SAME DISTRIBUTION" if ok else "DISTRIBUTIONS DIFFER")


main()
