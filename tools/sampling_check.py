#!/usr/bin/env python3
"""Sampling of the native engine: greedy unchanged, seeds reproducible, and the drawn tokens follow the
distribution computed independently from the engine's own logits (temperature, top-k, top-p)."""

import json
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
import numpy as np
from common import ROOT, engine_env, packs
from chat_tokens import renderer
from chat_bpe import reference


def main():
    binary, out = Path(sys.argv[1]).resolve(strict=True), ROOT / ".build" / sys.argv[2]
    extra = dict(a.split("=", 1) for a in sys.argv[3:])  # engine settings, e.g. on a shared card
    out.mkdir()
    enc, tok = renderer(), reference()

    def ids(text):
        segs = enc.encode([{"role": "user", "content": text}], None, add_generation_prompt=True, reasoning_effort="off")
        r = []
        for s in segs:
            r += (
                tok.encode(s.text, allowed_special="all")
                if s.allow_special
                else tok.encode(s.text, disallowed_special=())
            )
        return r

    dump = out / "logits.bin"
    env = engine_env(BJN_SM75_PREFIX_CACHE="0", BJN_SM75_LEDGER="1", BJN_SM75_DUMP_LOGITS=str(dump), **extra)
    pack_set = packs()
    log = (out / "engine.log").open("w")
    p = subprocess.Popen(
        [str(binary), *pack_set, "32768"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log, env=env, text=True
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
            if a[0] == "TOKEN":
                got.append(int(a[1]))
            elif a[0] == "DONE":
                return got
            else:
                raise RuntimeError(" ".join(a))

    res = {}
    try:
        story = " ".join(map(str, ids("Write a short story about a lighthouse keeper.")))
        greedy = ask(f"SPEC 200 {story}")
        res["greedy_same_with_t0"] = ask(f"SPEC 200 t=0 k=20 p=0.95 s=5 {story}") == greedy
        a = ask(f"SPEC 200 t=1 k=20 p=0.95 s=7 {story}")
        b = ask(f"SPEC 200 t=1 k=20 p=0.95 s=7 {story}")
        c = ask(f"SPEC 200 t=1 k=20 p=0.95 s=8 {story}")
        res["same_seed_same_tokens"] = a == b
        res["other_seed_differs"] = a != c and a != greedy
        res["sampled_text"] = tok.decode([t for t in a if t < 248000])[:160]
        # Presence penalty: r=0 is the plain request; with r=2 a token already generated is chosen less often.
        res["presence_zero_is_plain"] = ask(f"SPEC 200 t=1 k=20 p=0.95 s=7 r=0 {story}") == a
        pen = ask(f"SPEC 200 t=0 r=2 {story}")
        res["presence_changes_greedy"] = pen != greedy
        res["distinct_tokens"] = dict(greedy=len(set(greedy)), presence_2=len(set(pen)))
        res["loop_setting_idle_on_normal_text"] = ask(f"SPEC 200 t=1 k=20 p=0.95 s=7 l=1.5 {story}") == a
        t0 = time.monotonic()
        long = ask(f"SPEC 1500 t=1 k=20 p=0.95 s=11 {story}")
        sampled_s = time.monotonic() - t0
        t0 = time.monotonic()
        longg = ask(f"SPEC 1500 {story}")
        greedy_s = time.monotonic() - t0
        res["wall_tps"] = dict(
            sampled=round(len(long) / sampled_s, 1),
            greedy=round(len(longg) / greedy_s, 1),
            sampled_tokens=len(long),
            greedy_tokens=len(longg),
        )
        # Distribution of the first token, three settings, against the engine's own logits.
        word = " ".join(map(str, ids("Name one animal. Answer with a single word.")))
        dist = {}
        for name, (t, k, pp, n) in dict(
            default=(1.0, 20, 0.95, 600), hot_wide=(1.5, 0, 1.0, 600), cool_top5=(0.7, 5, 0.9, 300)
        ).items():
            dump.unlink(missing_ok=True)
            seen = Counter(ask(f"SPEC 1 t={t} k={k} p={pp} s={1000+i} {word}")[0] for i in range(n))
            logits = np.fromfile(dump, dtype=np.float32)[-248320:].astype(np.float64)
            order = np.argsort(-logits, kind="stable")
            if k:
                order = order[:k]
            w = np.exp((logits[order] - logits[order[0]]) / t)
            cum = np.cumsum(w)
            keep = int(np.searchsorted(cum, pp * cum[-1])) + 1
            order, w = order[:keep], w[:keep] / w[:keep].sum()
            outside = sum(v for i, v in seen.items() if i not in set(order.tolist()))
            chi = sum((seen.get(int(i), 0) - n * q) ** 2 / (n * q) for i, q in zip(order, w) if n * q >= 5)
            dof = sum(1 for q in w if n * q >= 5) - 1
            dist[name] = dict(
                support=keep,
                outside_support=outside,
                chi2=round(chi, 1),
                dof=dof,
                top=[
                    (tok.decode([int(i)]), round(float(q), 3), round(seen.get(int(i), 0) / n, 3))
                    for i, q in list(zip(order, w))[:5]
                ],
            )
        res["distribution"] = dist
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.wait(60)
    finally:
        if p.poll() is None:
            p.kill()
    rows = [
        dict(x.split("=", 1) for x in l.split()[1:])
        for l in (out / "engine.log").read_text().splitlines()
        if l.startswith("ledger")
    ]
    big = [r for r in rows if int(r["emitted"]) >= 1000]
    res["accept"] = [
        dict(
            temperature=r["temperature"],
            accepted=round(int(r["accepted"]) / max(1, int(r["attempts"])), 3),
            wide_draws=r["wide_draws"],
            drawn=r["drawn"],
        )
        for r in big
    ]
    (out / "result.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


main()
