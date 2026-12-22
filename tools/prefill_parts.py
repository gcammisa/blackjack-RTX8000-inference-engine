#!/usr/bin/env python3
"""Where the prompt reading spends its time (diagnostic BJN_SM75_PREFIX_PARTS: every part is synchronized, so
the sum exceeds the real TTFT; use it for proportions) and the plain prompt rate without the diagnostic.
Scenarios: cold:N = first N tokens of the real conversation, cold; turns:FIRST:N = N consecutive turns of it
with the prefix cache (only the new part of each turn is read); bench = the canonical short prompts.
Needs a long real agentic session as token IDs (`history` in service/site_config.py; private, not part of the repository).
usage: prefill_parts.py BINARY OUT LABEL SCENARIO [PARTS=0] [POOL=n] [ENV=VALUE ...]"""

import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from common import FIXTURES, ROOT, engine_env, history, packs


def main():
    binary, out, label, scenario = (
        Path(sys.argv[1]).resolve(strict=True),
        ROOT / ".build" / sys.argv[2],
        sys.argv[3],
        sys.argv[4].split(":"),
    )
    out.mkdir(mode=0o700, exist_ok=True)
    env = engine_env(BJN_SM75_LEDGER="1", BJN_SM75_PREFIX_PARTS="1")
    env.update(dict(a.split("=", 1) for a in sys.argv[5:]))
    if env.pop("PARTS", "1") == "0":
        del env["BJN_SM75_PREFIX_PARTS"]
    requests = []
    if scenario[0] == "bench":
        corpus = {c["label"]: c["ids"] for c in json.loads((FIXTURES / "prompts.json").read_text())["cases"]}
        requests = [(k, f"SPEC 8 " + " ".join(map(str, v))) for k, v in corpus.items()]
        need = 16384
    else:
        full = history()
        if scenario[0] == "cold":
            n = int(scenario[1])
            requests = [(f"cold-{n}", "SPEC 8 " + " ".join(map(str, full[:n].tolist())))]
            need = n + 4096
        else:
            first, turns = int(scenario[1]), int(scenario[2])
            cuts = [i + 1 for i in range(first, len(full)) if full[i] == 248068 and full[i - 2] == 74455][: turns + 1]
            # the first cut only fills the cache; the following ones are the measured turns
            requests = [(f"turn-{c}", "S replay SPEC 8 " + " ".join(map(str, full[:c].tolist()))) for c in cuts]
            need = cuts[-1] + 4096
    pool = int(env.pop("POOL", (need + 4095) // 4096 * 4096))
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
    ttft = []
    try:
        for name, line in requests:
            t0 = time.monotonic()
            p.stdin.write(line + "\n")
            p.stdin.flush()
            first = None
            while True:
                a = p.stdout.readline().split()
                if not a:
                    raise RuntimeError("engine ended")
                if a[0].startswith("@"):
                    a = a[1:]
                if a[0] == "TOKEN":
                    first = first or time.monotonic() - t0
                elif a[0] == "DONE":
                    break
                else:
                    raise RuntimeError(" ".join(a))
            ttft.append((name, first))
        p.stdin.write("QUIT\n")
        p.stdin.flush()
        p.wait(180)
    finally:
        if p.poll() is None:
            p.kill()
    log = (out / f"{label}.log").read_text().splitlines()
    led = [dict(x.split("=", 1) for x in l.split()[1:] if "=" in x) for l in log if l.startswith("ledger")]
    rows = []
    for (name, t), l in zip(ttft, led):
        new = int(l["prompt"]) - int(l["reused"])
        rows.append((name, int(l["prompt"]), new, t))
    measured = rows[1:] if scenario[0] == "turns" else rows
    for name, prompt, new, t in (measured if len(measured) <= 8 else []):
        print(f"{label} {name}: prompt {prompt}, read {new}, TTFT {t:.3f} s, {new/t:.0f} tok/s")
    new, t = sum(r[2] for r in measured), sum(r[3] for r in measured)
    print(f"{label} TOTAL: requests {len(measured)}, read {new}, TTFT {t:.3f} s, {new/t:.0f} tok/s")
    parts = defaultdict(dict)
    for l in log:
        if l.startswith("prefix-part "):
            _, key, ms, n = l.split()
            cls, path = key.split("/", 1)
            parts[cls][path] = (float(ms), int(n))
    (out / f"{label}.json").write_text(json.dumps({"requests": rows, "parts": parts}))
    for cls, d in sorted(parts.items()):
        top = sum(ms for k, (ms, _) in d.items() if "/" not in k)
        tokens = sum(n for k, (_, n) in d.items() if "/" not in k and k != "mirror")
        print(f"-- class {cls}: {tokens} tokens, {top:.0f} ms synchronized, {1e3*top/max(1, tokens):.0f} us per token")
        for k in sorted(d, key=lambda k: (k.count("/"), -d[k][0])):
            ms = d[k][0]
            if ms >= 0.01 * top and k.count("/") <= 3:
                print(f'   {"  "*k.count("/")}{k:34} {ms:9.1f} ms {100*ms/top:5.1f}%')


main()
