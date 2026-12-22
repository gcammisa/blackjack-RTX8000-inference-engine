#!/usr/bin/env python3
"""Time of one trunk step with 1..4 rows of one conversation after a real prompt (request ROWCOST of the engine).
usage: row_cost.py BINARY OUT PROMPT_IDS [ENV=VALUE ...]"""

import json
import os
import statistics
import subprocess
import sys
from collections import defaultdict
from pathlib import Path
from common import FIXTURES, ROOT, engine_env, packs


def main():
    binary, out, n = Path(sys.argv[1]).resolve(strict=True), ROOT / ".build" / sys.argv[2], int(sys.argv[3])
    out.mkdir(mode=0o700, exist_ok=True)
    corpus = {c["label"]: c["ids"] for c in json.loads((FIXTURES / "prompts.json").read_text())["cases"]}
    base = corpus["p1-2048"]
    middle = base[32:-96]
    ids = (base[:32] + middle * 8)[: n + 9000]
    env = engine_env(BJN_SM75_PREFIX_CACHE="0", BJN_SM75_LANES="1")
    env.update(dict(a.split("=", 1) for a in sys.argv[4:]))
    pack_set = packs()
    p = subprocess.Popen(
        [str(binary), *pack_set, "16384"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=(out / "engine.log").open("w"),
        env=env,
        text=True,
    )
    assert p.stdout.readline().startswith("READY"), "handshake"
    p.stdin.write(f"ROWCOST {n} " + " ".join(map(str, ids)) + "\nQUIT\n")
    p.stdin.flush()
    rows = defaultdict(list)
    parts = {}
    for line in p.stdout:
        a = line.split()
        if a[0] == "PART":
            parts[a[1]] = [float(x) for x in a[2:]]
        elif a[0] == "ROWCOST":
            rows[(a[1], int(a[2]))].append(float(a[3]))
        elif a[0] == "DONE":
            break
        else:
            raise RuntimeError(line)
    p.wait(120)
    med = {k: statistics.median(v) for k, v in rows.items()}
    if parts:
        print("part (ms per step)      1 row  2 rows  3 rows  4 rows | row 2   row 3   row 4")
        for name, v in sorted(parts.items(), key=lambda x: -x[1][3]):
            print(
                f"{name:20} "
                + " ".join(f"{x:7.2f}" for x in v)
                + " | "
                + " ".join(f"{v[i]-v[i-1]:+7.2f}" for i in (1, 2, 3))
            )
        tot = [sum(v[i] for v in parts.values()) for i in range(4)]
        print(
            f'{"sum of parts":20} '
            + " ".join(f"{x:7.2f}" for x in tot)
            + " | "
            + " ".join(f"{tot[i]-tot[i-1]:+7.2f}" for i in (1, 2, 3))
        )
        return
    for k, v in rows.items():
        print(f'{k[0]:6} rows {k[1]}: median {med[k]:6.2f} ms  (rounds {" ".join(f"{x:.2f}" for x in v)})')
    (out / "result.json").write_text(json.dumps({f"{k[0]}-{k[1]}": v for k, v in rows.items()}))
    skipped = [name[5:] for (name, _) in rows if name.startswith("skip-")]
    if skipped:
        refs = [v[0] for (name, _), v in rows.items() if name.startswith(("before-", "after-"))]
        print(
            f"two-row step: {statistics.median(refs):.2f} ms median of {len(refs)} references (min {min(refs):.2f}, max {max(refs):.2f})"
        )
        print("time saved by leaving a part out, against its own references before and after (their gap in brackets):")
        for name in skipped:
            b, a, x = rows[("before-" + name, 2)][0], rows[("after-" + name, 2)][0], rows[("skip-" + name, 2)][0]
            print(f"   {name:10} {(a+b)/2-x:6.2f} ms  {100*((a+b)/2-x)/((a+b)/2):5.1f}%   [{abs(a-b):.2f}]")
    for n in (2, 3, 4):
        if ("step", n) in med:
            print(f'step of {n} rows: {med[("step", n)]:.2f} ms, {med[("step", n)]-med[("step", n-1)]:+.2f} ms for row {n}')
    print("head:", ", ".join(f"{k[1]} rows {v:.2f} ms" for k, v in sorted(med.items()) if k[0] == "head"))


main()
