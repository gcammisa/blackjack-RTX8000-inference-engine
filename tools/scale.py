#!/usr/bin/env python3
"""Two very long conversations filled for real, across two GPU windows (the first one is saved to disk in between)."""

import argparse
import json
import os
from pathlib import Path
import time

from many_users import Engine
from common import ROOT, engine_env, prompt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("binary", type=Path)
    parser.add_argument("--phase", type=int, choices=(1, 2), required=True)
    parser.add_argument("--store", type=Path, required=True, help="directory kept between the two phases")
    parser.add_argument("--context", type=int, default=1605632)
    parser.add_argument("--base", type=int, default=600000)
    args = parser.parse_args()
    raw = ROOT / ".build" / args.id
    raw.mkdir()
    args.store.mkdir(exist_ok=True)
    env = engine_env(BJN_SM75_LEDGER="1", BJN_SM75_SESSION_DIR=str(args.store / "sessions"))
    p1 = prompt("prompts.json", "p1-2048")
    p2 = prompt("prompts.json", "p2-2048")

    def long(ids):
        middle = ids[32:-96]
        m = args.base - 128
        return ids[:32] + (middle * ((m + len(middle) - 1) // len(middle)))[:m] + ids[-96:]

    extra = [p2[64 + k * 96 : 64 + (k + 1) * 96] for k in range(8)]
    engine = Engine(args.binary.resolve(strict=True), args.context, env, raw / "main.stderr")

    def ask(label, requests):
        start = time.monotonic()
        result = engine.together(requests)
        for name, ids, limit in requests:
            r = result[name]
            print(
                f"{label:26s} {name} prompt={len(ids):7d} TTFT={r['ttft_ms']:10.1f} ms decode={r['decode_tps'] or 0:6.1f} tok/s "
                f"emitted={len(r['ids'])} wall={time.monotonic()-start:.1f} s",
                flush=True,
            )
        return {name: result[name]["ids"] for name, _, _ in requests}

    def admin(line):
        start = time.monotonic()
        engine.child.stdin.write(line + "\n")
        engine.child.stdin.flush()
        lines = []
        while True:
            text = engine.child.stdout.readline().strip()
            if not text or text.startswith("ERR"):
                raise RuntimeError(f'engine: {text or "terminated"}')
            if text.startswith("DONE"):
                break
            lines.append(text)
        print(f'{line}: {time.monotonic()-start:.2f} s | {" | ".join(lines)}', flush=True)

    if args.phase == 1:
        a = long(p1)
        out = ask("A cold", [("A", a, 64)])["A"]
        admin("SPILL A")
        (args.store / "a.json").write_text(json.dumps(a + out + extra[0]))
    else:
        a = json.loads((args.store / "a.json").read_text())
        b = long(p2)
        out_b = ask("B cold", [("B", b, 64)])["B"]
        b = b + out_b + extra[1]
        out_a = ask("A after disk restore", [("A", a, 64)])["A"]
        a = a + out_a + extra[2]
        admin("SESSIONS")
        out = ask("A and B together", [("A", a, 256), ("B", b, 256)])
        a = a + out["A"] + extra[3]
        b = b + out["B"] + extra[4]
        ask("A alone", [("A", a, 256)])
        admin("SESSIONS")
    engine.close()
    print("\n".join(l for l in (raw / "main.stderr").read_text().splitlines() if l.startswith("session")), flush=True)


if __name__ == "__main__":
    main()
