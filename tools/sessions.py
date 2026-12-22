#!/usr/bin/env python3
"""Several conversations in one engine process: interleaved turns, host-memory parking, disk save and restore."""

import argparse
import json
import os
from pathlib import Path
import re
import time

from common import ROOT, engine_env, prompt, start


class Engine:
    def __init__(self, binary, context, env, stderr):
        self.err = stderr.open("x")
        began = time.monotonic()
        self.child = start(binary, context, env, self.err)
        self.ready_s = time.monotonic() - began

    def ask(self, name, ids, limit):
        start = time.monotonic_ns()
        self.child.stdin.write(f"S {name} SPEC {limit} " + " ".join(map(str, ids)) + "\n")
        self.child.stdin.flush()
        tokens, stamps = [], []
        while True:
            parts = self.child.stdout.readline().split()
            if parts and parts[0] == "@" + name:  # answers to named requests carry the conversation
                parts = parts[1:]
            if not parts or parts[0] == "ERR":
                raise RuntimeError(f'engine: {" ".join(parts) or "terminated"}')
            if parts[0] == "DONE":
                break
            tokens.append(int(parts[1]))
            stamps.append(time.monotonic_ns())
        decode = None if len(tokens) < 2 else (len(tokens) - 1) * 1e9 / (stamps[-1] - stamps[0])
        return dict(ids=tokens, ttft_ms=(stamps[0] - start) / 1e6, decode_tps=decode)

    def admin(self, line):
        start = time.monotonic()
        self.child.stdin.write(line + "\n")
        self.child.stdin.flush()
        lines = []
        while True:
            text = self.child.stdout.readline().strip()
            if not text or text.startswith("ERR"):
                raise RuntimeError(f'engine: {text or "terminated"}')
            if text.startswith("DONE"):
                return lines, (time.monotonic() - start) * 1e3
            lines.append(text)

    def close(self):
        self.child.stdin.write("QUIT\n")
        self.child.stdin.flush()
        code = self.child.wait(timeout=300)
        self.err.close()
        if code:
            raise RuntimeError(f"engine exit {code}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("binary", type=Path)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--base", type=int, required=True)
    parser.add_argument("--limit", type=int, default=64)
    parser.add_argument("--chunk", type=int, default=96)
    parser.add_argument(
        "--control", action="store_true", help="replay each conversation alone in a fresh process and compare IDs"
    )
    args = parser.parse_args()
    raw = ROOT / ".build" / args.id
    raw.mkdir()
    env = engine_env(BJN_SM75_LEDGER="1")
    binary = args.binary.resolve(strict=True)
    p1 = prompt("prompts.json", "p1-2048")
    p2 = prompt("prompts.json", "p2-2048")

    def long(ids, rotate):
        middle = ids[32:-96]
        middle = middle[rotate:] + middle[:rotate]
        m = args.base - 128
        return ids[:32] + (middle * ((m + len(middle) - 1) // len(middle)))[:m] + ids[-96:]

    state = {"A": long(p1, 0), "B": long(p2, 0), "C": long(p1, 700)}
    chunks = iter(p2[64 + k * args.chunk : 64 + (k + 1) * args.chunk] for k in range(18))
    rows = []
    engine = Engine(binary, args.context, dict(env, BJN_SM75_SESSION_DIR=str(raw / "sessions")), raw / "main.stderr")

    def turn(name, label):
        result = engine.ask(name, state[name], args.limit)
        rows.append(dict(conversation=name, label=label, prompt=state[name], **result))
        state[name] = state[name] + result["ids"] + next(chunks)
        print(
            f"{name} {label:12s} prompt={len(rows[-1]['prompt']):7d} TTFT={result['ttft_ms']:9.1f} ms "
            f"decode={result['decode_tps'] or 0:.1f} emitted={len(result['ids'])}",
            flush=True,
        )

    def admin(line):
        lines, ms = engine.admin(line)
        print(f'{line}: {ms:.1f} ms {" | ".join(lines)}', flush=True)

    for name in "ABC":
        turn(name, "cold")
    for name in "ABC":
        turn(name, "resume")
    admin("PARK A")
    turn("A", "after-park")
    admin("SPILL B")
    turn("B", "after-spill")
    turn("C", "resume")
    admin("SESSIONS")
    engine.close()
    log = (raw / "main.stderr").read_text().splitlines()
    for row, line in zip(rows, [l for l in log if l.startswith("ledger")]):
        row["reused"] = int(re.search(r"reused=(\d+)", line).group(1))
    for line in log:
        if line.startswith("session"):
            print(line, flush=True)
    print("reused per turn:", [(r["conversation"], r["label"], r["reused"]) for r in rows], flush=True)
    if args.control:
        for name in "ABC":
            alone = Engine(binary, args.context, env, raw / f"control-{name}.stderr")
            mine = [r for r in rows if r["conversation"] == name]
            same = []
            for r in mine:
                r["control_ids"] = alone.ask("default", r["prompt"], args.limit)["ids"]
                same.append(r["control_ids"] == r["ids"])
            alone.close()
            print(f"conversation {name}: turns equal to the same conversation alone: {same}", flush=True)
    (raw / "samples.jsonl").write_text(
        "".join(
            json.dumps({k: v for k, v in r.items() if k != "prompt"} | dict(prompt_tokens=len(r["prompt"]))) + "\n"
            for r in rows
        )
    )


if __name__ == "__main__":
    main()
