#!/usr/bin/env python3
"""Several conversations generating at the same time in one engine process: rates by how many run together, and
every answer against the same conversation replayed alone (greedy and seeded sampling must not depend on who else
is generating)."""

import argparse
import json
from pathlib import Path
import time

from common import ROOT, engine_env, prompt, start

SAMPLED = "t=0.8 k=20 p=0.95 s={seed} l=1.5 "


class Engine:
    def __init__(self, binary, context, env, stderr):
        self.err = stderr.open("x")
        self.child = start(binary, context, env, self.err)

    def together(self, requests):
        """requests: [(name, ids, limit, settings)], all sent before any answer is read."""
        sent = time.monotonic_ns()
        for name, ids, limit, settings in requests:
            self.child.stdin.write(f"S {name} SPEC {limit} {settings}" + " ".join(map(str, ids)) + "\n")
        self.child.stdin.flush()
        out = {name: dict(ids=[], stamps=[]) for name, *_ in requests}
        open_ = set(out)
        while open_:
            parts = self.child.stdout.readline().split()
            stamp = time.monotonic_ns()
            if len(parts) != 3 or not parts[0].startswith("@") or parts[0][1:] not in out or parts[1] == "ERR":
                raise RuntimeError(f'engine: {" ".join(parts) or "terminated"}')
            name = parts[0][1:]
            if parts[1] == "DONE":
                open_.discard(name)
            else:
                out[name]["ids"].append(int(parts[2]))
                out[name]["stamps"].append(stamp)
        for r in out.values():
            r["ttft_ms"] = (r["stamps"][0] - sent) / 1e6
        return out

    def close(self):
        self.child.stdin.write("QUIT\n")
        self.child.stdin.flush()
        code = self.child.wait(timeout=300)
        self.err.close()
        if code:
            raise RuntimeError(f"engine exit {code}")


def rate(results):
    """Tokens per second while every request of the round was generating, in total and for the slowest and fastest."""
    begin = max(r["stamps"][0] for r in results.values())
    end = min(r["stamps"][-1] for r in results.values())
    if end <= begin:
        return None
    each = [sum(begin < s <= end for s in r["stamps"]) * 1e9 / (end - begin) for r in results.values()]
    return sum(each), min(each), max(each)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("binary", type=Path)
    parser.add_argument("--context", type=int, required=True, help="context pool of the engine")
    parser.add_argument("--base", type=int, required=True, help="prompt IDs of every conversation")
    parser.add_argument("--limit", type=int, default=256)
    parser.add_argument("--lanes", type=int, default=4)
    parser.add_argument("--together", default="1,2,3,4", help="how many generate at once, round by round")
    parser.add_argument("--sampled", action="store_true", help="odd conversations sample with a seed")
    parser.add_argument("--no-control", action="store_true")
    parser.add_argument("env", nargs="*", help="ENV=VALUE for the engine")
    args = parser.parse_args()
    raw = ROOT / ".build" / args.id
    raw.mkdir()
    env = engine_env(BJN_SM75_LEDGER="1", BJN_SM75_LANES=str(args.lanes))
    env.update(dict(a.split("=", 1) for a in args.env))
    binary = args.binary.resolve(strict=True)
    sources = [prompt("prompts.json", "p1-2048"), prompt("prompts.json", "p2-2048")]

    def long(ids, rotate):
        middle = ids[32:-96]
        middle = middle[rotate:] + middle[:rotate]
        m = args.base - 128
        return ids[:32] + (middle * ((m + len(middle) - 1) // len(middle)))[:m] + ids[-96:]

    sizes = [int(k) for k in args.together.split(",")]
    names = [f"c{i}" for i in range(max(sizes))]
    state = {n: long(sources[i % 2], 173 * i) for i, n in enumerate(names)}
    settings = {n: SAMPLED.format(seed=11 + i) if args.sampled and i % 2 else "" for i, n in enumerate(names)}
    fill = sources[1][64:-96]
    log = {n: [] for n in names}
    engine = Engine(binary, args.context, env, raw / "main.stderr")
    turn = 0

    def round_(label, group, limit):
        nonlocal turn
        results = engine.together([(n, state[n], limit, settings[n]) for n in group])
        for n in group:
            log[n].append((state[n], limit, results[n]["ids"]))
            turn += 1
            state[n] = state[n] + results[n]["ids"] + [fill[(turn * 97 + i) % len(fill)] for i in range(96)]
        return results

    for n in names:
        r = round_("cold", [n], 16)[n]
        print(f"cold read {n}: prompt {len(log[n][0][0])}, first token after {r['ttft_ms']:.0f} ms", flush=True)
    summary = {}
    for k in sizes:
        results = round_(f"{k} together", names[:k], args.limit)
        got = rate(results)
        if got is None:
            print(f"{k} together: the answers did not overlap", flush=True)
            continue
        total, low, high = got
        summary[k] = total
        gain = f"  = {total/summary[sizes[0]]:.2f}x the first round" if k != sizes[0] else ""
        ttft = max(r["ttft_ms"] for r in results.values())
        print(
            f"{k:2d} together: {total:6.1f} tok/s in all, {low:5.1f} to {high:5.1f} each, last first token after {ttft:.0f} ms{gain}",
            flush=True,
        )
    engine.close()
    errlog = (raw / "main.stderr").read_text()
    steps = next((l for l in errlog.splitlines() if l.startswith("parts steps")), None)
    if steps:
        print("decode steps by rows:", steps.split()[2:], flush=True)
    wrong = total = 0
    if not args.no_control:
        for n in names:
            alone = Engine(binary, args.context, env, raw / f"control-{n}.stderr")
            same = [alone.together([(n, ids, limit, settings[n])])[n]["ids"] == emitted for ids, limit, emitted in log[n]]
            alone.close()
            total += len(same)
            wrong += same.count(False)
            if not all(same):
                print(f"conversation {n} ({'sampled' if settings[n] else 'greedy'}): differs from the same alone: {same}", flush=True)
        print(f"answers equal to the same conversation alone: {total-wrong} of {total}", flush=True)
    (raw / "result.json").write_text(json.dumps(dict(rates=summary, checked=total, wrong=wrong)))
    raise SystemExit(1 if wrong else 0)


if __name__ == "__main__":
    main()
