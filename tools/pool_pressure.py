#!/usr/bin/env python3
"""A context pool smaller than what the running requests hold. Three conversations that do not fit together read
their prompts at the same time, then generate until their regions must grow. They take turns in VRAM, and every
answer must equal the same conversation alone in a large pool. Then two requests with the same long prompt arrive
together: the second must wait for the first and continue from its conversation instead of reading it again."""

import argparse
import re
from pathlib import Path

from common import ROOT, engine_env, prompt
from many_users import SAMPLED, Engine


def ledger(path):
    return [dict(re.findall(r"(\w+)=(\S+)", l)) for l in path.read_text().splitlines() if l.startswith("ledger")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("binary", type=Path)
    parser.add_argument("--limit", type=int, default=4000)
    parser.add_argument("--ids", type=int, default=29000, help="prompt IDs of each of the three conversations")
    parser.add_argument("--pool", type=int, default=81920, help="context pool: less than their three regions")
    parser.add_argument("--turn", default="1", help="BJN_SM75_TURN_SECONDS")
    parser.add_argument("--small", type=int, default=0, help="a fourth conversation of this many IDs joins the second round")
    parser.add_argument("--rates-only", action="store_true", help="no replay alone and no twin requests: times and turns only")
    args = parser.parse_args()
    raw = ROOT / ".build" / args.id
    raw.mkdir()
    binary = args.binary.resolve(strict=True)
    sources = [prompt("prompts.json", "p1-2048"), prompt("prompts.json", "p2-2048")]

    def long(ids, rotate, n):
        middle = ids[32:-96]
        middle = middle[rotate:] + middle[:rotate]
        return ids[:32] + (middle * ((n + len(middle)) // len(middle)))[: n - 128] + ids[-96:]

    # By default 29,000 IDs each: a region of two segments, and a third one after some 3,400 generated tokens.
    # The pool has five segments. With --ids 500000 --pool 1228800 --limit 3000 --rates-only the same at the size of real long sessions.
    names = ["a", "b", "c"]
    state = {n: long(sources[i % 2], 211 * i, args.ids) for i, n in enumerate(names)}
    settings = {n: SAMPLED.format(seed=31 + i) if i == 1 else "" for i, n in enumerate(names)}
    env = engine_env(BJN_SM75_LEDGER="1", BJN_SM75_TURN_SECONDS=args.turn)
    engine = Engine(binary, args.pool, env, raw / "small.stderr")
    log = {n: [] for n in names}
    fill = sources[1][64:-96]
    for turn, limit in enumerate((16, args.limit)):
        if turn and args.small:
            names.append("d")
            state["d"], settings["d"], log["d"] = long(sources[1], 977, args.small), "", []
        got = engine.together([(n, state[n], limit, settings[n]) for n in names])
        span = (max(r["stamps"][-1] for r in got.values()) - min(r["stamps"][0] for r in got.values())) / 1e9
        print(
            f"round {turn}: {limit} tokens each, first tokens after {sorted(round(r['ttft_ms']/1000, 1) for r in got.values())} s,"
            f" {sum(len(r['ids']) - 1 for r in got.values())/max(span, 1e-9):.0f} tok/s in all while generating",
            flush=True,
        )
        for n in names:
            log[n].append((state[n], limit, got[n]["ids"]))
            state[n] = state[n] + got[n]["ids"] + [fill[(turn * 131 + i) % len(fill)] for i in range(200)]
    engine.close()
    text = (raw / "small.stderr").read_text()
    rows = ledger(raw / "small.stderr")
    # A request that takes turns comes back to a region for what it holds by then.
    larger, size = 0, {}
    for line in text.splitlines():
        if line.startswith("session") and "reserved=" in line:
            f = dict(re.findall(r"(\w+)=(\S+)", line))
            larger += " resumed " in line and int(f["reserved"]) > size.get(f["name"], 0)
            size[f["name"]] = int(f["reserved"])
    print(
        f"small pool: {len(rows)} requests, left VRAM and came back {sum(int(r['suspensions']) for r in rows)} times,"
        f" {larger} of them to a larger region, slid together {text.count('compaction')},"
        f" longest wait before starting {max(float(r['queued_ms']) for r in rows)/1000:.1f} s",
        flush=True,
    )
    if args.rates_only:
        return
    wrong = total = grown = 0
    big = engine_env(BJN_SM75_LEDGER="1")
    roomy = max(196608, (args.ids + 2 * args.limit + 65536) // 16384 * 16384)
    for n in names:
        alone = Engine(binary, roomy, big, raw / f"control-{n}.stderr")
        same = [alone.together([(n, ids, limit, settings[n])])[n]["ids"] == emitted for ids, limit, emitted in log[n]]
        alone.close()
        total += len(same)
        wrong += same.count(False)
        # Alone, the region grows in place while the request generates.
        grown += sum("region=grown" in l and "origin=" not in l for l in (raw / f"control-{n}.stderr").read_text().splitlines())
        if not all(same):
            print(f"conversation {n}: differs from the same alone in a large pool: {same}", flush=True)
    print(
        f"answers equal to the same conversation alone in a large pool: {total-wrong} of {total}"
        f" (alone, regions grew {grown} times while generating)",
        flush=True,
    )
    turns = sum(int(r["suspensions"]) for r in rows)

    # The same 40,000-ID prompt twice at once, routed by the engine.
    twin = long(sources[0], 77, 40000)
    engine = Engine(binary, 196608, big, raw / "twins.stderr")
    child = engine.child
    for tag in ("t1", "t2"):
        child.stdin.write(f"R {tag} SPEC 48 " + " ".join(map(str, twin)) + "\n")
    child.stdin.flush()
    out = {"t1": [], "t2": []}
    open_ = set(out)
    while open_:
        parts = child.stdout.readline().split()
        if len(parts) != 3 or parts[1] == "ERR":
            raise RuntimeError(" ".join(parts) or "engine terminated")
        if parts[1] == "DONE":
            open_.discard(parts[0][1:])
        else:
            out[parts[0][1:]].append(int(parts[2]))
    engine.close()
    rows = ledger(raw / "twins.stderr")
    reused = sorted(int(r["reused"]) for r in rows)
    waited = reused[0] == 0 and reused[1] >= len(twin) - 64 and len({r["name"] for r in rows}) == 1
    print(
        f"two requests with the same prompt: read {len(twin)-reused[0]} and {len(twin)-reused[1]} IDs,"
        f" conversations {len({r['name'] for r in rows})}, same answer {out['t1'] == out['t2']}",
        flush=True,
    )
    ok = not wrong and turns > 0 and larger > 0 and grown > 0 and waited and out["t1"] == out["t2"]
    print("POOL PRESSURE OK" if ok else "POOL PRESSURE FAILED", flush=True)
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
