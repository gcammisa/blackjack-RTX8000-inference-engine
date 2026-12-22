#!/usr/bin/env python3
"""Mixed load on one engine: checked conversations whose every answer must equal a solo replay, while other
conversations are cancelled, dropped, parked, saved, evicted and fail on purpose around them."""

import argparse
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import time

from common import ROOT, engine_env, prompt, start


class Engine:
    def __init__(self, binary, context, env, stderr):
        self.err = stderr.open("x")
        self.child = start(binary, context, env, self.err)

    def send(self, line):
        self.child.stdin.write(line + "\n")
        self.child.stdin.flush()

    def line(self):
        text = self.child.stdout.readline()
        if not text:
            raise RuntimeError(f"engine terminated (exit {self.child.poll()})")
        return text.split()

    def memory(self):
        rss = next(
            int(l.split()[1])
            for l in Path(f"/proc/{self.child.pid}/status").read_text().splitlines()
            if l.startswith("VmRSS")
        )
        vram = int(
            subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True
            )
        )
        return rss // 1024, vram

    def stop(self, sig=None):
        if sig is None:
            self.send("QUIT")
        else:
            self.child.send_signal(sig)
        code = self.child.wait(timeout=600)
        self.err.close()
        return code


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("id")
    parser.add_argument("binary", type=Path)
    parser.add_argument("--context", type=int, default=131072)
    parser.add_argument("--rounds", type=int, default=60)
    parser.add_argument("--seed", type=int, default=117)
    args = parser.parse_args()
    raw = ROOT / ".build" / args.id
    raw.mkdir()
    rng = random.Random(args.seed)
    base_env = engine_env(BJN_SM75_LEDGER="1")
    # Small limits on purpose: three lanes for more conversations, 1.5 GB of host memory, disk after 8 idle seconds.
    env = dict(
        base_env,
        BJN_SM75_LANES="3",
        BJN_SM75_HOST_GB="1.5",
        BJN_SM75_SPILL_SECONDS="8",
        BJN_SM75_SAVE_ON_EXIT="1",
        BJN_SM75_SESSION_DIR=str(raw / "sessions"),
        BJN_SM75_TEST_FAIL="boom",
    )
    binary = args.binary.resolve(strict=True)
    p1 = prompt("prompts.json", "p1-2048")
    p2 = prompt("prompts.json", "p2-2048")
    pool = p1[32:-96] + p2[32:-96]

    def text(n, shift):
        return p1[:32] + [pool[(shift + i) % len(pool)] for i in range(n - 128)] + p1[-96:]

    checked = {f"k{i}": text(n, 300 * i) for i, n in enumerate((3000, 9000, 20000, 30000))}
    chaos = {f"x{i}": text(n, 200 + 500 * i) for i, n in enumerate((2500, 14000, 26000))}
    state = {**checked, **chaos}
    log = {name: [] for name in checked}
    counts = dict(requests=0, cancelled=0, errors=0, dropped=0, parked=0, saved=0, failed_on_purpose=0, tokens=0)
    engine = Engine(binary, args.context, env, raw / "main.stderr")
    marks = [engine.memory()]

    def admin(line, allow_error=False):
        engine.send(line)
        while True:
            parts = engine.line()
            if parts[0] == "ERR":
                if not allow_error:
                    raise RuntimeError(f'{line}: {" ".join(parts)}')
                return False
            if parts[0] == "DONE":
                return True

    def together(requests, cancel=None, cancel_after=0):
        for name, ids, limit in requests:
            engine.send(f"S {name} SPEC {limit} " + " ".join(map(str, ids)))
        out = {name: [] for name, _, _ in requests}
        status = {}
        pending = set(out)
        admin_pending = 0
        while pending or admin_pending:
            parts = engine.line()
            if parts[0].startswith("@"):
                name = parts[0][1:]
                if parts[1] == "TOKEN":
                    out[name].append(int(parts[2]))
                    counts["tokens"] += 1
                    if name == cancel and len(out[name]) == cancel_after:
                        engine.send(f"CANCEL {name}")
                        admin_pending += 1
                        cancel = None
                elif parts[1] in ("DONE", "ERR"):
                    status[name] = parts[1]
                    pending.discard(name)
                else:
                    raise RuntimeError(f"unexpected {parts}")
            elif parts[0] == "DONE":
                admin_pending -= 1
            else:
                raise RuntimeError(f"unexpected {parts}")
        return out, status

    start = time.monotonic()
    for round_ in range(args.rounds):
        names = rng.sample(sorted(checked), rng.randint(1, 2)) + rng.sample(sorted(chaos), rng.randint(0, 2))
        rng.shuffle(names)
        requests = [(n, state[n], rng.randint(8, 72)) for n in names]
        victims = [n for n in names if n in chaos]
        cancel = rng.choice(victims) if victims and rng.random() < 0.6 else None
        out, status = together(requests, cancel, rng.randint(1, 6))
        counts["requests"] += len(requests)
        counts["cancelled"] += cancel is not None
        for name, ids, limit in requests:
            if status[name] != "DONE":
                raise RuntimeError(f"{name}: {status[name]}")
            if name in checked:
                if len(out[name]) != limit and out[name][-1] not in (248044, 248046):
                    raise RuntimeError(f"{name}: short answer without cancel")
                log[name].append((ids, limit, out[name]))
            state[name] = ids + out[name] + [pool[(round_ * 97 + i) % len(pool)] for i in range(rng.randint(20, 140))]
        action = rng.random()
        if action < 0.15:
            n = rng.choice(sorted(chaos))
            admin(f"DROP {n}")
            counts["dropped"] += 1
        elif action < 0.35:
            n = rng.choice(sorted(state))
            counts["parked"] += admin(f"PARK {n}", allow_error=True)
        elif action < 0.50:
            n = rng.choice(sorted(state))
            counts["saved"] += admin(f"SPILL {n}", allow_error=True)
        elif action < 0.58:
            # A request made to fail inside the engine while a checked conversation runs.
            n = rng.choice(sorted(checked))
            limit = rng.randint(8, 40)
            out, status = together([("boom", state["x0"][:600], 8), (n, state[n], limit)])
            if status["boom"] != "ERR" or status[n] != "DONE":
                raise RuntimeError(f"failure injection: {status}")
            log[n].append((state[n], limit, out[n]))
            state[n] = state[n] + out[n] + pool[:40]
            counts["failed_on_purpose"] += 1
            counts["requests"] += 2
        elif action < 0.66:
            # Malformed requests are refused with one ERR line each and change nothing.
            for bad in (
                "S k0 SPEC 8 1 2 notanumber",
                "S k0 SPEC 0 1 2",
                "S bad/name SPEC 8 1 2",
                "S k0 SPEC 8 999999999",
                "PARK nobody",
                "nonsense",
            ):
                engine.send(bad)
                if "ERR" not in engine.line():
                    raise RuntimeError(f"not refused: {bad}")
                counts["errors"] += 1
        elif action < 0.72:
            time.sleep(9)  # long enough for idle conversations to go to disk
        if round_ % 10 == 9:
            marks.append(engine.memory())
    elapsed = time.monotonic() - start
    admin("SESSIONS")
    marks.append(engine.memory())
    code = engine.stop(signal.SIGTERM)  # orderly stop on a signal: conversations must reach the disk
    files = sorted(p.name for p in (raw / "sessions").glob("*.bjs"))
    print(json.dumps(dict(counts, seconds=round(elapsed, 1), exit=code, files_after_stop=files)), flush=True)
    print("memory (host RSS MiB, VRAM MiB) at start, every 10 rounds, end:", marks, flush=True)
    errlog = (raw / "main.stderr").read_text()
    print(
        "engine log: failed requests",
        errlog.count("request failed"),
        "| forgotten for host cap",
        errlog.count("forgotten host_cap"),
        "| saved",
        errlog.count(" saved=1"),
        "| restored from disk",
        errlog.count("origin=disk"),
        "| loaded from host",
        errlog.count("region=loaded"),
        "| last line:",
        errlog.strip().splitlines()[-1][:120],
        flush=True,
    )
    # Restart on the saved files: a checked conversation continues from disk.
    engine = Engine(binary, args.context, dict(env, BJN_SM75_SPILL_SECONDS="3600"), raw / "restart.stderr")
    n = "k2"
    limit = 24
    out, status = together([(n, state[n], limit)])
    log[n].append((state[n], limit, out[n]))
    restored = "origin=disk" in (raw / "restart.stderr").read_text() if engine.stop() == 0 else None
    print(f"after restart: {n} answered, restored from disk: {restored}", flush=True)
    total = wrong = 0
    for name, rows in log.items():
        alone = Engine(binary, args.context, base_env, raw / f"control-{name}.stderr")
        for ids, limit, emitted in rows:
            alone.send(f"S {name} SPEC {limit} " + " ".join(map(str, ids)))
            got = []
            while True:
                parts = alone.line()
                if parts[1] == "DONE":
                    break
                got.append(int(parts[2]))
            total += 1
            wrong += got != emitted
        alone.stop()
        print(f"checked conversation {name}: {len(rows)} requests replayed alone", flush=True)
    print(f"answers of checked conversations equal to a solo replay: {total-wrong} of {total}", flush=True)


if __name__ == "__main__":
    main()
