#!/usr/bin/env python3
"""Teacher-forced score of a known token sequence (request SCORE of the engine): after reading the first
CONTEXT IDs, the probability the model gives each of the next COUNT. Two builds run on the same IDs are compared
token by token: the way to judge a change that is not meant to keep the emitted tokens (the format of the KV
cache, for instance). The text is the recorded agentic session when the installation has one (site_config key
`history`), else the tracked text files of this repository, documents first.
usage: score.py OUT CONTEXT COUNT BINARY [BINARY ...]"""

import math
import subprocess
import sys
from pathlib import Path

from common import ROOT, engine_env, history, start
import site_config
from chat_bpe import reference


def corpus(n):
    if site_config.path("history").exists():
        return history()[:n].tolist()
    files = subprocess.check_output(["git", "ls-files", "*.md", "*.py", "*.cu", "*.cuh", "*.hpp", "*.inc"], cwd=ROOT, text=True).split()
    files.sort(key=lambda f: (not f.endswith(".md"), f))
    tok, ids = reference(), []
    for f in files:
        ids += tok.encode(f"\n\n# {f}\n\n" + (ROOT / f).read_text(), disallowed_special=())
        if len(ids) >= n:
            return ids[:n]
    raise SystemExit(f"the repository has {len(ids)} tokens of text: fewer than {n}")


def main():
    out, context, count = ROOT / ".build" / sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    out.mkdir(mode=0o700, exist_ok=True)
    ids = corpus(context + count)
    pool = max(65536, (context + count + 32768) // 16384 * 16384)
    runs = []
    for k, binary in enumerate(sys.argv[4:]):
        child = start(Path(binary).resolve(strict=True), pool, engine_env(), (out / f"engine-{k}.log").open("w"))
        child.stdin.write(f"SCORE {context} " + " ".join(map(str, ids)) + "\nQUIT\n")
        child.stdin.flush()
        rows = []
        for line in child.stdout:
            a = line.split()
            if a[0] == "SCORE":
                rows.append((float(a[1]), int(a[2])))
            elif a[0] == "DONE":
                break
            else:
                raise RuntimeError(line)
        child.wait(300)
        nll = sum(r[0] for r in rows) / len(rows)
        right = sum(r[1] == t for r, t in zip(rows, ids[context:])) / len(rows)
        print(f"{binary}: {len(rows)} tokens after {context}: mean -log p {nll:.4f} (perplexity {math.exp(nll):.3f}), top-1 right {100*right:.2f}%", flush=True)
        runs.append(rows)
    for k, rows in enumerate(runs[1:], 1):
        same = sum(a[1] == b[1] for a, b in zip(runs[0], rows)) / len(rows)
        delta = sum(b[0] - a[0] for a, b in zip(runs[0], rows)) / len(rows)
        spread = (sum((b[0] - a[0] - delta) ** 2 for a, b in zip(runs[0], rows)) / len(rows)) ** 0.5
        print(
            f"build {k} against build 0: same top-1 on {100*same:.2f}% of the tokens, mean -log p {delta:+.4f}"
            f" (standard error {spread/len(rows)**0.5:.4f})",
            flush=True,
        )


if __name__ == "__main__":
    main()
