#!/usr/bin/env python3
"""Fetch the chat template and tokenizer files of the official model release, pinned by size and SHA-256,
into .build/chat-template. No model weights, no remote code loaders, no login.
"""

import hashlib
from pathlib import Path
import shutil
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
REV = "849378c8db0d4537b7c6731738147378729d8920"
BASE = "https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/" + REV + "/"
ASSETS = ROOT / ".build/chat-template" / REV
FILES = {
    "encoding_qwen4.py": (
        BASE + "encoding_qwen4.py",
        32745,
        "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7",
    ),
    "tokenization_qwen4.py": (
        BASE + "tokenization_qwen4.py",
        14766,
        "ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
    ),
    "tokenizer_config.json": (
        BASE + "tokenizer_config.json",
        7334,
        "905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    ),
    "tiktoken.model": (
        BASE + "tiktoken.model",
        4827458,
        "0962a705e31bbe4a227efd28017240ad97378a5aeb16ea0fa0b818048dda7315",
    ),
}


def main():
    if shutil.disk_usage(ROOT).free < 2**30:
        raise SystemExit("needs 1 GiB of free disk")
    ASSETS.mkdir(parents=True, exist_ok=True)
    for name, (url, n, expected) in FILES.items():
        path = ASSETS / name
        if path.exists():
            b = path.read_bytes()
        else:
            with urllib.request.urlopen(url, timeout=25) as r:
                b = r.read(n + 1)
        if len(b) != n or hashlib.sha256(b).hexdigest() != expected:
            raise ValueError("size/hash mismatch: " + name)
        if not path.exists():
            with path.open("xb") as f:
                f.write(b)
    print("Verified", len(FILES), "tokenizer-only assets,", sum(v[1] for v in FILES.values()), "bytes (no weights).")


if __name__ == "__main__":
    main()
