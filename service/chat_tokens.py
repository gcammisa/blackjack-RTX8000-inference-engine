#!/usr/bin/env python3
"""The chat template of the model: the official Qwen4 encoder, a file pinned by hash that service/chat_assets.py
fetches. It turns messages and tool declarations into text segments; chat_bpe.py turns those into token IDs.
"""

import hashlib
import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
from chat_assets import ASSETS, FILES


def sha(path):
    with path.open("rb") as s:
        return hashlib.file_digest(s, "sha256").hexdigest()


def renderer():
    path = ASSETS / "encoding_qwen4.py"
    if sha(path) != FILES[path.name][2]:
        raise ValueError("unexpected renderer SHA")
    spec = importlib.util.spec_from_file_location("blackjack_pinned_qwen4_encoder", path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = m
    spec.loader.exec_module(m)
    return m.Qwen4ChatEncoder(None)  # segment construction needs no tokenizer
