#!/usr/bin/env python3
"""Build the Maya-M-Heretic NemoChonk shards: graft the tensors modified by
synthetic0x/NemoChonk-Nano-95B-A7B-Heretic onto the Maya-M quantization.

Inputs: the first Maya-M GGUF shard and a GGUF holding the Heretic tensors. Every tensor
present in both with the same name and shape is compared; when the Heretic values differ
they are re-quantized to the type Maya-M uses for that tensor (Q8_0 for the residual
writers, F32 for qscale_weight) and written over the bytes of an in-place copy of the
Maya-M shard. Everything else stays byte-identical to Maya-M. Pass the second Heretic
shard too if the tensors live there.

usage: heretic_graft.py MAYA_SHARD HERETIC_SHARD [HERETIC_SHARD...] OUT_SHARD [--check]
Needs numpy and the `gguf` Python module of llama.cpp:
  scripts/build-vision-encoder --fetch-only
  PYTHONPATH=third_party/llama.cpp/gguf-py .build/venv/bin/python tools/heretic_graft.py ...
"""
import argparse
import sys
from pathlib import Path

import numpy as np
from gguf import GGUFReader, GGMLQuantizationType
from gguf.quants import dequantize, quantize


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("maya", help="first Maya-M GGUF shard")
    ap.add_argument("heretic", nargs="+", help="Heretic GGUF shard(s)")
    ap.add_argument("out", help="output copy of the Maya-M shard")
    ap.add_argument("--check", action="store_true", help="report changes, write nothing")
    args = ap.parse_args()

    maya = GGUFReader(args.maya)
    hmap = {}
    for part in args.heretic:
        for t in GGUFReader(part).tensors:
            hmap[t.name] = t
    blob = bytearray(Path(args.maya).read_bytes())

    updated, skipped = [], []
    for t in maya.tensors:
        ht = hmap.get(t.name)
        if ht is None:
            continue
        if tuple(ht.shape) != tuple(t.shape):
            skipped.append(t.name)
            continue
        if t.tensor_type == GGMLQuantizationType.Q8_0:
            src = dequantize(ht.data, ht.tensor_type)
            enc = quantize(src, GGMLQuantizationType.Q8_0).tobytes()
        elif t.tensor_type == GGMLQuantizationType.F32:
            enc = dequantize(ht.data, ht.tensor_type).astype(np.float32).tobytes()
        else:
            skipped.append(t.name)
            continue
        if len(enc) != int(t.n_bytes):
            skipped.append(t.name)
            continue
        pos = int(t.data_offset)
        if bytes(blob[pos : pos + len(enc)]) != enc:
            blob[pos : pos + len(enc)] = enc
            updated.append(t.name)

    print(f"{len(updated)} tensors updated" + (" (check only)" if args.check else ""))
    for name in updated[:20]:
        print("  " + name)
    if skipped:
        print(f"{len(skipped)} tensors skipped (shape or type unsupported)")
    if not args.check:
        Path(args.out).write_bytes(blob)
    return 0


if __name__ == "__main__":
    sys.exit(main())
