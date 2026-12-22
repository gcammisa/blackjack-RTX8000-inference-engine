#!/usr/bin/env python3
"""Read GGUF metadata and tensor descriptors from the start of a file (no weights, no dependencies).
Used to check that another checkpoint has the tensor names, shapes and types this engine expects."""

import json
import struct
import sys

TYPES = {
    0: "F32",
    1: "F16",
    2: "Q4_0",
    3: "Q4_1",
    6: "Q5_0",
    7: "Q5_1",
    8: "Q8_0",
    9: "Q8_1",
    10: "Q2_K",
    11: "Q3_K",
    12: "Q4_K",
    13: "Q5_K",
    14: "Q6_K",
    15: "Q8_K",
    16: "IQ2_XXS",
    17: "IQ2_XS",
    18: "IQ3_XXS",
    19: "IQ1_S",
    20: "IQ4_NL",
    21: "IQ3_S",
    22: "IQ2_S",
    23: "IQ4_XS",
    24: "I8",
    25: "I16",
    26: "I32",
    27: "I64",
    28: "F64",
    29: "IQ1_M",
    30: "BF16",
}
SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def header(path):
    data = memoryview(open(path, "rb").read(96 << 20))
    at = 0

    def take(fmt):
        nonlocal at
        value = struct.unpack_from(fmt, data, at)[0]
        at += struct.calcsize(fmt)
        return value

    def text():
        nonlocal at
        n = take("<Q")
        value = bytes(data[at : at + n]).decode("utf-8", "replace")
        at += n
        return value

    def value(kind):
        nonlocal at
        if kind in SCALAR:
            return take(SCALAR[kind])
        if kind == 8:
            return text()
        if kind == 9:
            inner, count = take("<I"), take("<Q")
            if inner in SCALAR:  # keep only the length of long numeric arrays
                size = struct.calcsize(SCALAR[inner])
                first = [struct.unpack_from(SCALAR[inner], data, at + i * size)[0] for i in range(min(count, 16))]
                at += count * size
                return first if count <= 16 else {"array": count, "first": first}
            items = [value(inner) for _ in range(count)]
            return items if count <= 16 else {"array": count}
        raise ValueError(f"unknown GGUF value type {kind}")

    if bytes(data[:4]) != b"GGUF":
        raise ValueError("not a GGUF file")
    at = 4
    version, tensors, pairs = take("<I"), take("<Q"), take("<Q")
    meta = {}
    for _ in range(pairs):
        key = text()
        meta[key] = value(take("<I"))
    infos = {}
    for _ in range(tensors):
        name = text()
        dims = [take("<Q") for _ in range(take("<I"))]
        kind, offset = take("<I"), take("<Q")
        infos[name] = dict(shape=dims, type=TYPES.get(kind, str(kind)), offset=offset)
    return dict(version=version, header_bytes=at, meta=meta, tensors=infos)


if __name__ == "__main__":
    json.dump([header(p) for p in sys.argv[1:]], sys.stdout)
