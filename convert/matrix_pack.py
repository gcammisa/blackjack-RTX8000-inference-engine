#!/usr/bin/env python3
"""CPU-only lossless dense/HC/head companion to the routed expert pack."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct

import numpy as np
from gguf import GGUFReader

LAYOUT = Path(__file__).with_name("matrix-pack-v0.json")
CHUNK = 32768


def schema(reader, spec):
    tensors = {t.name: t for t in reader.tensors}

    def matrix(name, fmt, shape, family):
        t = tensors[name]
        rule = spec["formats"][fmt]
        width = rule["bytes"]
        elements = rule["elements"]
        if (
            t.tensor_type.name != fmt
            or list(t.shape) != shape
            or shape[0] % elements
            or t.n_bytes != shape[0] // elements * shape[1] * width
        ):
            raise ValueError(f"unexpected matrix geometry: {name}")
        positions = []
        for lo, hi in rule["planes"].values():
            if not 0 <= lo < hi <= width:
                raise ValueError(f"invalid plane: {fmt}")
            positions.extend(range(lo, hi))
        if sorted(positions) != list(range(width)):
            raise ValueError(f"non-invertible descriptor: {fmt}")
        return t, rule, family

    for l in range(40):
        p = f"blk.{l}."
        for half in ("hc_attn_", "hc_ffn_"):
            for key, fmt, shape in [
                ("norm", "F32", [8192]),
                ("down", "Q8_0", [8192, 256]),
                ("up", "Q8_0", [256, 8192]),
                ("inject", "Q8_0", [8192, 4]),
            ]:
                if key == "norm":
                    t = tensors[p + half + "norm.weight"]
                    if t.tensor_type.name != "F32" or list(t.shape) != shape or t.n_bytes != 32768:
                        raise ValueError(f"invalid HC norm: {t.name}")
                    yield t, spec["formats"][fmt], "hc"
                else:
                    yield matrix(p + half + key + ".weight", fmt, shape, "hc")
        if l % 4 == 3:
            dims = (("attn_q", 2048, 8192), ("attn_k", 2048, 512), ("attn_v", 2048, 512), ("attn_output", 4096, 2048))
        else:
            dims = (("attn_qkv", 2048, 8192), ("attn_gate", 2048, 4096), ("ssm_out", 4096, 2048))
        for key, k, n in (
            *dims,
            ("ffn_gate_shexp", 2048, 512),
            ("ffn_up_shexp", 2048, 512),
            ("ffn_down_shexp", 512, 2048),
        ):
            yield matrix(p + key + ".weight", "Q8_0", [k, n], "dense")
    t = tensors["output_hc_norm.weight"]
    if t.tensor_type.name != "F32" or list(t.shape) != [8192] or t.n_bytes != 32768:
        raise ValueError("invalid output norm")
    yield t, spec["formats"]["F32"], "hc"
    yield matrix("output_hc_down.weight", "Q8_0", [8192, 256], "hc")
    yield matrix("output_hc_up.weight", "Q8_0", [256, 8192], "hc")
    head = tensors["output.weight"].tensor_type.name
    if head not in ("Q8_0", "Q4_K", "Q5_K", "Q6_K"):
        raise ValueError(f"unsupported head quantization: {head}")
    yield matrix("output.weight", head, [2048, 248320], "head")


def q6_schema(readers, spec):
    # A tensor that a later file also holds is read from the later one: a single-file model that carries its own
    # n-gram table can be packed with the table of another file.
    later = [{t.name for t in reader.tensors} for _, reader in readers]
    seen = set()
    for i, (path, reader) in enumerate(readers):
        for t in reader.tensors:
            if any(t.name in names for names in later[i + 1 :]):
                continue
            if t.name in seen:
                raise ValueError(f"duplicate tensor: {t.name}")
            seen.add(t.name)
            names = t.name.split(".")
            if (
                len(names) == 4
                and names[0] == "blk"
                and int(names[1]) < 40
                and names[2] in ("ffn_gate_exps", "ffn_up_exps", "ffn_down_exps")
            ):
                continue  # verified independently in experts.pack
            fmt = t.tensor_type.name
            rule = spec["formats"][fmt]
            width = rule["bytes"]
            elements = rule["elements"]
            blocks = int(t.n_elements) // elements
            fields = [i for lo, hi in rule["planes"].values() for i in range(lo, hi)]
            if sorted(fields) != list(range(width)) or int(t.shape[0]) % elements or blocks * width != t.n_bytes:
                raise ValueError(f"invalid layout or shape: {t.name}")
            family = (
                "nextn"
                if t.name.startswith("blk.40.")
                else (
                    "embedding"
                    if "token_embd" in t.name
                    else "head" if t.name == "output.weight" else "hc" if "hc_" in t.name else "trunk"
                )
            )
            yield path, t, rule, family
    if len(seen) != 912 or "per_layer_token_embd.weight" not in seen:
        raise ValueError("incomplete Q6 tensor inventory")


def segments(packed, src, t, rec, width, count):
    original = hashlib.sha256()
    rebuilt = hashlib.sha256()
    for i in range(0, count, CHUNK):
        n = min(CHUNK, count - i)
        src.seek(int(t.data_offset) + i * width)
        raw = src.read(n * width)
        if len(raw) != n * width:
            raise OSError(f"short read: {t.name}")
        original.update(raw)
        rows = np.frombuffer(raw, dtype="u1").reshape(n, width)
        for plane in rec["planes"]:
            lo, hi = plane["range"]
            packed.seek(plane["offset"] + i * (hi - lo))
            data = rows[:, lo:hi].tobytes()
            if packed.write(data) != len(data):
                raise OSError("short write")
    for i in range(0, count, CHUNK):
        n = min(CHUNK, count - i)
        rows = np.empty((n, width), dtype="u1")
        for plane in rec["planes"]:
            lo, hi = plane["range"]
            packed.seek(plane["offset"] + i * (hi - lo))
            data = packed.read(n * (hi - lo))
            if len(data) != n * (hi - lo):
                raise OSError("short read from pack")
            rows[:, lo:hi] = np.frombuffer(data, dtype="u1").reshape(n, hi - lo)
        rebuilt.update(rows)
    if original.digest() != rebuilt.digest():
        raise ValueError(f"round-trip mismatch: {t.name}")
    rec["gguf_tensor_sha256"] = original.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("gguf", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--q6-shard2",
        type=Path,
        help="pack every non-routed tensor of the Q6 checkpoint: this is its second file, with the n-gram table",
    )
    p.add_argument("--layout", type=Path, default=LAYOUT)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    raw = a.layout.read_bytes()
    spec = json.loads(raw)
    align = spec["alignment"]
    offset = align
    if type(align) is not int or align < 64 or align & (align - 1):
        p.error("invalid alignment")
    reader = GGUFReader(a.gguf, "r")
    jobs = []
    totals = {}
    if a.q6_shard2:
        shard2 = GGUFReader(a.q6_shard2, "r")
        source = q6_schema(((a.gguf, reader), (a.q6_shard2, shard2)), spec)
    else:
        source = ((a.gguf, t, rule, family) for t, rule, family in schema(reader, spec))
    for path, t, rule, family in source:
        width = rule["bytes"]
        count = int(t.n_bytes) // width
        planes = []
        for name, (lo, hi) in rule["planes"].items():
            offset = (offset + align - 1) & -align
            size = count * (hi - lo)
            planes.append(dict(name=name, offset=offset, bytes=size, range=[lo, hi]))
            offset += size
        rec = dict(tensor=t.name, shape=list(map(int, t.shape)), quant=t.tensor_type.name, family=family, planes=planes)
        jobs.append((path, t, rec, width, count))
        totals[family] = totals.get(family, 0) + int(t.n_bytes)
    print(f"{len(jobs)} tensors; {offset} bytes; payload {totals}", flush=True)
    if a.dry_run:
        return
    a.output.mkdir()
    layout_sha = hashlib.sha256(raw).hexdigest()
    whole = hashlib.sha256()
    with (a.output / "matrices.pack").open("x+b", buffering=0) as packed:
        header = struct.pack("<8sII32s", b"BJNMAT0\0", 0, align, bytes.fromhex(layout_sha)).ljust(align, b"\0")
        if packed.write(header) != len(header):
            raise OSError("short header write")
        for path, t, rec, width, count in jobs:
            with path.open("rb", buffering=0) as src:
                segments(packed, src, t, rec, width, count)
        packed.flush()
        os.fsync(packed.fileno())
        packed.seek(0)
        for data in iter(lambda: packed.read(8 << 20), b""):
            whole.update(data)
        if packed.tell() != offset:
            raise ValueError("invalid pack extent")
    manifest = dict(
        layout=spec["layout"],
        descriptor_sha256=layout_sha,
        alignment=align,
        bytes=offset,
        pack_sha256=whole.hexdigest(),
        payload_file="matrices.pack",
        families=totals,
        tensors=[x[2] for x in jobs],
    )
    tmp = a.output / "manifest.partial.json"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.rename(a.output / "manifest.json")
    print(f"{len(jobs)}/{len(jobs)} tensor hashes agree; SHA-256 {whole.hexdigest()}")


if __name__ == "__main__":
    main()
