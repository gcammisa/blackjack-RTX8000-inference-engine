#!/usr/bin/env python3
"""Prototype routed-expert GGUF re-layout; verify the written bytes before publishing a manifest."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import struct

import numpy as np
from gguf import GGUFReader

LAYOUT = Path(__file__).with_name("expert-pack-v0.json")
PROJECTIONS = ("gate", "up", "down")
BLOCKS = 4096
EXPERTS = 256
LAYERS = 40


def describe(layout, kinds):
    align = layout["alignment"]
    if type(align) is not int or align < 16 or align & (align - 1):
        raise ValueError("invalid plane alignment")
    fields = layout["blocks"]
    widths = {p: fields[kinds[p]]["bytes"] for p in PROJECTIONS}
    used = {p: [] for p in PROJECTIONS}
    offset = 0
    planes = []
    names = set()
    for plane in layout["planes"]:
        ps = plane["projections"]
        if not ps or plane["name"] in names:
            raise ValueError("empty or duplicate plane")
        names.add(plane["name"])
        ranges = []
        for p in ps:
            lo, hi = fields[kinds[p]][plane["field"]]
            if not 0 <= lo < hi <= widths[p]:
                raise ValueError("invalid field extent")
            ranges.append((p, lo, hi))
            used[p].extend(range(lo, hi))
        offset = (offset + align - 1) & -align
        row_bytes = sum(hi - lo for _, lo, hi in ranges)
        planes.append(
            dict(name=plane["name"], offset=offset, row_bytes=row_bytes, bytes=row_bytes * BLOCKS, ranges=ranges)
        )
        offset += row_bytes * BLOCKS
    for p in PROJECTIONS:
        if sorted(used[p]) != list(range(widths[p])):
            raise ValueError(f"descriptor is not lossless for {p}")
    return planes, (offset + align - 1) & -align, widths


def encode(raw, planes, stride):
    result = np.zeros(stride, dtype=np.uint8)
    for plane in planes:
        start, count = plane["offset"], plane["bytes"]
        dst = result[start : start + count].reshape(BLOCKS, plane["row_bytes"])
        col = 0
        for p, lo, hi in plane["ranges"]:
            dst[:, col : col + hi - lo] = raw[p][:, lo:hi]
            col += hi - lo
    return result


def decode(record, planes, widths):
    out = {p: np.empty((BLOCKS, w), dtype=np.uint8) for p, w in widths.items()}
    image = np.frombuffer(record, dtype=np.uint8)
    for plane in planes:
        start, count = plane["offset"], plane["bytes"]
        src = image[start : start + count].reshape(BLOCKS, plane["row_bytes"])
        col = 0
        for p, lo, hi in plane["ranges"]:
            out[p][:, lo:hi] = src[:, col : col + hi - lo]
            col += hi - lo
    return out


def schema(reader, layout):
    tensors = {t.name: t for t in reader.tensors}
    for l in range(LAYERS):
        group = {p: tensors[f"blk.{l}.ffn_{p}_exps.weight"] for p in PROJECTIONS}
        kinds = {p: t.tensor_type.name for p, t in group.items()}
        if any(k not in ("Q4_K", "Q5_K", "Q6_K") for k in kinds.values()):
            raise ValueError(f"unsupported expert type tuple at layer {l}: {kinds}")
        planes, stride, widths = describe(layout, kinds)
        for p, t in group.items():
            want = [512, 2048, EXPERTS] if p == "down" else [2048, 512, EXPERTS]
            if t.tensor_type.name != kinds[p] or list(t.shape) != want or t.n_bytes != EXPERTS * BLOCKS * widths[p]:
                raise ValueError(f"wrong shape/type/bytes: {t.name}")
        yield l, group, kinds, planes, stride, widths


def convert(shard, out, descriptor, dry):
    spec = descriptor.read_bytes()
    layout = json.loads(spec)
    reader = GGUFReader(shard, "r")
    plans = list(schema(reader, layout))
    align = layout["alignment"]
    size = align + sum(stride * EXPERTS for _, _, _, _, stride, _ in plans)
    if dry:
        print(f"{len(plans)} layers, {len(plans)*EXPERTS} experts, {size} bytes incl. header")
        return
    # New directory only; never operating on input files or overwriting a run.
    out.mkdir()
    manifest = dict(
        layout=layout["layout"],
        descriptor_sha256=hashlib.sha256(spec).hexdigest(),
        alignment=align,
        block_elements=256,
        blocks_per_projection=BLOCKS,
        experts_per_layer=EXPERTS,
        payload_file="experts.pack",
        bytes=size,
        layers=[],
    )
    whole = hashlib.sha256()
    header = struct.pack("<8sII32s", b"BJNXPK0\0", 0, align, bytes.fromhex(manifest["descriptor_sha256"])).ljust(
        align, b"\0"
    )
    if len(header) != align:
        raise ValueError("alignment smaller than header")
    with shard.open("rb", buffering=0) as source, (out / "experts.pack").open("x+b", buffering=0) as pack:
        pack.write(header)
        offset = align
        for l, group, kinds, planes, stride, widths in plans:
            digests = {p: hashlib.sha256() for p in PROJECTIONS}
            reconstructed = {p: hashlib.sha256() for p in PROJECTIONS}
            for e in range(EXPERTS):
                raw = {}
                for p, t in group.items():
                    count = BLOCKS * widths[p]
                    source.seek(t.data_offset + e * count)
                    data = source.read(count)
                    if len(data) != count:
                        raise ValueError(f"short read: {t.name} expert {e}")
                    digests[p].update(data)
                    raw[p] = np.frombuffer(data, dtype=np.uint8).reshape(BLOCKS, widths[p])
                data = encode(raw, planes, stride)
                if pack.write(data) != stride:
                    raise OSError("short write")
            pack.seek(offset)
            for _ in range(EXPERTS):
                record = pack.read(stride)
                if len(record) != stride:
                    raise ValueError("truncated pack")
                for p, data in decode(record, planes, widths).items():
                    reconstructed[p].update(data)
            sums = {group[p].name: digests[p].hexdigest() for p in PROJECTIONS}
            if any(digests[p].digest() != reconstructed[p].digest() for p in PROJECTIONS):
                raise ValueError(f"round trip failed at layer {l}")
            manifest["layers"].append(
                dict(layer=l, offset=offset, expert_stride=stride, planes=planes, quant=kinds, gguf_tensor_sha256=sums)
            )
            offset += stride * EXPERTS
            print(f"layer {l}: 3/3 tensor hashes agree", flush=True)
        pack.flush()
        os.fsync(pack.fileno())
        pack.seek(0)
        for chunk in iter(lambda: pack.read(8 << 20), b""):
            whole.update(chunk)
        if pack.tell() != size:
            raise ValueError("unexpected pack length")
    manifest["pack_sha256"] = whole.hexdigest()
    with (out / "manifest.json").open("x") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shard", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--layout", type=Path, default=LAYOUT)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    convert(a.shard, a.output, a.layout, a.dry_run)


if __name__ == "__main__":
    main()
