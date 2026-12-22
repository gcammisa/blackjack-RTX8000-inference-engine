#!/usr/bin/env python3
"""Bind the two verified lossless Q6 packs to the fixed SM75 model geometry."""

import argparse
import hashlib
import json
from pathlib import Path


def manifest(directory, expected):
    raw = (directory / "manifest.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError(f"{directory}: not the verified Q6 layout")
    data = json.loads(raw)
    if (directory / data["payload_file"]).stat().st_size != data["bytes"]:
        raise ValueError(f"{directory}: truncated payload")
    return data


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("matrix", type=Path)
    parser.add_argument("experts", type=Path)
    parser.add_argument(
        "--manifests",
        nargs=2,
        metavar=("MATRIX_SHA256", "EXPERT_SHA256"),
        required=True,
        help="SHA-256 of the two manifest.json files the index is built for",
    )
    args = parser.parse_args()
    matrix = manifest(args.matrix, args.manifests[0])
    experts = manifest(args.experts, args.manifests[1])
    print("BJN-Q6-1", matrix["bytes"], experts["bytes"])
    for t in matrix["tensors"]:
        dims = (t["shape"] + [1, 1])[:3]
        planes = [(p["offset"], p["bytes"]) for p in t["planes"]]
        if len(planes) == 1:
            planes.append((0, 0))
        print("M", t["tensor"], t["quant"], *dims, *planes[0], *planes[1])
    for l in experts["layers"]:
        print(
            "E",
            l["layer"],
            l["offset"],
            l["expert_stride"],
            l["quant"]["gate"],
            l["quant"]["up"],
            l["quant"]["down"],
            *(p["offset"] for p in l["planes"]),
        )


if __name__ == "__main__":
    main()
