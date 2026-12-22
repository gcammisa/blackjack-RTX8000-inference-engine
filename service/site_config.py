#!/usr/bin/env python3
"""Where one installation keeps what is not in Git: packs, model files, image encoder, private test data.
The defaults are the layout docs/install.md builds; a machine that differs lists its own paths in .build/site.json
(same keys; relative paths are taken from the checkout). Nothing else in the service or in the engine tools
names a machine, a checkout path or a pack directory.
usage: site_config.py KEY     prints the absolute path (KEY also: matrix_pack, expert_pack)"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULTS = dict(
    matrix_dir=".build/packs/matrix",  # matrices.pack + manifest.json (convert/matrix_pack.py)
    expert_dir=".build/packs/experts",  # experts.pack + manifest.json (convert/expert_pack.py)
    index=".build/packs/q6xl.index",  # convert/pack_index.py
    model_dir=".build/models/UD-Q6_K_XL",  # the GGUF shards; the image encoder reads the metadata of shard 1
    projector=".build/models/mmproj-BF16.gguf",
    encoder=".build/vision-encoder/bjn-vision-encode",  # scripts/build-vision-encoder
    draft_vocab="engine/draft-vocab-32768.bin",
    history=".build/private/history.i32",  # optional: token IDs of a long real agentic session, for the benches
    # NemoChonk on bjn-nc: first GGUF part (the engine finds the others) and tokenizer/template files.
    nc_model=".build/models/nemochonk/Maya-M-Heretic/NemoChonk-Nano-95B-A7B-Preview-Maya-M-IQ3_S-00001-of-00002.gguf",
    nc_assets=".build/nc-assets",
    nc_projector=".build/models/nemochonk/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf",
)


def site():
    values = dict(DEFAULTS)
    own = ROOT / ".build/site.json"
    if own.exists():
        given = {k: v for k, v in json.loads(own.read_text()).items() if k != "note"}
        unknown = sorted(set(given) - set(DEFAULTS))
        if unknown or not all(isinstance(v, str) and v for v in given.values()):
            raise ValueError(f"{own}: unknown or empty entries {unknown}")
        values.update(given)
    return values


def packs():
    """Matrix pack, expert pack and index as configured (what a release records)."""
    s = site()
    return (s["matrix_dir"] + "/matrices.pack", s["expert_dir"] + "/experts.pack", s["index"])


def pack_paths():
    return [str(ROOT / p) for p in packs()]


def path(key):
    derived = dict(zip(("matrix_pack", "expert_pack"), packs()))
    return ROOT / (derived[key] if key in derived else site()[key])


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in (*DEFAULTS, "matrix_pack", "expert_pack"):
        sys.exit(__doc__)
    print(path(sys.argv[1]))
