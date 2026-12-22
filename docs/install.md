# Building and installing Blackjack

*[Italiano](install.it.md)*

Everything runs from the root of the checkout. Downloads and builds go to `.build/` and `third_party/`, which Git
ignores.

When all of this is done, how to *run* the service — start, stop, smoke test, update, roll back — is in
[usage.md](usage.md).

## Requirements

| | |
|---|---|
| GPU | Quadro RTX 8000, 48 GB (Turing). The engines are compiled for `sm_75` only and sized for 48 GB; no other process may be on the card while a service runs. |
| Driver and CUDA | A recent NVIDIA driver and the CUDA toolkit with `nvcc` and cuBLAS (tested: driver 580, CUDA 13.1). |
| CPU | x86-64 with AVX2 (the engines are built with `-march=haswell`). |
| RAM | Qwen4: 55 GB free at start (the 21.8 GB n-gram table lives in RAM). NemoChonk: embedding (~0.8 GB), mapped host KV pool (~6.5 GB at a 2M pool) and host session cache (up to 96 GB by default when active). |
| Disk | Qwen4: ~105 GB for the GGUF files and packs. NemoChonk: ~46 GB for the two GGUF shards and the BF16 projector. The service also wants 50 GB free at start. |
| Software | Linux with systemd, cmake ≥ 3.24, ninja, g++ with C++17, Python 3.12 or 3.13 with `venv`, git, curl. |

If `nvcc` is not in `/usr/local/cuda/bin`, pass its location: `-DCMAKE_CUDA_COMPILER=…` for the engines,
`CUDACXX=…` for the image encoder.

## Python environment

```sh
git clone REPOSITORY-URL blackjack && cd blackjack
python3 scripts/setup                              # .build/venv with the pinned packages
.build/venv/bin/python service/chat_assets.py      # official chat template and tokenizer, pinned by hash
.build/venv/bin/python -m unittest discover -s service/tests      # service tests, no GPU
```

`scripts/setup` builds a private venv under `.build/` from `service/requirements.txt` (Python 3.12 or 3.13). The
gateway has its own environment: `gateway/scripts/setup`.

## Qwen4 (`bjn-sm75`)

### Model files

```sh
scripts/fetch-model
```

This downloads (~53 GB, resumable) and verifies the three files of
`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`, tier `UD-Q6_K_XL`, revision
`adc42b50ad912f36717a5c8836bd1922a18caac7`:

| File | Bytes | SHA-256 |
|---|---:|---|
| `…-UD-Q6_K_XL-00001-of-00002.gguf` | 30,450,999,392 | `220d5281bcbc33e5efdd568163f38e7e36bae3bbd2cc59803ddc5b35bdef3f66` |
| `…-UD-Q6_K_XL-00002-of-00002.gguf` (n-gram table) | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| `mmproj-BF16.gguf` (image projector) | 902,822,144 | `db3ccef727493272bd338ca87a3e186caaf5fe442118de1c561f7e07ac15a70e` |

Another GGUF works only with the same architecture and tensor types: 912 tensors with the same names and shapes,
experts in Q5_K or Q6_K, a Q8_0 head. `convert/gguf_header.py FILE.gguf` prints names, shapes and types from the
header alone, to compare before converting.

### Packs

```sh
scripts/convert-model
```

The engine does not read GGUF. It reads two packs and an index (see [engine.md](engine.md)). Conversion does not
requantize: it moves the quantized bytes into another order and checks every tensor it wrote against the GGUF by
hash. CPU only, about five minutes per pack. With the files above the result is:

| File | SHA-256 |
|---|---|
| `.build/packs/matrix/manifest.json` | `8875f8ab22d4fd99dd4fd9c7da4017c62f7a2b856e2a64d81680e6f6892b754c` |
| `.build/packs/experts/manifest.json` | `b7cb2e47de8966a4d75746220545f67c52bc97e28d430a1321a86104aa625450` |
| `.build/packs/q6xl.index` | `3a9d699bcf1b4a164aea6e32aa272aac90818b60719012b100bf30c6908193d5` |

Keep the GGUF files: the service reads the metadata of the first shard for the image encoder.

**Other paths.** These are the defaults in `service/site_config.py`. To keep models or packs elsewhere, write
`.build/site.json` with the keys to change, for example
`{"matrix_dir": "/data/packs/matrix", "expert_dir": "/data/packs/experts", "index": "/data/packs/q6xl.index"}`.
`python3 service/site_config.py KEY` prints the path in use.

### Engine and image encoder

```sh
cmake -S engine -B .build/build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
cmake --build .build/build --parallel 2
scripts/build-vision-encoder
```

`bjn-sm75` is one source file with its headers, against the CUDA toolkit and cuBLAS. `scripts/build-vision-encoder`
fetches llama.cpp at a pinned commit into `third_party/` and builds `bjn-vision-encode` in `.build/vision-encoder/`:
a small process on llama.cpp's `mtmd` library that turns an image into projector rows. The engine does not depend on
it; the service does, and the release pins it.

To try the engine by hand, on a free card:

```sh
site() { python3 service/site_config.py "$1"; }
BJN_SM75_DRAFT_VOCAB=$(site draft_vocab) \
  .build/build/bjn-sm75 $(site matrix_pack) $(site expert_pack) $(site index) 65536
# after "READY":   SPEC 32 248045 8678 198     →  "TOKEN id" lines, then "DONE n";   QUIT to leave
```

The first start takes about 90 s while the packs enter the disk cache; later ones about 10 s.

### Optional: NVIDIA P0 profile

Under CUDA load the driver keeps the card in power state P2 (reduced memory frequency), costing 3–4%. A driver
profile keeps it in P0 for the engine process. File `~/.nv/nvidia-application-profiles-rc.d/bjn-sm75` of the user
that runs the service:

```json
{
  "rules": [{"pattern": {"feature": "procname", "matches": "bjn-sm75"}, "profile": "bjn-sm75-p0"}],
  "profiles": [{"name": "bjn-sm75-p0", "settings": [{"key": "0x166c5e", "value": 0}]}]
}
```

The image encoder needs the same file under `bjn-vision-encode`, or the card stays in P2 while it runs. Put the
profile in `$HOME/.nv`: a systemd unit must set `HOME` (`Environment=HOME=/root` for a root service). Check under load
with `nvidia-smi --query-gpu=pstate,clocks.mem --format=csv`: `P0` and the full memory clock.

## NemoChonk (`bjn-nc`)

NemoChonk needs no conversion step: `bjn-nc` reads the Maya-M GGUF shards directly. It needs three inputs:

- the **Maya-M-Heretic** two-shard GGUF at the `nc_model` path (first shard) — see below;
- the v15 `tekken.json` in `nc_assets` (from the Mistral NemoChonk release);
- the [Maya BF16 projector](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF) at
  `nc_projector`.

Filenames are the defaults in `service/site_config.py`; change them in `.build/site.json`.

### Building the Maya-M-Heretic shards

The served weights are Project Maya's **Maya-M** quantization (IQ3_S experts, Q8_0 trunk, MTP included) with the
modified tensors of [`synthetic0x/NemoChonk-Nano-95B-A7B-Heretic`](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic)
grafted onto it. Heretic changes 73 tensors — 53 residual writers in blocks 11–31 and 20 `qscale_weight` — and reuses
everything else from Maya-M. `tools/heretic_graft.py` does the graft:

```sh
scripts/build-vision-encoder --fetch-only       # fetches llama.cpp (its gguf module)
export PYTHONPATH=$PWD/third_party/llama.cpp/gguf-py

# Maya-M shards from peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF, Heretic shards from
# synthetic0x/NemoChonk-Nano-95B-A7B-Heretic (revision 10de1c68); pass both Heretic shards.
python3 tools/heretic_graft.py MAYA-00001-of-00002.gguf \
  HERETIC-00001-of-0000N.gguf HERETIC-00002-of-0000N.gguf \
  .build/models/nemochonk/Maya-M-Heretic/NemoChonk-Nano-95B-A7B-Preview-Maya-M-IQ3_S-00001-of-00002.gguf --check
```

`--check` prints which tensors would change without writing. Without it the script writes the first shard to the
output path; copy the second Maya-M shard next to it under the matching `-00002-of-00002.gguf` name. Both shards then
go to `nc_model`:

```sh
.build/models/nemochonk/Maya-M-Heretic/NemoChonk-Nano-95B-A7B-Preview-Maya-M-IQ3_S-00001-of-00002.gguf
.build/models/nemochonk/Maya-M-Heretic/NemoChonk-Nano-95B-A7B-Preview-Maya-M-IQ3_S-00002-of-00002.gguf
```

`scripts/release-nc` finds the second shard from the first and pins both by SHA-256. A tensor whose shape or type the
script cannot reproduce is reported as skipped; the 73 modified tensors are all Q8_0 matrices or F32 scales and are
handled. Verify with `convert/gguf_header.py`: the merged shard must have the same tensor names, shapes and types as
Maya-M. The result behaves like Maya-M except where Heretic changed it: the refusal rate drops to zero on the test set
while unrelated prompts stay equivalent.

### Build and release

```sh
cmake -S engine-nc -B .build/build-nc -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build .build/build-nc
scripts/release-nc .build/build-nc
```

`scripts/release-nc` runs `engine-nc/sampler_test.cpp`, copies `bjn-nc` to `.build/release-nc/` (keeping
`bjn-nc.previous` and `release.previous.json`) and pins the engine, both shards and the projector by SHA-256. The
integrated encoder needs no separate process. Images and sessions use `.build/api/images-nc` and
`.build/api/sessions-nc`. Add the optional P0 driver profile under the name `bjn-nc`.

Qualification and the service start are in [usage.md](usage.md#nemochonk).

## Gateway

The gateway is separate: see [gateway/README.md](../gateway/README.md). It needs its own venv (`gateway/scripts/setup`),
a configuration file (`gateway/gateway.example.toml` copied to `gateway/data/gateway.toml`) and the organisation's
OpenID provider.

## From source, minimal (no service)

Everything the service does, the engine also does alone on stdin. The smallest end-to-end check on a free card:

1. build `bjn-sm75` (or `bjn-nc`) as above;
2. give it a short prompt as token IDs in the line protocol (`SPEC`/`GEN ...`) and read `TOKEN`/`DONE` lines;
3. for the service, continue with [usage.md](usage.md).

## Tests

Without a GPU:

```sh
.build/venv/bin/python -m unittest discover -s service/tests
(cd gateway && scripts/test)
```

With a GPU: `tools/qualify.sh` for `bjn-sm75`, `tools/nc_qualify.py` for `bjn-nc` (details in
[usage.md](usage.md)).
