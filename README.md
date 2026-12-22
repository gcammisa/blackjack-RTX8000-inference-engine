# Blackjack

*[Italiano](README.it.md)*

Blackjack runs **Qwen4-35B-A3B** or **NemoChonk Nano 95B-A7B** on a single Quadro RTX 8000 (Turing, 48 GB).
It comes with an OpenAI-compatible service and an optional gateway that gives each member of an organisation a
personal API key.

One CUDA engine runs at a time. [`bjn-sm75`](engine/) reads native Q6 packs for Qwen4. [`bjn-nc`](engine-nc/) reads
NemoChonk Maya-M GGUFs directly, with an MTP drafter and an integrated vision tower. Both accept text and images.
Administrators can [switch models](gateway/README.md#switching-models) and see recent activity and usage per model.

## Numbers

Measured on a Quadro RTX 8000 with nothing else on the card.

**Qwen4-35B-A3B (`bjn-sm75`, UD-Q6_K_XL)**

| | |
|---|---:|
| Decode, turns of a real agentic session at 40–62k tokens of context | 176 tok/s |
| Decode, real 158k-token prompt, default sampling | 159–161 tok/s |
| Prompt reading, 40,000 tokens cold | 2,116 tok/s |
| Prompt reading, real turns at 40–62k of context | 1,758–1,864 tok/s |
| Prompt reading, real turns at 150k of context | 1,515 tok/s |
| Decode, four requests generating together | 262–281 tok/s in all |
| Prompt reading, three cold prompts of 60,000 tokens together | 1,994 tok/s in all |
| Context | up to 1,048,576 tokens per conversation, 1,605,632 across those in VRAM |

**NemoChonk Nano 95B-A7B (`bjn-nc`, Maya-M IQ3_S Heretic, 2M hybrid pool + MTP in VRAM)**

| | |
|---|---:|
| Decode, 1 request with MTP (prose at 3.4k context / code, 1M VRAM pool) | 113.5 / 125–130 tok/s |
| Decode, 1 request without MTP | 86–88 tok/s |
| Prompt reading, 3.4k tokens cold | 1,769 tok/s |
| Decode, four requests generating together | 262 tok/s in all (65.5 each) |
| Context | up to 1,048,576 tokens per conversation, 2,097,152 across the hybrid VRAM/host pool |

Decode is tokens emitted per second after the first one; prompt reading is tokens read divided by the time to the
first token. A card that has been busy for a while runs hot and loses 3–5%.

## Repository layout

| | |
|---|---|
| [`engine/`](engine) | Qwen4 engine (`bjn-sm75`): `main.cu`, SM75 kernels, host-side sampler. |
| [`engine-nc/`](engine-nc) | NemoChonk engine (`bjn-nc`): `main.cu`, SM75 kernels, CUDA graphs, integrated BF16 vision tower, sessions, host sampler. |
| [`convert/`](convert) | GGUF → native packs for `bjn-sm75`. Nothing is requantized. |
| [`service/`](service) | OpenAI-compatible API (Chat Completions, Responses, Completions), chat templates, tokenizers, installation paths. |
| [`vision_encoder/`](vision_encoder) | Image encoder for Qwen4, built on llama.cpp's `mtmd`. `bjn-nc` encodes images in-process. |
| [`gateway/`](gateway) | Member gateway: OpenID Connect login, personal API keys, limits, usage, model switching, GPU pause. Optional. |
| [`scripts/`](scripts) | Setup, model fetch, conversion, build, release, start and stop. |
| [`tools/`](tools) | Qualification and measurement tools for both engines. |
| [`docs/`](docs) | Installation, API, engine and performance guides, each in English and Italian. |

## Quick start

**Qwen4**

```sh
python3 scripts/setup                    # Python environment in .build/venv
scripts/fetch-model                      # ~53 GB, verified by SHA-256
scripts/convert-model                    # packs in .build/packs
cmake -S engine -B .build/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build .build/build
scripts/build-vision-encoder
tools/qualify.sh .build/build/bjn-sm75 first     # free GPU, ~30 minutes
scripts/release .build/build
scripts/start                            # http://127.0.0.1:8094/v1
```

**NemoChonk** (build the Maya-M-Heretic GGUF shards with `tools/heretic_graft.py`, add the v15 `tekken.json` and
the BF16 projector; see [docs/install.md](docs/install.md#nemochonk-bjn-nc))

```sh
python3 scripts/setup
cmake -S engine-nc -B .build/build-nc -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build .build/build-nc
scripts/release-nc .build/build-nc
scripts/serve --model nemochonk --pool 2097152 --ctx 520000 --lanes 4
```

The full procedure, with requirements and options, is in [docs/install.md](docs/install.md).

## Documentation

- [docs/](docs) — index of the guides
- [docs/install.md](docs/install.md) — requirements, build, model setup, running the service
- [docs/usage.md](docs/usage.md) — run and test the service, call the API, test, update, rollback
- [docs/api.md](docs/api.md) — what the API supports: thinking, sampling, images, tools
- [docs/engine.md](docs/engine.md) — both engines, formats, memory, settings
- [docs/performance.md](docs/performance.md) — where the time goes, measurements and what was tried
- [gateway/README.md](gateway/README.md) — the member gateway

## Qualification

- **Lossless.** An optimization goes in only if greedy decoding emits the same tokens and sampling keeps the same
  distribution. A request with a seed gives the same answer read cold, resumed from the cache, alone or concurrent,
  and whatever the session generated before. `tools/qualify.sh` checks Qwen4; `tools/nc_qualify.py` checks NemoChonk
  end to end (protocol, sessions, pool pressure, hybrid VRAM/host KV, HTTP service and vision).
- **Weights untouched.** Qwen4 conversion reorders the quantized bytes of the GGUF (no tensor below 4 bits; experts
  stay at Q6). NemoChonk reads the Maya-M IQ3_S GGUF directly and repacks weights in memory on load. Both engines use
  a 6-bit KV cache.
- **Keep what measures.** A speed counts on a free card, against a reference taken in the same window. What does not
  gain is removed from the source.

## License

The original code in this repository is released under the [Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0)](LICENSE): free to use, modify and share for non-commercial purposes, with attribution. Model weights and other third-party material keep their own licenses and must be checked separately.

## Third-party components

The weights are external. Check the applicable terms before serving or redistributing them.

| | |
|---|---|
| Model | [`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`](https://huggingface.co/SC117/Qwen4-35B-A3B-abliterated-UD-GGUF), tier `UD-Q6_K_XL`. Check its license before redistributing derived files, packs included. |
| Chat template and tokenizer | From the official [`Qwen/Qwen4-35B-A3B`](https://huggingface.co/Qwen/Qwen4-35B-A3B) release (Apache-2.0). |
| llama.cpp | [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) (MIT): its `mtmd` library in the image encoder, its `gguf` Python module in the converters. |
| CUDA | NVIDIA toolkit and driver; the engines link cuBLAS. |
| NemoChonk | 2026 - Mistral. [Mistral 5 Ecosystem Open-Weight License](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/blob/main/LICENSE.md). [Project Maya](https://github.com/mw00/project-maya) supplied the Maya-M quantization, BF16 projector and numerical reference. [Heretic](https://huggingface.co/synthetic0x/NemoChonk-Nano-95B-A7B-Heretic) supplies the modified weights. |
| Python packages | Pinned in [`service/requirements.txt`](service/requirements.txt) and [`gateway/requirements.txt`](gateway/requirements.txt). |

Two open-source engines for the same model, [Strata](https://github.com/eddoursul/Strata) and qwengine, were studied
during development as references for the algorithms. No part of them is linked or required.
