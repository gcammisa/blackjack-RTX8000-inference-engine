# Blackjack documentation

*[Italiano](README.it.md)*

Guide to install, run and work on Blackjack.

| | |
|---|---|
| [install.md](install.md) | Requirements, build, models, packs, optional driver profile |
| [usage.md](usage.md) | Start and stop the service, call the API, smoke tests, updates, rollback |
| [api.md](api.md) | OpenAI-compatible API: endpoints, thinking, sampling, images, tools |
| [engine.md](engine.md) | Both engines: model, formats, memory, protocol, settings, source map |
| [performance.md](performance.md) | What the time is spent on, what was kept and what was tried |

At the repository root, [README.md](../README.md) has the overview, measured numbers, quick start and license.
The gateway has its own guide in [gateway/README.md](../gateway/README.md).

## Four commands to get running (Qwen4)

```sh
python3 scripts/setup                 # Python environment in .build/venv
.build/venv/bin/python service/chat_assets.py
scripts/fetch-model && scripts/convert-model
cmake -S engine -B .build/build -G Ninja -DCMAKE_BUILD_TYPE=Release && cmake --build .build/build --parallel 2
scripts/build-vision-encoder
tools/qualify.sh .build/build/bjn-sm75 first
scripts/release .build/build && scripts/start
```

The service listens on `http://127.0.0.1:8094/v1`, reads the bearer key from `.build/api/endpoint.key` and serves
`qwen4-35b-a3b-abliterated-q6`. NemoChonk (`bjn-nc`) needs a build of its own; see
[install.md](install.md#nemochonk-bjn-nc).

## Lay of the land

- **`engine/`** and **`engine-nc/`** are the two CUDA engines. They take token IDs and speak a line protocol on stdin.
- **`service/`** wraps an engine with the OpenAI API, tokenizers and chat templates; **`gateway/`** adds organisation
  login, personal keys and per-member limits.
- **`scripts/`** are the entry points for a real installation; **`tools/`** qualify the engines and measure them.
- **`convert/`** and **`vision_encoder/`** are Qwen4-only: the native packs and the image encoder.
- Exactly one engine owns the GPU at a time: the service starts it as a child process and refuses to start while
  another process is on the card.
