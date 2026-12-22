# Running the service

*[Italiano](usage.it.md)*

Everything here assumes the build steps in [install.md](install.md) are done.

## Service start

### Qwen4 (`bjn-sm75`)

```sh
tools/qualify.sh .build/build/bjn-sm75 first     # ~35 minutes, GPU free
scripts/release .build/build
scripts/start                                    # http://127.0.0.1:8094/v1
curl -fsS http://127.0.0.1:8094/health                       # {"ready": true} once loaded
curl -fsS -H "Authorization: Bearer $(cat .build/api/endpoint.key)" http://127.0.0.1:8094/v1/models
```

- **`tools/qualify.sh`** needs the card free and takes about 35 minutes. No line may end in `FAILED`. It compares
  greedy tokens with the released binary; on a first installation nothing is released yet and the build is compared
  with itself. Two checks replay a long recorded agentic session, a private file not part of the repository
  (`history` in `site_config`): without it they are skipped, and the tokens are compared on the canonical prompts.
- **`scripts/release`** copies the binary to `.build/release/` and writes `release.json` with the SHA-256 of engine,
  image encoder, projector, pack manifests and index. The service refuses to start if one does not match. The previous
  release stays as `bjn-sm75.previous`.
- **`scripts/start`** starts the transient systemd unit `blackjack-engine`. Settings, as environment variables:
  `BJN_PORT` (8094), `BJN_HOST` (address to listen on, `127.0.0.1`), `BJN_POOL` (context tokens shared by all
  conversations, 1,605,632), `BJN_CTX` (largest request, 520,000), `BJN_LANES` (generations at once, 4), `BJN_ENCODER`
  (`gpu` or `cpu`), `BJN_EXTRA` (further options of `service/api_server.py`). The unit does not come back after a
  reboot; for that, install a unit that runs `scripts/serve` with the same options.
- **`scripts/stop`** stops the service. The engine saves its conversations to disk before it exits and resumes them
  at the next start.

**Key.** At its first start the service creates `.build/api/endpoint.key` (random, mode `0600` in a `0700`
directory): the bearer clients present. To use a key of your choice, write it to `.build/api/shared.key` (4 to 127
printable characters, same permissions); `scripts/start` uses it when it exists.

**Network.** The service speaks HTTP and listens on loopback. To reach it from other machines put in front what your
network uses (a VPN, a TLS proxy, the [gateway](../gateway/README.md)), or set `BJN_HOST` to an address only a trusted
network reaches. `GET /health` is the only route without authentication.

Configure clients with `http://HOST:8094/v1`, the bearer key and the model `qwen4-35b-a3b-abliterated-q6`. See
[api.md](api.md).

### NemoChonk

After `scripts/release-nc .build/build-nc`, qualify on a free card and start the service with the NemoChonk profile:

```sh
.build/venv/bin/python tools/nc_qualify.py --binary .build/release-nc/bjn-nc \
  --model "$(python3 service/site_config.py nc_model)" --long-ids LONG_PROMPT.txt
scripts/serve --model nemochonk --pool 2097152 --ctx 520000 --lanes 4
```

`tools/nc_qualify.py` checks the engine protocol, prefix reuse, checkpoints, host-RAM parking, disk spill, save and
reload, cancellation, seeded concurrency, pool pressure and the hybrid VRAM/host KV cache; then the HTTP service on a
full pool (health, models, chat streaming and not, Responses, tool calls, structured output, `min_p`, image
recognition, four concurrent streams, SIGTERM save). `scripts/serve` runs the service in the foreground; for a
persistent unit, install one that runs it with these options.

## Calling the API

The service speaks the OpenAI wire format on `http://HOST:8094/v1` with `Authorization: Bearer KEY`. Full list of
what is supported, thinking levels, sampling defaults, images and tools: [api.md](api.md).

```sh
curl -fsS http://127.0.0.1:8094/v1/chat/completions \
  -H "Authorization: Bearer $(cat .build/api/endpoint.key)" \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b-abliterated-q6","messages":[{"role":"user","content":"Say hi in one word."}]}'
```

More useful: point any OpenAI client at `http://HOST:8094/v1` with the bearer key and the model ID, or put the
[gateway](../gateway/README.md) in front to hand members personal keys.

## Smoke tests and qualification

- **Without a GPU**: `python3 -m unittest discover -s service/tests` and `(cd gateway && scripts/test)`.
- **Service end to end**: `tools/api_check.py` starts the service on a private port and exercises tool calls,
  structured output, streaming, multi-turn cache reuse, concurrent users, client disconnect and restart.
- **Engine qualification**: `tools/qualify.sh` for Qwen4, `tools/nc_qualify.py` for NemoChonk.
- **Performance and load tools**: `tools/` (see [engine.md](engine.md#tools)).

## Updating and rollback

- **Qwen4 engine (`bjn-sm75`)**: build in a new directory, run `tools/qualify.sh`, then with the service stopped
  `scripts/release` and `scripts/start`. To go back, copy `bjn-sm75.previous` and `release.previous.json` over the
  current names in `.build/release/`. Conversations saved on disk belong to the layout of the engine that wrote them:
  an engine with another layout of the KV cache ignores them, and each conversation reads its prompt again once.
- **NemoChonk engine (`bjn-nc`)**: rebuild in a new directory, run `tools/nc_qualify.py` on a free card, then
  `scripts/release-nc` and restart the service. Rollback uses `bjn-nc.previous` and `release.previous.json` in
  `.build/release-nc/`.
- **Model**: new GGUF files with the same architecture and packs in new directories for Qwen4 (the converters refuse
  to overwrite; point `.build/site.json` at them), then `scripts/release` or `scripts/release-nc`. A different model
  changes the emitted tokens and needs a quality comparison against the reference, not qualification alone.

## Service speed log

`scripts/speeds 10` shows the last completed generations: time, endpoint, tokens, time to the first token, tokens per
second. The log is `.build/api/request-speeds.jsonl`, private, metadata only.
