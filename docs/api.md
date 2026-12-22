# The API

*[Italiano](api.it.md)*

The service exposes the engine through the OpenAI APIs: Chat Completions, Responses and Completions.

| | |
|---|---|
| Base URL | `http://HOST:8094/v1` |
| Authentication | `Authorization: Bearer KEY`, the key of the service (not an OpenAI key). `GET /health` needs none. |
| Active model | `qwen4-35b-a3b-abliterated-q6` or `nemochonk-nano-95b-heretic` |

Besides the OpenAI fields, the entry of `/v1/models` carries what a client needs to configure itself:
`context_length`, `max_completion_tokens`, `default_max_completion_tokens`, `capabilities`, `sampling_defaults` and
`reasoning` (the parameter, its levels, the default, the output field).

All clients with the same key share one trust domain: the service is not multi-tenant (the
[gateway](../gateway/README.md) is). The server never runs a tool: the model proposes the call, the client runs it and
sends the result back.

## What is supported

| API | |
|---|---|
| `GET /v1/models`, `/v1/models/{id}` | The active model. |
| `POST /v1/chat/completions` | Roles system/developer/user/assistant/tool, text and images, function tools with `tool_choice` `auto`/`none`/`required`/a name, several calls, `parallel_tool_calls`, streaming with text, reasoning and tool deltas, `stop` up to four strings. |
| `POST /v1/responses` | Text or a list of items, `instructions`, function tools, `function_call_output`, `previous_response_id`, `store:false`, typed streaming events. |
| `GET`/`DELETE /v1/responses/{id}` | Responses stored by the same process: in memory, 30 minutes, at most 64 responses or 32 MB. A restart forgets them. |
| `POST /v1/completions` | One text prompt or a sequence of token IDs, streaming, `stop`, usage. |
| `GET /health` | `{"ready": true}` once the engine has loaded; no authentication. |
| Structured output | Chat `response_format`, Responses `text.format`: `text`, `json_object`, `json_schema`. The answer is **validated**, not generated under a grammar: a violation is an explicit error. |

**Limits.** `n=1`. `max_completion_tokens` up to 393,216 for Qwen4 or 262,144 for NemoChonk (reasoning and answer together), default 32,768. The example profiles allow
520,000 tokens per request, sharing 1,605,632 GPU positions for Qwen4 or 2,097,152 pooled positions (hybrid VRAM/mapped host KV) for NemoChonk. No cap on the number of messages; HTTP
body up to 32 MB. A prompt is never truncated silently: if prompt and completion do not fit, 400
`context_length_exceeded`.

**Concurrency.** Four generations at once by default; beyond that, 429 `engine_busy`. Requests that generate together
share the engine's work, so four emit more in all than one alone, each at a lower rate. An answer does not depend on
who else is running. When the conversations of the running requests do not fit in the context together, a request
waits for its turn instead of failing: the time to its first token grows, nothing else changes. A request that
continues the prompt of one still running waits for it and resumes from its conversation. How the engine queues
requests and moves conversations between VRAM, RAM and disk: [engine.md](engine.md#conversations-context-and-queues).

**Errors.** Unsupported options or not enough context → 400, wrong credentials → 401, engine not ready → 503. After a
stream has opened, an error is an event of the stream.

**Cache between turns.** A request that repeats the beginning of a conversation the engine has seen reuses its state:
only the new part of the prompt is read. No parameter is needed. Idle conversations move to RAM and then to disk, and
survive a restart of the service.

**Cancelling.** Closing the connection cancels the request, streamed or not, also while it waits or reads its prompt.

Not here: image, audio or video generation, embeddings, files and vector stores, Assistants, Batch, hosted tools,
Realtime.

## Thinking

NemoChonk always thinks and accepts `low`, `high` (default) and `max`: `none`, `minimal`, `off` and
`enable_thinking=false` select `low`, `medium` selects `high`, and `xhigh` selects `max`.

As in the model card of `Qwen/Qwen4-35B-A3B`: `reasoning_effort` is `xhigh`, `high` (default), `low` or `off`;
`enable_thinking=false` is the same as `off`; `preserve_thinking` (default `true`) keeps the reasoning of earlier turns
in the prompt. The three can be given at the top level of the request or inside `chat_template_kwargs`. The OpenAI
names `none`, `minimal` and `medium` are accepted as `off`, `low` and `high`.

In Chat Completions the reasoning arrives in `message.reasoning_content` (`delta.reasoning_content` when streaming),
separate from `content`. An agentic client sends it back in the following turns. In Responses the effort is
`reasoning.effort` and the reasoning is the item of type `reasoning`.

## Sampling

NemoChonk defaults to `temperature=1`, `top_p=1`, `top_k=0`, `min_p=0.005`, `presence_penalty=0`.
Only NemoChonk accepts `min_p` (range 0–1). Qwen4 defaults:

| Mode | `temperature` | `top_p` | `top_k` | `presence_penalty` |
|---|---:|---:|---:|---:|
| Thinking (`xhigh`, `high`, `low`) | 1.0 | 0.95 | 20 | 0.0 |
| No thinking (`off`) | 0.7 | 0.80 | 20 | 1.5 |

A request may set `temperature` (0–2; 0 always picks the most probable token), `top_p`, `top_k`, `min_p` (NemoChonk
only), `seed` and `presence_penalty` (0–2).

**Seed.** With the same seed the same request gives the same tokens, read cold or resumed from the cache, and whatever
the service generated before.

**Reasoning that repeats itself.** Both engines implement a three-stage loop guard inside reasoning (default
`--loop-penalty 1.5` on Qwen4, `0` / off on NemoChonk): when enabled, if at least half of the last 512 reasoning tokens
repeat six-token sequences already produced in the turn, the presence penalty of that turn rises to `--loop-penalty`;
after 512 more tokens of repetition it rises to 2; after 512 more the engine closes the reasoning block and the model
goes on with the answer or the tool call. The request gets no error and no text is removed. `--loop-penalty 0` at start
switches the mechanism off; `--loop-penalty 1.5` enables it on NemoChonk.

## Images

Send a base64 data URL (PNG, JPEG or WebP), not a path or a URL to fetch: the server makes no network requests. Each
image up to 16 MB compressed, 16,384 px per side and 100 megapixels. On NemoChonk, standard pictures up to 2,200 px
(and 3.5 MP) stay a single frame capped by area at 3,025 cells of 28 × 28 px—so Full HD (1920 × 1080) is kept native
at 1932 × 1092 (`detail=low` limits the long side to 512 px). Larger pictures automatically expand into a 1,024 px
overview plus an overlapping grid of labeled 1,540 px tiles (`2×2` up to 5,000 px / 16 MP, `3×2` or `2×3` beyond, or
`3×1`/`4×1` strips for wide/tall aspect ratios), keeping every tile inside the vision encoder's native 2D-RoPE range.
Each NemoChonk grid row costs one token per cell plus one separator. Qwen4 keeps single frames up to Full HD
(1920 × 1080, in either orientation; 512 px for `detail=low`, ~2,040 tokens for Full HD at 32 × 32 px/token) and uses
the same adaptive overview + tile grid for larger pictures.

There is no cap on the number of images: they count against the context like text, and against the 32 MB of the
request body. An image the engine has already read costs nothing more when the same request body carries it again, as
long as the client sends the same bytes: a picture that is compressed again is another picture, and what follows it in
the prompt is read again.

```python
import base64
from pathlib import Path
from openai import OpenAI

client = OpenAI()  # reads OPENAI_BASE_URL and OPENAI_API_KEY
url = 'data:image/png;base64,' + base64.b64encode(Path('photo.png').read_bytes()).decode()
r = client.chat.completions.create(model='qwen4-35b-a3b-abliterated-q6', messages=[{'role': 'user', 'content': [
    {'type': 'image_url', 'image_url': {'url': url}},
    {'type': 'text', 'text': 'Describe this picture.'}]}])
print(r.choices[0].message.content)
```

## Tools

Names with dots, slashes or more than 64 characters (up to 256) are mapped internally, and the client gets back exactly
the name it declared. Tool calls are forwarded without server-side schema validation so agent clients can return
validation errors to the model and let it retry.

```python
import json
from openai import OpenAI

client = OpenAI()
model = 'qwen4-35b-a3b-abliterated-q6'
inventory = {'L9': 'cobalt-741'}
tool = {'type': 'function', 'name': 'lookup_shelf', 'description': 'Read a shelf label by item code.',
        'parameters': {'type': 'object', 'properties': {'item': {'type': 'string'}}, 'required': ['item']}}
r = client.responses.create(model=model, tools=[tool], tool_choice='required',
                            input='Look up the shelf for L9, then reply with only its label.')
call, = [i for i in r.output if i.type == 'function_call']
value = inventory[json.loads(call.arguments)['item']]
done = client.responses.create(model=model, previous_response_id=r.id,
                               input=[{'type': 'function_call_output', 'call_id': call.call_id, 'output': value}])
print(done.output_text)
```

