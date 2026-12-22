# The engines

*[Italiano](engine.it.md)*

Blackjack has two CUDA engines for one card, Turing (SM75, 48 GB):

- **`bjn-sm75`** (`engine/`): Qwen4-35B-A3B from native packs.
- **`bjn-nc`** (`engine-nc/`): NemoChonk Nano 95B-A7B from Maya-M GGUF shards, with an integrated BF16 vision tower.

Only one engine runs at a time. Both work on token IDs: tokenizer, chat templates and the OpenAI protocol live in
`service/`.

## `bjn-sm75` (Qwen4-35B-A3B)

### The model

`SC117/Qwen4-35B-A3B-abliterated-UD-GGUF`, tier `UD-Q6_K_XL` — also the quality reference: whatever format the engine
runs, it must not lose quality against this file evaluated by an independent implementation.

| Tensors | Type |
|---|---|
| Routed experts (gate, up, down of the 40 layers) | Q6_K |
| Dense matrices, head, embedding, the drafter's block | Q8_0 |
| N-gram table `per_layer_token_embd`, alone in the second shard | Q8_0 |
| Norms, biases, routers | F32 |
| Attention indexer | BF16 |

Architecture, from the official release: 40 blocks of width 2,048, in groups of three Gated DeltaNet blocks and one
sparse-attention block. Every block has a mixture of experts: 256 routed experts, the best 8 plus a shared one, inner
width 512. Attention has 16 query heads and 2 key/value heads of 256, and an indexer that picks 512 blocks of 4 tokens
out of the whole context. Four residual streams (hyper-connections, rank 256). An n-gram embedding enters at the
second layer. A separate block (MTP) drafts the next tokens. Vocabulary 248,320, context up to 1,048,576.

What a token goes through:

1. **Input.** The embedding, repeated on four streams. At block 1 the n-gram table: hashes of the last two and three
   tokens select 16 rows, which are projected, gated against the streams and passed through a convolution of window 4.
2. **Hyper-connection.** Before every attention and every FFN, a mixer normalizes the streams, applies a low-rank
   projection and reduces the four streams to one weighted mean; the result of the operation is injected back into all
   four.
3. **Gated DeltaNet** (30 blocks). A recurrent state per head, updated token by token: not a cache that grows; going
   back needs a copy.
4. **Sparse attention** (10 blocks). Keys are pooled four by four into an index; a token scores every pool, keeps the
   best 512 and attends only to their cells. Scoring grows with the context even though the attention itself does not.
5. **FFN.** The router picks 8 experts; they and the shared expert are summed.
6. **Drafter.** It reads the residual before the final mixer and the token just chosen, and proposes what follows.

### The packs

The engine does not read GGUF. `scripts/convert-model` writes:

- **`matrices.pack`** (25.8 GB): everything except the routed experts, with the planes of every tensor (codes, scales)
  separate and aligned. It holds the n-gram table (21.8 GB), which the engine maps from RAM; the rest goes to VRAM.
- **`experts.pack`** (26.4 GB): the 256 experts of the 40 layers, gate and up paired block by block because they are
  read together.
- **`q6xl.index`**: text; type, shape and plane offsets of every tensor, and the hashes of the two manifests. The
  engine refuses an index that does not match its packs.

Nothing is requantized: the quantized bytes change order, and each tensor written is checked against the GGUF by hash.
The layouts are described by `convert/matrix-pack-v0.json` and `convert/expert-pack-v0.json`.

### Memory

About 27 GB of weights in VRAM plus working buffers: 31.6 GB with four lanes. The engine computes directly on the
quantized codes and accumulates in FP32. The KV cache is 6-bit with FP16 scales: 9,856 bytes per token of context,
index included, so the default pool of 1,605,632 tokens (three conversations of 500,000 and a smaller one) brings the
engine to about 45.8 GiB of the card's 48, beside 1 GiB of image encoder. The n-gram table stays in RAM: for each
token the CPU reads 16 rows and uploads them.

### How it runs

- **Reading a prompt.** Known tokens are read in blocks of up to 2,048 rows: dense projections and experts run on the
  tensor cores over the whole block, while the recurrent state and the attention advance through the rows in order.
  A prompt that begins like a conversation the engine already holds resumes from it (prefix cache), from the live
  state or from a checkpoint of the recurrent state.
- **Decoding.** Each cycle the drafter proposes one or two tokens, the second only when it is confident. The trunk
  verifies the last token and the drafts as rows of one step, sharing the reads of the dense weights, and keeps the
  drafts that match what the model chose. The drafter picks from a shortlist of 32,768 tokens plus the tokens already
  seen in the conversation. What the model emits never depends on the drafter.
- **Sampling.** The GPU lists the logits that can be chosen; the choice is made on the host (`sampler.hpp`, tested by
  `sampler_test.cpp`) and equals a choice made on the whole row. When sampling, a draft is drawn from the drafter's
  distribution and verified by rejection, so the emitted distribution is the model's.
- **Seeds.** A seeded request gives the same answer cold, resumed from the cache, and whatever the session generated
  before. For this every row of a prompt leaves the drafter the same values however it was read (in a block or in a
  step). Whoever changes prompt reading or the drafter must keep the property: `tools/seed_history.py` and
  `tools/seed_repeat.py` check it.
- **Decoding together.** Requests that are generating share the decode step: each gives its rows (last token and
  drafts, at most four), up to twelve rows in a step, and the dense weights are read once for all of them. State,
  context and position are each row's conversation's, and a row computes the same values whoever else is in the step:
  a greedy or seeded request gives the same answer alone and in company (`tools/many_users.py` checks it). Requests
  that are reading a prompt take turns between the decode steps: whole blocks when nobody is generating, 256-row
  pieces otherwise, so that a generation never waits for a whole block.

### Conversations, context and queues

One process holds many conversations. A conversation is a cache of a token prefix: the KV cells and the index of its
tokens, the recurrent state at its end, and checkpoints of that state along the way. A request continues a
conversation, and reads only what its prompt adds.

**Which conversation.** A request made with `R tag` (what the service sends) is matched against every conversation in
memory and on disk by the longest common beginning. It continues the one that holds most of its prompt, provided that
at least half of the prompt is there and that what the conversation holds beyond the common part is at most 8,192
tokens, or at most as much as the common part. Otherwise a new conversation starts, and the old one is left intact for
whoever comes back to it. Inside the chosen conversation the request resumes from its end when the whole of it is in
the prompt, else from the last checkpoint before the point where they part, or from the beginning when there is none.
Checkpoints: the eight most recent ones, plus one every 131,072 tokens that stays for as long as the conversation
holds that position.

A conversation runs one request at a time. A request whose prompt begins with the whole prompt of one still running
(a client that asks again, or sends the next turn early) waits for it and continues from its conversation, if that
prompt is at least 32,768 tokens long: starting a second conversation would read all of it again.

**Where a conversation is.**

| | Holds | Leaves when | Comes back in |
|---|---|---|---|
| VRAM | the cells of its tokens in a region of the pool; with a lane, also its recurrent state | another request needs the room or the lane, the least recently used first; never while a request runs on it, except to take turns | |
| Host memory (pinned) | the same, copied while the prompt was read | host memory above `BJN_SM75_HOST_GB` (96): the least recently used goes to disk | about 1 ms per 1,000 tokens |
| Disk (`BJN_SM75_SESSION_DIR`) | one file per conversation, 9.9 kB per token | older than `BJN_SM75_KEEP_SECONDS` (seven days), or the directory above `BJN_SM75_DISK_GB` (200): the oldest files are deleted | the time to read the file |

The copy to host memory is made while the prompt is read and between requests, so leaving VRAM costs nothing later. A
conversation idle for `BJN_SM75_SPILL_SECONDS` (one hour) goes to disk wherever it is. On an orderly stop every
conversation is saved; a restart finds them. Without a session directory nothing is saved, and host memory above its
cap forgets the least recently used conversation. A file belongs to the weights and to the layout of the engine that
wrote it: another engine ignores it. A conversation lost anywhere along the way is only a cache: the next request reads
its prompt from the beginning.

**The pool.** The context of the conversations in VRAM is one pool (`CONTEXT`). A conversation owns a contiguous
region of it, as large as what it holds plus 2,048 tokens, in segments of 16,384. The region grows by a segment while a
request generates and shrinks when it ends. When a region cannot grow where it is, it moves to a gap that holds it;
when the free space is in pieces, the regions are slid together.

**Queues.** A request starts when it has a lane (`BJN_SM75_LANES` requests run at once) and a region for its prompt.

1. Free space is used first.
2. Then the regions of idle conversations, the least recently used first: they go back to host memory.
3. If requests that are running hold the rest, the request waits. After `BJN_SM75_TURN_SECONDS` (10) those that have
   been in VRAM at least that long leave it, the one that entered first before the others, until the request fits.
   They wait in host memory, come back in the same order and go on from where they stopped. Their answers do not change
   (`tools/pool_pressure.py`).
4. A request larger than the whole pool is refused at once.

The same happens to a request that needs a segment more while it generates. Requests are served in the order they
arrived, except that one that cannot start yet does not hold back those behind it that can.

The service refuses a request beyond the number of lanes with 429; a gateway in front of it keeps its own queue
([`gateway/`](../gateway)). Every line of `BJN_SM75_LEDGER` says how long the request waited before it started
(`queued_ms`), how many times it left VRAM (`suspensions`), how much of its prompt was cached (`reused`) and, for a new
conversation, how much of its prompt another conversation already held (`elsewhere`).

### Protocol

`bjn-sm75 MATRICES.pack EXPERTS.pack INDEX CONTEXT`, where `CONTEXT` is the pool shared by all conversations (a
multiple of 64, from 16,384 to 2,097,152; one conversation at most 1,048,576). After `READY` it reads requests from
standard input:

| Request | |
|---|---|
| `[S name\|R tag] SPEC\|GEN limit [settings] id...` | Generate. `S name`: the conversation the client names. `R tag`: the engine picks the conversation that already holds most of the prompt. `SPEC` drafts, `GEN` does not. A prompt may contain `@file:nx:ny`, the projector rows of an image. |
| `SCORE n id...`, `ROWCOST n id...` | Diagnostics: probability of a known continuation; time of a trunk step by rows. |
| `SESSIONS`, `PARK name`, `SPILL name`, `DROP name`, `CANCEL tag`, `QUIT` | State, move to RAM, save to disk, forget, cancel a request, leave. |

Answers: `[@tag ]TOKEN id`, `[@tag ]DONE n`, `[@tag ]ERR reason`. Sampling settings go before the IDs: `t=`
temperature, `k=` top-k, `p=` top-p, `s=` seed, `r=` presence penalty, `l=` the penalty used while a reasoning repeats
itself. Without settings the choice is deterministic.

### Settings

Environment variables of the process; the service passes them with `--engine-env`.

| | |
|---|---|
| `BJN_SM75_LANES` | Generations at once (4). |
| `BJN_SM75_PREFIX_ROWS` | Rows of a prompt block (2,048; 256 uses less working VRAM). |
| `BJN_SM75_PREFIX_CACHE` | Prefix cache between requests (on). |
| `BJN_SM75_DRAFTS`, `BJN_SM75_DRAFT_MIN` | Drafts per cycle (2) and the confidence asked for the second (0.7). |
| `BJN_SM75_DRAFT_VOCAB`, `BJN_SM75_DRAFT_CONTEXT` | The drafter's shortlist file; whether it also proposes tokens of the conversation (on). |
| `BJN_SM75_SPEC_SAMPLING` | Speculative sampling (on). |
| `BJN_SM75_SESSION_DIR`, `BJN_SM75_HOST_GB`, `BJN_SM75_DISK_GB`, `BJN_SM75_SPILL_SECONDS`, `BJN_SM75_KEEP_SECONDS`, `BJN_SM75_SAVE_ON_EXIT` | Conversations in host memory and on disk: see above. Without a directory nothing goes to disk. |
| `BJN_SM75_IMAGE_DIR` | Where the projector rows of images are. |
| `BJN_SM75_CHECKPOINTS` | Recent checkpoints of the recurrent state kept per conversation (8), besides one every 131,072 tokens. |
| `BJN_SM75_TURN_SECONDS` | How long a request keeps its place in VRAM while another waits for context (10). |

Diagnostics: `BJN_SM75_LEDGER` (one line per request: drafts, cycles, times), `BJN_SM75_STEP_PARTS` and
`BJN_SM75_PREFIX_PARTS` (time of each part of a decode step and of the prompt reading), `BJN_SM75_PHASES`,
`BJN_SM75_SELFTEST` (the main kernels alone, against plain memory reads), `BJN_SM75_DUMP_LOGITS`.

### Sources (`engine/`)

| | |
|---|---|
| `main.cu` | The session: weights, state, prompt reading, decode step, speculative cycle, request loop. |
| `q8_dot.cuh`, `row_ops.cuh`, `pair.cuh`, `ops.cuh` | Integer projections and the kernels of a decode step. |
| `tensor_core.cuh`, `prompt_block.cuh`, `prefix_rows.cuh` | Kernels of the prompt blocks. |
| `recurrent_block.cuh` | Recurrent state. |
| `attention_tile.cuh`, `kv_cache.cuh` | Attention, the 6-bit KV cache, the selection of pools. |
| `conversation.hpp`, `conversations.inc` | Conversations, lanes, parking, disk. |
| `weights.hpp`, `sampler.hpp` | Packs and index; the host sampler. |

## `bjn-nc` (NemoChonk Nano 95B-A7B)

`bjn-nc` (`engine-nc/main.cu` and its headers) reads the two Maya-M GGUF shards directly, with no offline conversion.

### Model and architecture

NemoChonk Nano 95B-A7B (Maya-M quantization with Heretic weights): 40 layers of width 3,072 — 32 Gated Delta Product
(GDP) recurrent blocks (24 heads, key width 128, value width 64, 3 steps, 16,896 convolution channels) and 8 sparse
multi-query attention (DSA) blocks (16 query heads, 1 KV head of width 256, selecting the best 2,048 cells via a
4-head, 128-dim indexer). Every MoE block routes the top 10 of 512 IQ3_S experts (latent width 768, inner 4,096)
beside the shared path; the trunk weights are Q8_0/BF16, and the second shard includes an inline MTP drafter.
Vocabulary 262,144, context up to 1,048,576.

### Memory and weights

On startup `bjn-nc` repacks IQ3_S experts block-major in VRAM (zero extra memory), converts BF16 trunk weights to FP16,
and splits the Q8_0 output head into two 4-bit planes (`hi`/`lo`) so the exact-bound top-k prepass reads half the bytes
(0.71 ms). Token embeddings (~0.8 GiB) stay in RAM.

At the 2,097,152-cell pool (256-cell pages; `--pool` accepts up to 4,194,304):

- **Weights**: 41.81 GiB in VRAM (experts, trunk, head and MTP drafter).
- **Indexer keys**: always resident in VRAM for the entire pool (8 DSA layers × 132 bytes per cell = 2.06 GiB at 2M
  cells), so sparse top-2,048 selection runs at full GPU speed.
- **Tiered KV cache**: 6-bit K and V with FP16 scales (8 DSA layers × 416 bytes per cell). When the whole pool fits in
  VRAM (as at 1M cells: 4.28 GiB together with the indexer), all pages stay in VRAM. Above that, `bjn-nc` allocates a
  hot VRAM KV arena from the remaining card memory (leaving ~640 MiB headroom for CUDA graphs) and backs overflow pages
  with zero-copy pinned host RAM (at 2,097,152 cells on 48 GiB: 631,296 cells / 1.96 GiB in VRAM + 6.50 GiB mapped host
  RAM, leaving ~0.61 GiB free on the card). Idle conversations' pages are demoted LRU to host RAM (keeping the first 4
  sink pages hot longest), and active conversations promote their sink and most recent pages back to VRAM.
- **Workspace**: ~330 MiB with 4 lanes and 2 drafts, including the MTP drafter's 2,048-cell ring KV per lane (~3.3 MiB).

### How it runs

- **Prompt reading.** Blocks of 1,024 rows run dense projections on cuBLAS FP16 tensor cores, IQ3_S experts on Turing
  INT8 tensor cores (`mma.sync.aligned.m8n8k16`) with fused ReLU²+Q8, sparse attention on FP16 WMMA tiles with
  tensor-core index scoring and histogram top-2,048 selection, and 16-lane chunked GDP updates. When another lane is
  generating, prefill interleaves with decode on a time budget (~0.70× the GPU time of a 512-token chunk) so parallel
  prefills finish quickly while active generations keep streaming.
- **Decoding and MTP.** Up to 4 concurrent lanes share a decode step (up to 16 rows). Both the decode step (+ head
  prepass) and each MTP draft step are captured as CUDA graphs (`--default-stream=per-thread`). If graph instantiation
  hits VRAM pressure, `bjn-nc` trims cached graphs (`cudaDeviceGraphMemTrim`), retries once, and falls back to direct
  launches without failing. The resident MTP drafter proposes over a contiguous frequency-ordered shortlist of 131,072
  tokens and chains up to `BJN_NC_DRAFTS` (default 2, max 3) drafts when confidence meets `BJN_NC_DRAFT_MIN` (0.65).
- **Integrated vision.** `vision.cuh` loads the BF16 projector (`BJN_NC_PROJECTOR`) into host memory and runs it
  layer-by-layer inside the shared prompt workspace between launches, using zero permanent VRAM. FFN gates and
  attention scores accumulate in FP32 with dynamic per-row SwiGLU scaling before the FP16 down projection, avoiding
  FP16 overflow on high-contrast screenshots.
- **Sessions and queues.** Same prefix-reuse, pinned-RAM mirroring (64-page / 68.5 MiB segments), LRU spill to disk
  (`.bjs` files in `BJN_NC_SESSION_DIR`), turn-taking suspension (`BJN_NC_TURN_SECONDS`) and cancellation model as
  `bjn-sm75`.

### Protocol and settings

`bjn-nc MODEL-00001-of-0000N.gguf POOL` (standalone test flags: `--ids`, `-n`, `--copies`, `--drafts`, `--dump`).
After `READY bjn-nc context=POOL`, it speaks the same line protocol as `bjn-sm75` (`S`/`R`, `SPEC`/`GEN`, `SESSIONS`,
`PARK`, `SPILL`, `DROP`, `CANCEL`, `QUIT`), with two additions: `V key nx ny` encodes a preprocessed RGB image in
`BJN_NC_IMAGE_DIR` into projector rows, and `m=` sets `min_p`.

| Setting | Purpose (default) |
|---|---|
| `BJN_NC_LANES` | Concurrent generations (4). |
| `BJN_NC_DRAFTS`, `BJN_NC_DRAFT_MIN` | Draft depth (2, max 3) and chaining confidence threshold (0.65). |
| `BJN_NC_KV_VRAM` | Override how many KV cells stay in VRAM (`0` keeps all KV in mapped host RAM; default: automatic from free VRAM). |
| `BJN_NC_NO_GRAPH` | Disable CUDA graphs (diagnostic). |
| `BJN_NC_PROJECTOR`, `BJN_NC_IMAGE_DIR` | BF16 vision projector GGUF path; image cache directory. |
| `BJN_NC_SESSION_DIR`, `BJN_NC_HOST_GB`, `BJN_NC_DISK_GB`, `BJN_NC_SPILL_SECONDS`, `BJN_NC_KEEP_SECONDS`, `BJN_NC_SAVE_ON_EXIT`, `BJN_NC_SPARE_SEGMENTS` | Host-RAM mirroring (96 GiB) and disk persistence (200 GiB, 1 h spill, 7 d retention). |
| `BJN_NC_TURN_SECONDS`, `BJN_NC_LEDGER` | Turn-taking interval under pool pressure (10 s); per-request ledger logging. |

### Sources (`engine-nc/`)

| | |
|---|---|
| `main.cu`, `sessions.inc` | Model loader (repacking, split-nibble head), CUDA-graph decode and MTP, paged pool, RAM/disk sessions, request loop. |
| `kernels.cuh`, `iq3s_grid.cuh`, `common.cuh` | SM75 kernels (cuBLAS FP16 TC, IQ3_S INT8 TC and 4-rows/warp decode, WMMA FP16 sparse MQA, chunked GDP, split 4-bit head). |
| `vision.cuh` | Staged BF16 vision tower borrowing the prompt workspace. |
| `gguf.hpp`, `sampler.hpp`, `sampler_test.cpp` | Multi-part GGUF reader; host sampler (`min_p`, speculative `propose`/`verify`, loop guard) and unit tests. |

## Tools

`tools/qualify.sh` qualifies `bjn-sm75`; `tools/nc_qualify.py` qualifies `bjn-nc` and the NemoChonk service profile
(engine protocol, sessions, pool pressure, hybrid VRAM/host KV, HTTP service and image recognition). The single tools:

| | |
|---|---|
| `nc_qualify.py` | End-to-end qualification of `bjn-nc` and `--model nemochonk`. |
| `seed_history.py`, `seed_repeat.py` | A seeded request against the session's history and against the cache. |
| `mtp_compare.py` | Draft acceptance and decode on canonical prompts; also the greedy token comparison between two builds. |
| `sampling_check.py`, `spec_sampling_check.py` | The sampler against the logits; the speculative cycle against plain sampling. |
| `api_check.py` | The service end to end. |
| `stress.py`, `sessions.py`, `scale.py` | Mixed load with cancellations and failures, parking and disk, two 600k-token conversations. |
| `pool_pressure.py` | A pool smaller than what the running requests hold: turns in VRAM, growing regions, two requests with the same prompt. |
| `many_users.py` | Several conversations generating together: rates by how many, and every answer against the same conversation alone. |
| `turns_replay.py`, `prefill_parts.py`, `loop_diag.py` | Benches on a recorded agentic session (a private file of token IDs, not in the repository). |
| `score.py` | Probability of a known continuation, token by token, for two builds: the check for a change that is not meant to keep the tokens. |
| `row_cost.py` | Time of a trunk step with one to four rows of one conversation, and the weight of each part. |
