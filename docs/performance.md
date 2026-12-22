# Performance

*[Italiano](performance.it.md)*

Where the time goes, what went in and what was dropped, so that whoever picks the work up does not repeat closed
experiments. All on a Quadro RTX 8000 with a free card, the same binary with one change off and on, arms alternated. A
change goes in if it passes a criterion fixed before measuring; otherwise it is removed from the source.

Two things to know before measuring anything: a card under sustained load reaches 86–87 °C and loses 3–5%, and the
same reference drifts by a few points during a series. A number means something only against a reference measured
next to it.

## Qwen4 (`bjn-sm75`): the limit — memory bandwidth

A plain read from VRAM runs at 590–658 GB/s (672 nominal). For each token and each row the experts read 826 MB
(8 experts × 40 layers at 6.56 bits per weight); the dense matrices, shared between the rows, about 2.0 GB. A two-row
cycle reads about 3.7 GB: at 620 GB/s that is 6.0 ms out of 10.3 measured. **58% of the decode cycle is memory
bandwidth**; the rest is the latency of about 1,100 small kernels.

The large kernels are already close to the ceiling: gate+up of the experts 490 GB/s, the projection of the recurrent
state 597, the head 650.

## Decode step

A two-row trunk step takes 10.59 ms. Time saved by removing a part:

| Part | ms | of which |
|---|---:|---|
| Experts | 4.15 | gate+up 1.90, down 1.35, routing 0.38, shared 0.14 |
| Recurrent state | 2.70 | projection 1.50, update 0.87, output 0.61, convolution 0.18 |
| Attention | 2.21 | KV read 1.44, q/k/v projections 0.62, output 0.36, rows 0.32 |
| Hyper-connection | 1.64 | down 0.94, tail 0.82, input 0.29 |
| N-gram | 0.37 | |

Verify rows (one per draft): one row 8.7 ms, the second +1.7, the third +2.2, the fourth +4.1. Each row picks its own
8 experts per layer, nearly all different from the other rows', so the bytes read grow with the rows: at least 1.33 ms
per row even with perfect kernels. A draft costs about 0.5 ms per cycle. Sampling raises the head from 0.5 to 1.7 ms.

**In**

| | Gain |
|---|---|
| A second draft only when the drafter is at least 0.7 confident | +1–2% |
| The drafter also proposes tokens already seen in the conversation | tokens per cycle +4.0%, decode +2.6% on real agentic turns; even on new text |
| The drafter's input projection reads its weights once for the four streams | draft 0.99 → 0.87 ms |
| Exact top-k head and speculative sampling by rejection | sampled decode +11–18% |
| `CUDA_MODULE_LOADING=EAGER`, forced by the engine | removes a slow mode (~6%) about half of the processes started in |
| Driver profile that keeps the card in P0 ([install.md](install.md)) | +3–4% |

**Dropped**

| | Outcome |
|---|---|
| A third draft per cycle | loses: the third row costs as much as it could gain |
| Two drafts without the confidence gate | even |
| Expert gate+up with 4 or 8 blocks loaded together | even / −3%: the kernel is bound by bandwidth, not by waits |
| Expert down with 2 blocks together; down that quantizes its own input | even / −15% |
| q/k/v in one launch; fused recurrent state; experts fused with the next hyper-connection input | even: a launch costs 1.7 µs. Together they take 2–3% off the isolated step and nothing off real decode |
| An expert weight row on 8, 16 or 32 threads instead of a warp | gate+up worse, down even |
| A drafter shortlist of 65,536 tokens | same gain as the conversation's tokens, with twice the head to read |
| CUDA graphs replaying the trunk segments | slower, measured three times (−1% to −3%) |

Out by rule: experts below 6 bits (−31% of their bytes, about 8% of the cycle), because that would change the model.

## Several requests at once

Requests that are generating share the decode step, so the dense weights are read once for all of them. Four
conversations of 20,000 tokens, 400 tokens each, half greedy and half sampled with a seed, card at 76–79 °C:

| Generating together | In all | Each |
|---|---:|---:|
| 1 | 190–208 tok/s | |
| 2 | 237–245 | 115–126 |
| 3 | 256–263 | 78–91 |
| 4 | 262–281 | 62–72 |
| 8 (eight lanes) | 273 | 33–34 |

Taking turns, as before, the total stayed 1–3% below one request alone. Four together now emit 1.3–1.45 times that;
beyond four the total does not grow, each request only gets slower. Every answer equals the same conversation alone.

A step of 3, 6, 9 and 12 rows spends 8.0, 13.8, 18.2 and 22.4 ms in the experts (parts timed one by one): about
1.6 ms per row out of 2.7, close to the 1.33 ms the bytes alone cost. That is why the total stops growing.

**Context.** The pool holds 1,605,632 tokens since the KV cache went from 8 to 6 bits per value (9,856 bytes per
token instead of 12,672). Same speed: decode cycle 10.5–10.8 ms against 11.0, cold read of 20,000 tokens 9.27 s both.
Quality, as the mean −log p of the true next token over 2,000 tokens after 6,000, 40,000 and 150,000 of context:
−0.004, +0.007 and +0.004 against 8 bits, with standard errors of 0.006, 0.003 and 0.004; the most probable token is
the same on 96–98% of the positions.

**Prompts read together.** Several prompts read at the same time take as long as one after the other: three cold
reads of 60,000 tokens, 1,994 tok/s in all against 2,046 for one alone, and 2,024 in a pool that holds two of the
three, where they take turns in VRAM. A prompt block is cut into 256-row pieces only while a request is generating,
which must not wait for a whole block. Cutting whenever two requests ran, as before, read 1,640–1,680 tok/s in all:
with 256 rows an expert's weights are read for fewer tokens at a time. A prompt read while another request generates
goes at about 1,300 tok/s, and the generation at about 85.

Dropped: fewer drafts per request when several generate (one draft 254 tok/s for four against 271, none 216). A
draft is still worth its row, and what a seeded request draws would depend on who else is generating.

## Prompt reading

The real load is not a cold prompt. In an agentic session a turn reads a median of about 1,200 new tokens (10th
percentile 241, 90th 3,829) at 40–160k of context; the rest comes from the prefix cache. 70% of the tokens read are in
turns of more than 2,048 tokens.

Device time of the blocks over 25 real turns, before the last kernels went in: experts 28% (gate+up 13%, down 8%),
recurrent state 28% (update 12%, projection 9%), attention 26% (KV cells 15%, pool selection 5%), hyper-connection
11%, n-gram 4%, drafter seeding 2%. Per turn: 57 ms fixed plus 569 µs per token read.

**In** (all with identical tokens or logits)

| | Gain |
|---|---|
| Dense Q8 projections on the tensor cores, 128 weight rows × 64 tokens per block; expert routes grouped on 16 blocks; value loads of the attention issued eight cells at a time | together +9–11% |
| Recurrent update with eight threads per column (3.9 → 1.94 ms per block); expert down with 128 weight rows per block | together +6–9% |
| Drafter input from a Q8 image, the same arithmetic in a block and in a draft step | +5% real turns, +7% cold |
| The eight heads of a KV group side by side in shared memory | +1.3% |
| Dense projections with 128 × 128 per block | +1.6% real turns, +3.4% cold |

**Dropped**

| | Outcome |
|---|---|
| Issuing the key loads of the attention ahead | KV read 26% slower |
| Loading a chunk's weights before staging in the tensor-core kernels | unchanged |
| Expert runs of 64 tokens | no clear gain |
| Value loads in groups of 16 or 32 cells instead of 8 | KV read slower |
| Pool scores with 16 rows per block instead of 8 | no gain |
| The 128-row layout on expert gate+up | slower (2.5 → 2.7 ms) |
| Recurrent update with 64 columns per block | negligible |

## What is open

- **Decode.** Bound by bandwidth and by how many drafts are accepted. What gains is what emits more tokens per cycle.
- **A persistent kernel for the decode cycle: never built.** A cycle issues about 1,080 launches. An isolated probe of
  2,000 empty phases put a launch at 1.6–2.0 µs and a barrier inside one long-lived kernel at 0.75–1.75 µs: at most
  about 1 µs saved per boundary, so about 1 ms of a 12.5 ms cycle (~8%) if the whole cycle were rewritten as one
  kernel. That is a ceiling, not a measurement. The real gain is probably lower: fusing the small kernels in seven
  different ways, which removes launches and waits too, gave nothing on real decode, and 58% of the cycle is bandwidth
  that a persistent kernel does not touch. It is a large rewrite that must keep identical tokens and stable seeds. A
  cheaper first step would be to measure how much of a real cycle is launch latency, by timing the cycle with the
  small kernels of one block replaced by a single kernel with barriers.
- **Several requests.** The experts of every row are the cost that is left (1.6 ms per row). Rows of different
  requests rarely pick the same expert, so there is nothing more to share there.
- **A new conversation that begins like another one.** Today it reads its whole prompt, even when another
  conversation holds the same beginning (an agent and its sub-agents with the same system prompt and tools). The cells
  of the common part could be copied and the recurrent state taken from a checkpoint of the other conversation. Only a
  common beginning can be reused: the same text further down a different prompt cannot, every cell depends on all
  that precedes it. The request log says how often it happens (`elsewhere=`: tokens of the prompt of a new
  conversation that another one already holds).
- **Short turns at long context.** Left: expert gate+up 13%, KV cell reads 15% (bound by the bytes read), projection of
  the recurrent state 9%, pool selection 5%.

## Lessons on correctness

- **Seeds and prompt reading.** A first version quantized the drafter's input only in the block read: the same seeded
  request gave different answers read cold and resumed from the cache. Every row must leave the drafter the same values
  however it was read.
- **Drafts and the state a turn leaves.** A draft that equals the end-of-turn token must not be kept as a row, or the
  state the turn leaves depends on the drafter and the next turn resumes from a different position. The conversation's
  tokens given to the drafter are rebuilt from the prompt at every resume, not from what the session generated.
- **Order of sums.** Changing the order of the FP32 sums in the verifier moves draft acceptance by several points:
  prefer rewrites that keep the sums, and compare the time per cycle as well as tokens per second.

## NemoChonk (`bjn-nc`)

Measured on a free Quadro RTX 8000 with the Maya-M IQ3_S Heretic weights, 1,048,576-cell KV pool and resident MTP
drafter all in VRAM (41.81 GiB weights + 4.28 GiB KV/indexer + workspace).

**Bandwidth floor.** One token reads about 5.2 GB from VRAM (trunk ~3.6 GB, output head 0.85 GB, 10 active IQ3_S
experts ~0.76 GB), giving a physical GDDR6 floor of ~8.2 ms. Single-row decode runs in 11.4 ms/tok (85.8–87.8 tok/s
without MTP). Unlike Qwen4, the dense trunk dominates over the experts, so shared decode steps and a VRAM-resident MTP
drafter both pay off strongly.

| Workload | Rate |
|---|---:|
| Prompt reading, 3.4k tokens cold (1,024-row blocks) | 1,769 tok/s |
| Decode, 1 request without MTP | 85.8–87.8 tok/s |
| Decode, 1 request with MTP (`BJN_NC_DRAFT_MIN=0.65`, prose at 3.4k ctx) | 113.5 tok/s |
| Decode, 1 request with MTP (code, 1M pool) | 125–130 tok/s |
| Decode, 4 requests generating together (`d=1` / `d=0`) | 262.1 (65.5 each) / 247.7 tok/s |

**What went in**

- **IQ3_S layout and kernels.** Repacking experts block-major `[B, n]` on load (zero extra VRAM) enables contiguous
  4-rows/warp decode (+50% on real data) and INT8 tensor-core prompt blocks (`mma.sync.aligned.m8n8k16`, bank-conflict-free
  512-entry shared grid, branchless sign, fused ReLU²+Q8).
- **Dense trunk and sparse attention.** BF16 trunk weights converted to FP16 on load and run through cuBLAS tensor
  cores; sparse MQA (`TOPK=2,048`) on FP16 WMMA 64-cell tiles; chunked GDP recurrence.
- **Split 4-bit exact-bound head.** Splitting Q8_0 `output.weight` into `hi`/`lo` 4-bit planes cuts the top-k prepass
  memory traffic in half (0.71 ms, zero extra VRAM).
- **CUDA graphs.** Capturing both the decode step (+ head prepass) and each MTP draft step with
  `--default-stream=per-thread` removes launch overhead (unlike `bjn-sm75`, where segmented graphs were slower).
- **Resident MTP drafter.** Keeping the drafter in VRAM with a 2,048-cell ring KV per lane (3.3 MiB) and a contiguous
  131,072-token shortlist avoids spilling experts to host RAM while chaining drafts above confidence 0.65.
- **Long-context DSA, mixed prefill/decode, and graph fallback.** Tensor-core index scoring with histogram top-2,048
  selection, online-softmax prefill attention, 16-lane chunked GDP, shared-memory multi-user decode reductions, and
  time-budgeted prefill/decode interleaving (~0.70× the GPU time of a 512-token chunk, rebalanced from the earlier
  1.5×/256-token setting to roughly double concurrent prefill throughput while keeping concurrent decode streaming). On CUDA graph allocation OOM, cached
  graphs are trimmed and execution falls back to direct launches.
- **Tiered 2M KV pool.** Keeping all 8-bit DSA indexer keys in VRAM (2.06 GiB at 2,097,152 cells) while tiering the
  6-bit K/V payload between a hot VRAM arena (631,296 cells / 1.96 GiB) and zero-copy mapped host RAM (6.50 GiB)
  doubles the resident pool on 48 GiB without touching weights or MTP and leaves ~0.61 GiB free for CUDA graphs.
  Active conversations keep attention sinks and recent pages in VRAM; idle pages demote LRU to host RAM.

**Correctness.** Greedy decoding matches the reference past the 2,048-token DSA cutoff (KL ≤ 0.005); `drafts=0` and
`drafts=3` emit bit-identical tokens over 128-token prose and code runs; four concurrent requests match solo outputs;
host-RAM KV and demote/promote paths are bit-exact against all-VRAM (`tools/nc_qualify.py`).
