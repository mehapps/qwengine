# qwengine: target architecture and roadmap

qwengine is an inference engine for one model, Qwen/Qwen4-35B-A3B, on one GPU: an RTX 5090 (SM120, 32 GB), with a
6-core host, 30 GB RAM and NVMe. It replaces inkgine (our Inkling-2-Mini engine) as the model behind LiteLLM.
This file is the plan every change should fit into. Read it before writing code, and update it when a decision changes.

**How numbers are marked.** **[v]** means verified, and the source is named (config.json, safetensors headers, model
code, model cards). **[m]** means measured, with the source named. **[e]** means estimated, with the arithmetic shown.
GB = 10^9 bytes and GiB = 2^30 bytes.

## 1. End state, and what we are not doing
**Done means** qwengine serves Qwen4-35B-A3B behind LiteLLM, has passed the cutover gate (section 13), and the user has
said go. It must have:
- Text and image input, with images up to the model's own limit of 16,777,216 pixels per image
  [v: preprocessor_config.json `longest_edge`]. No video.
- A 1,048,576-token context on the single 5090. One 1M request runs alone. Smaller requests share the same memory pool.
- An SSD prefix cache, so an agent turn on a long chat reads only the new tokens, plus concurrent requests with VIP
  priority. VIPs (LiteLLM's `priority` field) jump the queue, and running work is never paused for them.
- No feature loss against inkgine's API (section 11). Speed is a design driver: small regressions are acceptable only
  where noted in section 9.

**Non-goals:** other models or a model registry; multi-GPU; video or audio; LoRA or training; inkgine's `/admin/lite`
(experts offloaded to host RAM); a host-RAM KV tier (the OS page cache over the SSD files plays that role); the MTP
head (section 8).

## 2. The model in plain terms (all [v]: config.json, safetensors headers, transformers `modeling_qwen4_moe.py`)
- **40 layers**, in the order 3 × Gated DeltaNet then 1 × QSA, repeated 10 times. Every layer ends in an MoE.
- **Gated DeltaNet (30 layers)** is "linear attention". It keeps a fixed-size memory per sequence instead of a KV cache:
  32 heads × 128 × 128 fp32 values per layer, plus a 3-step convolution history. The cost per token does not grow with
  context. The catch is that this state cannot be rewound to an earlier position. It can only be saved and restored.
- **Qwen Sparse Attention (QSA, 10 layers)**: 16 query heads and 2 KV heads, head_dim 256, with RoPE on 64 of the 256
  dims (mRoPE sections [11,11,10], interleaved) and a sigmoid gate on the output. A small **indexer** picks which past
  tokens each query sees. It keeps one 128-dim key per group of 4 tokens (the mean of the 4, then a norm, then RoPE at
  the group's start position). It scores every finished group with 4 heads (ReLU, summed over heads) and keeps the top
  512 groups = 2,048 tokens, plus the unfinished tail group (≤ 3 tokens). So attention reads about 2k tokens at any
  context length. Only the indexer scan grows with context, and it is cheap.
- **MoE**: 256 experts, 8 routed + 1 shared expert per token, expert width 512. About 2.79B active params per token
  (counted from the shapes).
- **Hyper-connections**: the residual stream is 4 × 2048 = 8192 wide. Each layer mixes the 4 streams into its input
  through a rank-256 bottleneck and writes its output back into the 4 streams with learned weights.
- **PLE n-gram table** (20.5B params; 128 shards × 1,250,028 rows × 128). It runs once, at the start of layer index 1.
  For each token, the hashes of its 2-gram and 3-gram (8 hash heads each) select **16 rows of 128 values**. The rows
  are projected and gated into the 4 streams, and a dilated causal conv follows (kernel 4, dilation 3). Its per-sequence
  state is the last 2 token ids plus 9 conv positions. The n-gram history resets after the EOS token.
- **Vision**: a 27-block ViT (hidden 1152, patch 16, 2×2 merge). A 16.7 MP image is 65,536 patches and becomes 16,384
  LM tokens. ViT attention is full attention over the whole image (no windows).
- **Extras**: 1 MTP layer (1.7 GB BF16), vocab 248,320, chat format from the Qwen-provided `encoding_qwen4.py`
  (Apache-2.0). Tool calls use XML (`<tool_call><function=..><parameter=..>`), and reasoning goes in `<think>`. The
  effort is one of off/low/high/xhigh, written as a system line at the start of the prompt.

**Corrections from phase 0 (verified against transformers / the checkpoint, 2026-12-03):**
- PLE history resets on token 248044 `<|endoftext|>` (config eos), not `<|im_end|>`, so chats almost never reset it.
  Table: `...ngram_embedding.shard_{0..127}.weight`, 1,250,028 rows each, FP8 with `weight_scale` of shape [1].
- NVFP4 experts: separate gate/up/down per expert, each `weight` (u8 [out, in/2], low nibble first), `weight_scale`
  (e4m3 [out, in/16]), `weight_scale_2` (f32), `input_scale` (static activation scale, only for W4A4).
- DeltaNet output gate is sigmoid and its RMSNorm uses `w` (not `1 + w`); every other RMSNorm uses `1 + w`. QSA q and
  the indexer q get RMSNorm then RoPE. Vision pos-embed: bilinear, align_corners=True on 48×48; vision RoPE theta 1e4.
- Indexer: a query's just-completed group of 4 is not forced in (it competes in the top-512); only an unfinished tail
  group is always included.

## 3. Decisions that shape everything else
1. **Checkpoint: RadixArk NVFP4** (46.9 GB [v: index]). Experts are NVFP4: 4-bit e2m1 values, an e4m3 scale per 16,
   and static activation scales. PLE is FP8. Everything else is byte-for-byte BF16. This is the only build that fits:
   its experts alone are 18.1 GB [v]. Its published evals are close to BF16: GSM8K 98.5% vs 99.0%, AIME25 88.3% vs
   88.3% [v: card].
2. **4-bit KV for the 10 QSA layers** (int4, with an e4m3 scale per 16 values, the same as inkgine's format) and FP8
   indexer keys. 1M tokens then need 5.95 GiB. In bf16 it would be 20.6 GiB, and FP8 KV would be 10.5 GiB, which
   doesn't fit next to the weights. SGLang's Dflash2 card also mentions an FP4 target KV cache by default [v]. The KL
   gate in section 10 decides whether 4-bit is good enough. If it fails, the fallback is FP8 KV with a ~600k context cap
   [e], and that needs the user's OK.
3. **PLE table lives outside VRAM.** User decision (§14.1): ship the mmap fallback below first; pinned is later. Pinned plan: the 20.5 GB FP8 table goes in exact-size
   pinned memory (`cudaHostAlloc`, never torch's power-of-two pinned allocator; inkgine lesson from 2026-11-27). The GPU
   computes the hashes and reads the 16 rows per token straight over PCIe: 2 KB per token, with no host round trip, so
   decode stays in one CUDA graph. Fallback: mmap the file and let the CPU gather the rows. That adds a host sync per
   decode step, about 2–3% [e].
4. **Everything else is GPU-resident.** Dense projections, the shared experts and lm_head are FP8 with a per-row scale
   (made at load, as in inkgine's `fp8_dense.py`). Experts stay packed NVFP4. Routers, norms and small tensors stay
   BF16. Vision is BF16. Token embeddings stay in pinned host RAM (1.0 GB) and are gathered like PLE rows.
5. **One memory pool of 1M tokens.** It is allocated at startup in 256-token pages, and one page id covers all 10 layers
   plus the indexer keys of those 256 tokens (64 groups). One request can use all of it, or several requests share it
   (for example 8 × 128k). Recurrent state is per running sequence and small (62 MiB).
6. **Exact prefix restore from snapshots.** We never approximate the recurrent state. A restore = KV pages + a saved
   state at a position ≤ the point where the prompt diverges, then we prefill the rest. Same rule as inkgine
   (decision 4 there, and the 2026-11-28 snapshot fix).
7. **One process, one GPU, simple batching** (as in inkgine): one prefill chunk at a time, interleaved with one batched
   decode step over all running sequences. No tensor parallelism and no model abstraction. Shapes are hardcoded.
8. **Reference first.** A plain fp32 torch forward (`ref.py`) is the oracle for every kernel and stays in the tree.
   Kernels are ported from permissive sources with credit (NOTICE + file headers) where that's faster than writing them.
9. **Speculative decoding: DFlash2 by default, MTP not loaded** (section 8).

## 4. Memory budget
**VRAM** (5090, ~31.8 GiB usable [e]):

| item | arithmetic | 1M, one request | 4 × 128k |
|---|---|---|---|
| weights on GPU | section 7 | 20.7 GiB | 20.7 |
| KV pool, 1M tokens | 10 layers × 2 heads × 256 × (K+V) = 10,240 values × 0.5625 B = 5,760 B/token | 5.63 | 5.63 (half used) |
| indexer keys | 10 layers × (128 B FP8 + 4 B scale) / 4 tokens = 330 B/token | 0.32 | 0.32 |
| recurrent state per running seq | DeltaNet 30×32×128×128×4 B = 60 MiB + conv 1.4 MiB + PLE 0.15 MiB | 0.06 | 0.24 |
| DFlash2 context per seq | 2,048-token window × 5,120 B [v: card] | 0.01 | 0.04 |
| prefill workspace, 4k chunk | inkgine measured +1.5–2.9 GiB per 4k chunk [m]; our residual is 8192 wide | ~2.0 [e] | ~2.0 |
| decode buffers, CUDA graphs | | ~0.3 [e] | ~0.4 |
| CUDA context, allocator slack | | ~0.7 [e] | ~0.7 |
| **total / headroom** | | **29.7 / ~2.1** | **30.0 / ~1.8** |

Headroom holds GPU-parked chat states (62 MiB each, LRU, released under pressure). If 1M turns out tight, these levers
need no design change: a 2k prefill chunk at very long context (−1 GiB), DFlash2 in FP8 (−0.37 GiB), and vision moved to
host RAM between images (−0.84 GiB).

**Host RAM** (30 GB, all estimates): PLE 20.5 (pinned) + token embedding 1.0 (pinned) + server process ~3 (torch,
CUDA, xgrammar, tokenizer) + disk-writer pinned buffers 0.5 + image decode peak 0.5 + OS/LiteLLM/others ~3 ≈ **28.5 GB**.
That leaves ~1.5 GB of page cache. It works, but tightly, which is why open question 1 exists.

**Disk** (~150 GB free [m]): NVFP4 46.9 + DFlash2 0.8 + prepacked FP8/layout files ~3 [e]. The prefix cache defaults to
a 60 GB cap and never writes below 20 GB free. Raise these after inkgine's weights and cache are deleted. The BF16
oracle streams one shard at a time (≤ ~7 GB peak).

## 5. Per-request state, prefix cache, snapshots, disk tier
**Running sequence** = page-table row(s) into the pool (QSA K/V + indexer keys, by position) + a small state blob:
DeltaNet states (30 × 2 MiB fp32), conv histories (30 × 3 × 8192 bf16), the PLE context (2 ids + 9 × 8192 conv), the
indexer's unfinished-group tail (≤ 3 tokens of key + group-start cos/sin per layer), the last hidden row, and the
DFlash2 window. KV is addressed by position, so rejected speculative tokens are simply overwritten later. The blob is not
addressed by position.

**Speculative verify without rewinding.** During verify, each DeltaNet layer records its per-token inputs (q, k, v,
gate, beta: ~16 KB per layer-token). After acceptance, a small commit kernel runs the recurrence forward from the
pre-verify state for exactly the accepted tokens. The conv, PLE and indexer-tail state are sliced the same way. Cost:
~4 MB of scratch per slot at k = 7 [e], instead of 8 saved copies of the 62 MiB state. SGLang has a test for the same
idea (`test_gdn_replayssm_dflash_commit`).

**Prefix tree and disk tier** are copied from inkgine's `kvpool.py` with the payload changed. The pieces:
- Pages are chain-hashed. The key is H(weights hash, FORMAT, token ids + image-bytes hashes), and FORMAT changes on any
  layout or math change. The "Muffins" incident (2026-11-07) is why the weights and format are in the key.
- Each file has a header, a crc32, is written as .tmp then renamed, and is aligned to 64 bytes. One writer thread makes
  no CUDA calls. Host bytes in flight are capped. Files are LRU under a size cap and a free-space floor.
- Only chats likely to continue (an assistant/tool turn or tools, ≥ 2,048 tokens) and preempted prompts are written to
  SSD. One-off prompts never touch it.
- **Snapshots:** inkgine's `_snap_next` rule (`SNAP_EVERY=16384`). Snapshot at the newest message's start, and every
  16,384 tokens during long reads, counted from the deepest saved state. Prefill chunks end on snapshot positions.
- A snapshot here is ~62 MiB, versus inkgine's ~194 MiB, so it is cheaper. A 1M chat stores 6.0 GiB of pages plus
  ≤ 64 snapshots (~4 GiB).
- Page size stays 256 tokens: a multiple of the 4-token group, and 1.49 MiB per page on disk.

**Prompt-format caveat:** the reasoning effort is a system line at the very start of the prompt [v: encoding_qwen4.py].
Changing effort mid-chat therefore misses the whole cache (correct, just slow).

## 6. Engine layers and kernels
```
server.py     OpenAI API, SSE streaming, tool/reasoning parsing, json masks          (copied from inkgine, adapted)
scheduler     priority queue, admission by pool pages, chunked prefill interleaved   (copied: server.Scheduler)
              with batched decode, short-first, NoRoom requeue
engine.py     Request steps: start / prefill_chunk / decode_step / preempt / finish,   (adapted)
              park/restore, snapshots, OOM recovery, warm-up
kvpool.py     4-bit paged pool + indexer keys, prefix tree, disk tier                (adapted: new FORMAT/payload)
model.py      fixed-shape Qwen4 forward over a batch of seq chunks; ref.py fp32 torch  (new)
kernels       listed below                                                            (ported / new)
```
| kernel | source | license | notes |
|---|---|---|---|
| Gated DeltaNet chunked prefill + recurrent decode | port flash-linear-attention `fla/ops/gated_delta_rule` (chunk*, fused_recurrent) | MIT | fp32 state; adds the verify-record and commit-replay variants |
| causal conv (k=4) for DeltaNet; PLE dilated conv (k=4, d=3) | write (small Triton) | ours | fused with the state update |
| indexer: group compress + FP8 scoring + streaming top-512 | write, studying SGLang `qsa_indexer.py` / `qsa_indexer.cuh` | Apache-2.0 | prefill must never materialize the scores (4k queries × 262k groups); two-pass radix select |
| sparse attention over the selected 2k tokens from 4-bit pages, GQA 8, sigmoid gate | adapt inkgine's 4-bit page readers (prefill_attn / FAR kernels) | ours | dense causal path when context ≤ 2,051 |
| NVFP4 MoE: decode W4A16 (dequant in registers), prefill W4A4 on FP4 tensor cores | adapt inkgine `moe_triton.py`, `moe_fp4.py`, `moe_route.py` | ours | same NVFP4 layout; drop MXFP8; dims 2048 → 512 (gate, up) → 2048 |
| FP8 dense GEMM/GEMV (per-row scale) | adapt inkgine `fp8_dense.py` + decode kernels | ours | |
| hyper-connection glue: grouped RMSNorm, low-rank mix, inject | write, in the style of inkgine's fused glue | ours | about 80 small ops per token: fuse or launches dominate |
| PLE: hash (int64 multiply-xor-mod with primes) + zero-copy row gather + gate | write | ours | hash constants come from the checkpoint buffers, not recomputed |
| mRoPE (text 1-D and image 3-D positions) | port position logic from transformers `get_rope_index` | Apache-2.0 | indexer keeps cos/sin at each group's start |
| ViT + merger, sdpa attention, 2-D RoPE + interpolated pos-embed | port semantics from transformers vision classes | Apache-2.0 | head_dim 72 |
| sampling, grammar masks, device accept | copy inkgine `decode.sample`, `grammar.mask_rows`, spec accept | ours | |
| DFlash2 drafter | adapt inkgine `dflash2.py` (already a credited SGLang port) | Apache-2.0 | 5 layers, taps 19/23/27/31/35, sliding 2,048 |
| chat encoder | vendor `encoding_qwen4.py` + a thin tiktoken wrapper | Apache-2.0 | no remote-code tokenizer class at runtime |

## 7. Weights plan (sizes [v] from the safetensors headers; GPU precision is our choice)
| part | checkpoint | runs as | where | size |
|---|---|---|---|---|
| routed experts (40 × 256) | NVFP4 | NVFP4 (W4A16 decode / W4A4 prefill) | GPU | 18.12 GB |
| DeltaNet projections (qkv, z, out, a, b) | BF16 | FP8 per row | GPU | 2.01 → 1.01 GB |
| QSA q/k/v/o + indexer | BF16 | FP8 (indexer BF16) | GPU | 0.57 → 0.30 GB |
| shared experts | BF16 | FP8 | GPU | 0.25 → 0.13 GB |
| hyper-connection mixes | BF16 | FP8 (inject weights BF16) | GPU | 0.68 → 0.34 GB |
| routers, norms, PLE projections, A_log, conv | BF16 | BF16 | GPU | ~0.10 GB |
| lm_head | BF16 | FP8 per row | GPU | 1.02 → 0.51 GB |
| vision tower + merger | BF16 | BF16 | GPU | 0.89 GB |
| DFlash2 drafter | BF16 | BF16 | GPU | 0.79 GB |
| **GPU total** | | | | **22.2 GB = 20.7 GiB** |
| token embedding | BF16 | BF16 | pinned host | 1.02 GB |
| PLE n-gram table | FP8 + scalar scale | FP8 | pinned host (decision 3) | 20.48 GB |
| MTP layer | BF16 | not loaded | disk only | 1.72 GB |

Every FP8 conversion must pass the KL gate in section 10 on its own (inkgine kept FP8 dense off for prefill once it
measured 1.5× noise). Keeping all dense weights in BF16 would cost +2.1 GB. That still fits, but decode gets slower.
The checkpoint's FP8 PLE has a scalar scale. A per-row int8 table built from BF16 would be more accurate (unsloth reports
Q8_0 RMSE 0.005 vs BF16 [v: GGUF engram README]). It is optional and only worth doing if the oracle shows PLE error.

## 8. Speculative decoding: DFlash2 by default
| | DFlash2 (RadixArk) | MTP (in checkpoint) |
|---|---|---|
| accepted tokens per verify step | 4.35 pooled at T=1, 4.66 greedy (40k ctx, 8-wide blocks) [v: card] | 2.88 GSM8K, 2.42 Terminal-Bench, 3.30 random 8k (3 steps) [v: NVFP4 card, SGLang cookbook] |
| VRAM | 0.79 GB weights + 10 MiB/seq window | 1.72 GB BF16 + its own QSA KV for every position (0.6 GiB at 1M, 4-bit) |
| our plumbing | inkgine already serves DFlash2 in prod: Width, Gate, copy+drafter hybrid, device accept, park/restore | new |

Pick DFlash2. It accepts more tokens per step, its memory is bounded, and it reuses tested code. The weakness is that
it was only evaluated at 40k context. So, as in inkgine: keep the copy-draft (prompt-lookup) hybrid for long-context
edits and tool calls, speculate for up to 4 concurrent decodes in one batched round (2026-12-10: one drafter round and one verify of B x n
<= 16 rows; inkgine had measured break-even at 3 without batching), and honor `spec: false` per request (that request
rides along with no drafts). A verify step reads the union of experts for 8 tokens per layer. Expect ~2.5–3× the bytes of
a plain step [e], hence a ~1.5–2× net gain on code, less on prose. MTP stays a possible experiment later.
Unverified: exactly which hidden state DFlash2 taps (one 2048-wide stream vs the mixed residual). Phase 4 resolves it
from SGLang's `qwen4_exp.py` capture code.

## 9. Speed targets (performance is a design driver, not a later pass)
Bytes one decode token reads at B=1 [e]: routed experts 8 × 40 × 1.77 MB = 566 MB, DeltaNet projections 1,007, lm_head
509, HC 342, QSA 299, shared experts 126, DeltaNet state read+write 126, misc 100, KV gather of 2k tokens 12, indexer scan
330 B × context (3 MB at 8k, 346 MB at 1M). Total ≈ **3.1 GB short, 3.4 GB at 1M**. At ~1.6 TB/s effective that is
1.9 / 2.1 ms (~520 / 470 tok/s). inkgine reached ~66% of its byte floor [m: 190 tok/s vs a 5.55 GB floor].

Prefill math [e]: 2 × 2.79B active = 5.6 GFLOP/token, plus attention 0.34, plus the indexer at 2,560 FLOP × position.
A 1M prompt totals ≈ 7.8 PFLOP. At 45–70 TFLOPS sustained (FP4 experts, FP8 dense) that is ~110–175 s.

| metric | inkgine today [m: BENCHMARKS.md] | target | stretch | why |
|---|---|---|---|---|
| decode B=1, short, spec off | 154 (server), 190 (kernel) | ≥ 230 tok/s | 320 | 3.1 GB/token, one fused graph |
| decode B=1 at 1M, spec off | 73–80 | ≥ 190 | 270 | sparse attention: the cost barely grows |
| decode with DFlash2, code / prose | 352 / 176 | ≥ 420 / ≥ 240 | 550 / 300 | section 8 |
| aggregate, 4 concurrent short | 401 (kernel), 178 (server) | ≥ 550 server | 750 | union-of-experts reads |
| prefill 8k–130k | ~9.3k tok/s (130k in 14 s) | ≥ 8k tok/s | 12k | roughly flat with context |
| 1M cold prefill | 379 s | ≤ 180 s | 120 s | arithmetic above |
| TTFT, short chat | — | ≤ 0.25 s | | |
| warm agent turn, +2k tokens on 130k / 512k | 0.64 / 1.05 s | ≤ 0.4 / ≤ 0.5 s | 0.3 / 0.35 | cost does not grow with history |
| disk-restored turn at 512k | 1.4 s | ≤ 1.5 s | 1.0 | 3.1 GB of pages + a 62 MiB state |
| 16.7 MP image TTFT | 1.9–2.0 s | ≤ 6 s (**regression**) | 4 s | ViT attention over 65,536 patches ≈ 0.53 PFLOP + 16k LM tokens (open question 3) |

Speed rules carried over from inkgine:
- Decode is one CUDA graph per batch bucket, with routing, sampling and acceptance on the device and no host sync.
- Launch step n+1 before reading token n (needs decision 3's GPU-side PLE gather).
- Every fusion is checked against `ref.py`. Tuning sweeps are batched into GPU windows.

## 10. Correctness plan
The BF16 model (113.6 GB) doesn't fit in RAM or on the GPU, so the oracle is built in three levels, all on CPU unless
noted:
1. **Semantics.** `ref.py` runs fp32 torch on the dequantized NVFP4 weights, loading one layer at a time (≤ ~2 GB live)
   and reading PLE rows through mmap. It is checked layer by layer against transformers' own `qwen4_moe` modules (pinned
   commit), fed the same weights and inputs, teacher-forced. Prompts: 6 prompts of ≤ 2k tokens (text, tool call, one
   image). Gate: per-layer relative error ≤ 1e-4, logit KL ≤ 1e-4.
2. **Quantization drift (informational).** The same prompts go through the BF16 checkpoint, streamed one shard at a time
   (download → run every prompt through the layers in that shard → delete; ≤ ~7 GB disk). The result is the oracle file:
   top-256 logits per position. This reports how far NVFP4 + FP8 PLE sit from the real model. A GSM8K subset is
   compared against RadixArk's 98.5%.
3. **Engine vs ref.py.** These are inkgine's thresholds: mean KL ≤ 0.01, per-stage KL ≤ 0.25, top-1 ≥ 95%, each judged
   against a ±1-ulp self-noise baseline (as in `tests/compare.py`). Every kernel gets a CPU test under the Triton
   interpreter, plus an offline sm_120 compile that fails on spills or > 101,376 B of shared memory.

Long-context checks, where no oracle runs: 1M needle 8/8, the code-haystack needle, chunked == whole prompt,
warm == cold (bit-exact) after restores from the GPU and from disk, and spec on == spec off for greedy output.
Optional, in a GPU window with the user's OK: the SGLang 5090 recipe (it serves NVFP4 at ≤ 32k context [v: cookbook])
as a black-box logprob oracle.

## 11. Feature parity with inkgine (inventoried from server.py, chat.py, grammar.py)
| feature | qwengine plan |
|---|---|
| `POST /v1/chat/completions`, stream + non-stream, `stream_options.include_usage` | copy |
| `POST /v1/completions` (string / list / token-id prompts, n, logprobs, stream, echo, best_of ≤ 8; suffix and echo+logprobs → 400) | copy |
| `POST /v1/responses` + `/v1/responses/input_tokens` (items, reasoning `encrypted_content` round trip, custom tools, `truncation: auto`, summaries, stream events; stateful fields → 400) | copy |
| `GET /v1/models`, `/v1/models/{id}`, `/health`, `/metrics` (counters prefixed `qwengine_`) | copy; drop lite gauges |
| `n` 1..8 (seed + i), `logprobs` + `top_logprobs` ≤ 20, `seed` | copy |
| sampling: temperature, top_p, top_k, min_p, presence/frequency/repetition penalties, `logit_bias`, `min_tokens`, `max_tokens` / `max_completion_tokens` | copy (defaults stay the client's) |
| `stop` (≤ 4 strings, held-back tail), `stop_token_ids` | copy |
| tools: function + custom (text / regex / lark grammar), `tool_choice` auto / none / required / named / allowed_tools, `parallel_tool_calls`, legacy `functions` | rewrite the grammar for Qwen4's XML format (xgrammar structural tag); keep auto = lazy constraint |
| `response_format` json_schema / json_object (thinking on: free reasoning, then held JSON) | copy masks, new token ids |
| reasoning: `reasoning_effort`, `chat_template_kwargs.enable_thinking`, `reasoning_content` out, `reasoning_tokens` in usage | map none→off, minimal/low→low, medium/high→high, xhigh/max→xhigh (open question 4) |
| images: data: and http(s) URLs, several per message, images already in the cache read only their size | new preprocessing, same caching rule |
| `priority` (top level or `extra_body`), queue jump only | copy |
| `spec: false`, `prediction` (copy drafts), `timings: true`, `service_tier` echo, `system_fingerprint`, `cached_tokens` | copy |
| client disconnect cancels; unknown params ignored; known-unsupported ones → 400 | copy |
| `/admin/lite` | dropped (user decision) |

## 12. What we take from inkgine
| inkgine file | verdict | why |
|---|---|---|
| server.py (API, Scheduler, metrics, Responses / completions) | copy, small edits | model-agnostic; change served name, effort map, parser hooks; delete lite |
| kvpool.py | adapt | keep tree, disk format, LRU, writer thread, checksums, `deepest`; new FORMAT, page and state payload |
| engine.py | adapt | keep the Request step API, park/restore, `_snap_next`, OOM recovery, warm-up; swap the model calls and state |
| grammar.py | adapt | keep compile_format, mask_rows, Json, lazy auto-tools; rewrite ToolCall for XML; vocab 248,320 |
| chat.py | rewrite around the vendored encoder | keep EncCache, Stop, the incremental-parser property test |
| spec.py, spec_runner.py, dflash2.py | adapt | Width, Gate, copy hybrid and device accept carry over; new taps and commit-replay |
| decode.py, decode_batch.py, loopbatch.py | patterns only | keep the BatchDecoder API (step / commit), per-bucket graphs, `sample()` |
| moe_triton.py, moe_fp4.py, moe_route.py, fp8_dense.py | adapt | same NVFP4 layout, new dims |
| model.py, decode_kernels.py, prefill_attn.py, prefill_glue.py, vision.py, vit_attn.py | new | Inkling-specific math |
| tests: test_api, test_sched, test_batch_sched, test_grammar, test_chat, test_kvpool, test_engine_cpu, bench_loop, compile_sm120, gpu_mem, gpu_features, long_ctx, longspec, soak, compare/oracle, evals | copy or adapt | the fake-engine suites need little change |
| deploy: Dockerfile, compose.example, try.sh (auto-rollback), cutover.sh | copy / adapt | cutover now switches inkgine → qwengine, with rollback to inkgine |
| gate scripts (image / queue / restore, priority, turns, colddisk, evict_state, window, resend) | copy, served name from env | these are the cutover gate |

**Lessons the copied code must keep** (from inkgine's notes):
1. Cache keys include the weights hash + FORMAT ("Muffins", 2026-11-07).
2. The 2026-11-28 snapshot rule. A snapshot position still advances when its write is skipped, so the schedule doesn't
   retry every chunk.
3. 2026-11-23 capture race: every graph capture uses `capture_error_mode='thread_local'`, the disk writer thread makes
   no CUDA calls, and a failed capture falls back to eager instead of returning a 500.
4. 2026-11-21: parked states must be released under VRAM pressure, followed by an OOM restart path (otherwise a 500).
5. 2026-11-24: a VIP never pauses a running prefill or decode. Only same-priority short-first pauses, and only between
   chunks.
6. 2026-11-23: `tool_choice: auto` is constrained lazily, and a malformed call becomes text, never an empty call.
   Reasoning with tools is never banned: that change was reverted because tool calls dropped to 3/8.
7. Pinned memory is exact-size `cudaHostAlloc` (2026-11-27).

## 13. Roadmap (CPU first; each GPU window takes prod down, so there are 4 of them, batched)
| # | phase | needs | exit check |
|---|---|---|---|
| 0 | downloads (NVFP4, DFlash2, transformers at a pinned commit), `ref.py`, layer-by-layer check vs transformers, BF16 streamed oracle file | user OK on downloads | §10 levels 1–2 pass; drift numbers reported |
| 1 | plumbing copied: server, scheduler, grammar (XML tools), chat encoder, kvpool, FakeEngine suites | – | test_api / sched / batch_sched / grammar / chat / kvpool green on CPU |
| 2 | kernels + single-sequence engine (chunked prefill, graph decode, PLE mmap gather per §14.1, vision) | 0, 1 | every kernel == ref on CPU; sm_120 compile clean; CPU engine answers text + image |
| **A** | GPU window: oracle compare, 1M needle 8/8 with min free ≥ 1 GiB, 16.7 MP gate image + json, tok/s baseline, tile sweeps | 2 | §10 level 3 passes; no OOM; first speed numbers vs §9 |
| 3 | paged pool shared by sequences, batched decode, prefix tree + snapshots + disk tier, priority, preemption | 2 | CPU: warm == cold bit-exact, restore tests, scheduler suites |
| **B** | GPU window: gpu_features (priority, GPU/disk restore, 4 concurrent, json, stop), gate restore 60k / 255k, gate queue, speed tuning | 3 | all pass; decode / prefill within 15% of target |
| 4 | DFlash2 + copy hybrid + commit-replay; offline acceptance from recorded taps (CPU) | 3 | greedy spec == plain on CPU; acceptance ≥ the card's at short context |
| **C** | GPU window: spec speed, longspec 130k / 512k / 1M, soak | 4 | targets in §9; greedy identical; 0 errors |
| **D** | cutover gate on the release build: 16.7 MP image → json_schema → ~178k prompt with 6 × 20k queued, 0 restarts; 1M needle; image + text; agent turns restored from SSD; VIP while busy | A–C | all pass, then **the user says go**, then cutover.sh (auto-rollback to inkgine) |

Windows A–D run one script each (`window.sh <phase>`, stop at the first failure, failsafe timer back to Inkling).
Anything that fails is fixed offline.

## 14. Decisions (answered by the user, 2026-12-03)
1. **PLE placement:** start with mmap from NVMe (CPU gathers rows, the OS page cache keeps hot rows in RAM); est.
   2–8% slower decode than pinned. Pinned host RAM (decision 3's GPU-side gather) is a later optimization, behind a
   setting. Keep the PLE gather behind one function so the switch doesn't touch the rest of the step.
2. **Downloads and disk:** approved: NVFP4 + DFlash2 downloaded; the BF16 checkpoint is streamed once, shard by shard,
   for the oracle. The old engine's disk cache is deleted when qwengine needs the space, so no temporary cache cap.
3. **Big images:** accept ~4–6 s to first token on a 16.7 MP image; no default downscaling.
4. **Effort mapping:** `medium` → high, `minimal` → low, default high.
5. **Retiring inkgine:** no rollback period; inkgine, its weights and image are deleted at cutover. Rollback after
   cutover is qwengine's own previous release.
6. **Served model: OpenUncensored/Qwen4-35B-A3B-Uncensored** (Apache-2.0, abliterated Qwen4; config identical to
   Qwen's, 78 tensors edited on layers 8–33: `linear_attn.out_proj` / `self_attn.o_proj`, `shared_expert.down_proj`,
   routed `experts.down_proj`). We do **not** quantize their BF16 files. We keep RadixArk's NVFP4 build and apply their
   `edit.pt` (per tensor: `B` 2048×2 fp32, strength `s` = 1.5; one `B` shared by all 256 routed experts of a layer) as an
   output projection after each edited writer: `y' = y − s·B·(Bᵀ·y)`, which equals `W' = W − s·B·Bᵀ·W` exactly (linear),
   with no extra rounding. Routed experts: once on the combined MoE output. Cost: 2 small 2048×2 products per edited
   writer, layers 8–33 only. Behind a setting (`QWEN_EDIT=path`, off = stock Qwen4) so both can be compared. The edit
   path joins the model hash in cache keys (FORMAT/weights id), so stock and edited caches never mix.
7. **inkgine is a reference, taken with a grain of salt (user, 2026-12-03).** Reusing its code is allowed (phase 1's
   plumbing stays), but nothing is trusted because it ran in inkgine: every borrowed kernel or numeric path is checked
   against `ref.py` (or Qwen's reference code) with the §10 gates before it is kept, and its tests are re-derived from
   Qwen4's semantics, not copied expectations. Ported third-party code (flash-linear-attention, SGLang, transformers)
   gets the same checks plus credit.
8. **4-bit K/V format (phase 2a, measured on CPU):** int4 codes (two per byte, low nibble = even dim, two's
   complement), e4m3 scale per 16 dims = amax/7, codes clamp(round(x/s), ±7); K stored after norm + RoPE; indexer keys
   FP8 with fp32 scale amax/448. Attention-output error vs bf16 K/V on real activations: **~6.3%** (layers 3/7, 1,176
   tokens; bf16 K/V 0.1%). End-to-end effect unmeasured: if the §10 gate fails, options in order: a bf16 window for
   the most recent tokens (~20 KB/token, e.g. 2,048 tokens = 40 MiB/seq), 16-wide Hadamard rotation before quantizing
   (5.1%), then FP8 K/V with a lower max context. Indexer ties: the lower group index wins (kernel rule).
