# Benchmarks

Measured 2026-12-04/05 on one RTX 5090 (32 GB, sm_120), a 6-core host with 30 GB RAM and an NVMe SSD; torch
2.15.0+cu132, Triton 3.9. Model: Qwen4-35B-A3B, RadixArk NVFP4 build (4-bit routed experts) with OpenUncensored's edit
applied at runtime, defaults from `ARCHITECTURE.md` (FP8 dense weights, 4-bit K/V cache, PLE table mmapped from the SSD,
CUDA-graph decode, DFlash2 speculative decoding for requests decoding alone). Single runs, greedy unless noted: expect a
few percent of noise. Rows measured on the production server over HTTP share the GPU with live traffic.
Scripts: `tests/gpu_profile.py`, `tests/gpu_window_a.py`, `tests/gpu_window_b.py`, `tests/gpu_spec.py`,
`tests/gpu_concurrency.py`, `tests/gpu_decode_http.py`, and the release gate.

## Decode (tok/s)

| case | tok/s |
|---|---|
| 1 request, short context, HTTP, spec off (12-10) | 310–311 |
| 1 request after a 134k prompt, HTTP, spec off (12-10) | 284 |
| 1 request, short context, HTTP, spec off (12-09 late) | 280–288 |
| 1 request after a 134k prompt, HTTP, spec off (12-09 late) | 248–260 |
| batch of 2 / 3 / 4, aggregate (12-09 late) | 473–478 / 623–637 / 763–777 |
| 1 request, short context, HTTP, spec off | 277–282 |
| 1 request after a 15k / 134k / 534k / 962k prompt, HTTP, spec off | 261 / 261–276 / 253 / 259 |
| same with `min_tokens` (device-sampled since 12-09) | 281 short / 263 at 15k / 257 at 134k |
| 962k prompt, another run, plain / `min_tokens` | 245 / 241 |
| same, 12-08 (short / 2k / 15k / 134k / 534k / 962k) | 242–247 / 212 / 196 / 189 / 168 / 172 |
| batch of 2 / 3 / 4 (aggregate, HTTP, 512 tokens each; 12-09) | 461 / 627 / 763 |
| 4 concurrent requests through the HTTP server (574 tokens incl. prefill; 12-09) | 321 |
| batch and concurrent rows on 12-08 / before the 12-08 decode work | 389, 512, 608 / 314 ; 331, 409, 478 / 257 |
| before the 12-05 kernel work (engine level): 1 request short / after 128k / batch 2, 3, 4 / 4 concurrent HTTP | 120.6 / 107.2 / 205 / 276 / 329 / 174 |

The "12-09 late" rows (two canary runs on the production server, same script; the before row on the same server was
270 short / 243 at 134k / 446, 602, 719 batched) come from cheaper host prep between steps (the PLE warm-up now maps
the table so gathers don't page-fault: prep 110 -> 46 µs at B = 1; stream wake-ups wait until the next step is
launched), a faster hc mix (the up kernel's weights in one load instead of four serialized ones, the next kernel
released right after the wait: ~8.5 -> ~6.4 µs per mix) and the shared expert's silu folded into its gate|up launch.
All bit-identical. A torch.profiler trace overstated the host gap (~0.7 ms per step); without it the gap is ~0.15 ms
engine-direct and ~0.3 ms over HTTP.

The 2026-12-09 rows (single runs, ~±4% noise; random-word prompts as in tests/gpu_decode_http.py, 384 tokens, measured after
the PLE table is warm) come from three changes: the PLE table is read into the page cache at startup (the model load evicts it, and every cold n-gram
row cost a decode step ~0.5 ms: the same request ran at 235 tok/s cold vs 271 warm); the indexer's top-512 selection is
fused Triton kernels instead of torch topk + sort (at 128k: ~1.08 -> ~0.22 ms of GPU per step, 1,057 -> 587 kernels;
bit-identical selection, cost bounded for any score distribution); and a faster hyper-connection mix at T = 1
(~1.35 µs per mix, bit-identical). The batch rows below weren't re-measured.

The 2026-12-05 decode work (FP8 GEMV/MMA by weight width, per-pair MoE GEMV, ~1,520 -> ~700 launches per token) took a
plain step from 8.6 to ~4.5 ms; programmatic dependent launch (PDL) on the decode kernels then took it to ~4.3 ms
(`QW_PDL=0` turns it off). The 2026-12-08 work took it to ~3.7 ms: routing fused into the per-pair MoE GEMVs and a
cheaper NVFP4 decode, the shared expert's gate|up and the router in one launch, `moe_out` folded into the next
hyper-connection mix, FP8 decode tiles and paired projections, the DeltaNet conv history advanced inside the step,
cheaper host-side step prep, and the checkpoint's already-loaded tensors dropped from the page cache at startup so the
PLE table stays cached (before, most decode steps waited on random SSD reads). Decode and spec-verify rows are bit-identical to the same row computed alone at T = 1
(`tests/gpu_fp8_exact.py`, `tests/gpu_moe_exact.py`, `tests/gpu_decode_exact.py`). The rows above were measured 2026-12-08 over
HTTP on the production server (second run after a restart) while it had no other traffic (`tests/gpu_decode_http.py`: tok/s = (tokens - 1) /
`timings.decode_s`; batch aggregate = sum of per-request rates, ~4–6% above wall-clock including prefill). Graph decode
equals eager decode token for token.

## Speculative decoding (DFlash2, `tests/gpu_spec.py`, HTTP, one request at a time)

| prompt | spec off | spec on | tokens / verify step | drafts kept |
|---|---|---|---|---|
| code (320 tokens) | 319 tok/s | 981 tok/s (3.07x) | 4.78 | 74% |
| prose (148 tokens) | 310 tok/s | 457 tok/s (1.47x) | 1.97 | 43% |
| tools offered, `tool_choice` auto (65 tokens) | 316 tok/s | 509 tok/s (1.61x) | 2.50 | 44% |
| json_schema, greedy (77 tokens) | 320 tok/s | 498 tok/s (1.56x) | 2.20 | 60% |
| json_schema, seeded T 0.8 (88 tokens) | 288 tok/s | 478 tok/s (1.66x) | 2.38 | 62% |
| forced tool call (56 tokens) | 313 tok/s | 542 tok/s (1.73x) | 2.67 | 51% |
| presence_penalty 1.5, seeded T 0.7 (320 tokens) | 288 tok/s | 387 tok/s (1.34x) | 4.16 | 63% |
| logprobs, top 3 (200 tokens) | 316 tok/s | 1009 tok/s (3.19x) | 5.00 | 75% |

Measured 2026-12-10 (canary on the production server, then shipped; all outputs identical spec on/off). The code row
repeated 6 times on one server: 978-980 tok/s after the first (881, cold). Changes since the table below: the drafter
backbone in FP8 (`QW_DRAFT_FP8`, drafts measured equal in acceptance), its head scoring a 98k-token subset plus the
prompt's tokens (`QW_DRAFT_VOCAB`; full head for text outside it), fused drafter kernels with PDL (round GPU time
~0.85 -> ~0.45 ms); no host sync after each verify (CUDA-event timing), a faster gate (~117 -> ~29 us of host Python per
round); the commit replay chained on the device after the verify (accepted count computed on the GPU) and the next
drafter round launched before the host's accept/stream work; the DeltaNet commit without outputs and a faster multi-row
DeltaNet verify (T = 8: 11.5 -> 8.6 us/layer); NVFP4 dequant through the hardware convert (MoE T = 6: 43 -> 32 us/layer);
PLE prefetch hints re-armed for 16 gathers instead of 1024; and the gate's per-width cost capped at its curve (a single
slow early sample used to price widths 1-6 at ~2x for the server's lifetime, a per-restart -3..-7%).

Earlier (2026-12-09 late):

| prompt | spec off | spec on | tokens / verify step | drafts kept |
|---|---|---|---|---|
| code (320 tokens) | 287 tok/s | 667 tok/s (2.32x) | 4.78 | 74% |
| prose (148 tokens) | 282 tok/s | 325 tok/s (1.15x) | 1.48 | 44% |
| tools offered, `tool_choice` auto (65 tokens) | 291 tok/s | 346 tok/s (1.19x) | 1.55 | 48% |
| json_schema, greedy (77 tokens) | 269 tok/s | 359 tok/s (1.33x) | 2.03 | 58% |
| json_schema, seeded T 0.8 (88 tokens) | 283 tok/s | 296 tok/s (1.05x) | 1.29 | 46% |
| forced tool call (56 tokens) | 299 tok/s | 337 tok/s (1.12x) | 1.44 | 50% |
| presence_penalty 1.5, seeded T 0.7 (320 tokens) | 271 tok/s | 342 tok/s (1.26x) | 4.32 | 63% |
| logprobs, top 3 (200 tokens) | 303 tok/s | 696 tok/s (2.30x) | 4.88 | 76% |

Measured 2026-12-09 late (canary on the production server, all outputs identical spec on/off) after the cheaper
DFlash2 round: the drafter's context update after a verify is written by the next drafter round inside its CUDA graph
(it ran outside the graph, one layer at a time, and was billed to the verify), its 5 layers' K/V come from one GEMM, its
attention is split along the keys, and norm + RoPE, the block conv + residual and the candidate walk are Triton
kernels; a prompt-lookup copy can also skip the drafter or extend its drafts. Learned costs went from drafter ~0.65 /
verify fit 0.90 to 0.46 / 0.72 plain steps, so the gate now drafts on prose and tool calls too (before: 273 / 319 /
1.01x / 1.12x for prose / tools, code 498).

Earlier measurement, 2026-12-09, on the build with device sampling for grammar, logprobs and min_tokens (first run after a
restart; single short runs, expect a few percent of noise: a repeat on the same server gave prose 0.95-0.96x, as the
previous build also did, and presence 1.5 has ranged 0.96-1.10x). Every row speculates, including grammar (json_schema, forced tool
call), penalties, logit_bias, min_p, min_tokens and logprobs: each draft row gets the sampler state plain decoding would
have at that position (grammar rows the bitmask of their walked state, applied in the device sampler; the CPU still
fills xgrammar's mask), and requests with grammar host work learn their own round costs, so the gate backs off when
drafting doesn't pay. Output is identical with speculation on and off (greedy, and
seeded sampling). The gate picks how many of the drafter's 7 drafts to
verify (a stopping rule over widths 1..7) from learned costs, in plain steps (~3.7 ms): drafter 0.5, verify fit 0.9;
samples taken while a CUDA graph was captured are not learned. It keeps speculation from being slower than plain
decode. On real traffic (first ~8 h after the change) it averaged ~3.8 tokens per round. Batched steps run plain.
`QW_SPEC=0` turns it off.

## Speculation with concurrent requests (2026-12-10)

Up to 4 decoding requests now speculate together: one batched drafter round, one verify of B x n rows (B x n <= 16, so
every kernel keeps the T <= 16 configuration whose rows equal each row alone), one commit. A request with `spec: false`
rides along with no drafts. Aggregate decode tok/s on distinct code prompts, greedy (sum of each request's
(tokens - 1) / decode time; 1-4 concurrent "write a Python function that ..." prompts, 384 tokens),
3 runs each, canary on the production server:

| concurrent requests | before (spec off when > 1) | now |
|---|---|---|
| 1 | 667-677 (spec on) | 924-1012 (code row alone: 978-980) |
| 2 | 465-475 | 1222-1327 |
| 3 | 630-642 | 1472-1558 |
| 4 | 763-774 | 1636-1655 |

Outputs of every request equal the same group decoded with `spec: false` (tests/gpu_spec.py step 3: code, json_schema,
seeded + presence + logprobs, min_tokens and a `spec: false` request in every rotation at B = 2, 3, 4). Two requests
arriving 0.15-0.5 s apart: 1183-1691 summed; a code request next to one the drafter cannot help: 1138-1143. The
decode_http batch rows (story prompts, now speculating): 604 / 765 / 953 at B = 2 / 3 / 4.

## Concurrency (`tests/gpu_concurrency.py`, batch of up to 4)

18–20 pairs per run (last run 2026-12-05, after the decode work) of a long request (~34k / 60k tokens) running alongside
another (~17k / 20k / 34k), each compared with the same request alone: every answer kept all 8 planted codes, with no text from the other request and no junk. The request that
joins a running decode sometimes words its answer differently than alone (a batch rounds differently from one row, which
can flip a greedy near-tie), so the check is on content, not exact text.

## Prefill and time to first token

| case | result |
|---|---|
| 6.2k / 12.7k / 25k / 54k-token prompt, cold (HTTP, 12-09) | 0.44 / 0.90 / 1.72 / 3.60 s (14.2k-14.8k tok/s) |
| 134k / 233k / 534k-token prompt, cold (HTTP, 12-09) | 9.05 / 16.0 / 37.9 s (14.8k / 14.6k / 14.1k tok/s) |
| 962k-token prompt (HTTP, 12-09) | 71.4 s (~13.5k tok/s) |
| same rows before the 12-09 prefill work (6.2k / 12.7k / 25k / 54k; 134k / 233k / 534k; 962k) | 0.49 / 0.96 / 1.87 / 4.07; 10.8 / 20.5 / 58.6; 135 s |
| 178k-token prompt (release gate, 12-09) | 13 s (19 s on 12-08) |
| 1M needle test, 8 prompts of ~1.03M tokens (HTTP, 12-09) | 78 s each (~13.2k tok/s), 8/8 found |
| 1M needle test, 8 prompts of ~942k tokens (12-04) | 136 s each, 8/8 found |
| 54k / 234k-token prompt, cold (12-04/05) | 5.5 s (~9.8k tok/s) / 24.5 s (~9.6k tok/s) |
| 16.7-megapixel image (65,536 patches), TTFT | 5.1–5.4 s (document / noise image, 12-09; 5.4–11.3 s before) |

Measured 2026-12-09 over HTTP on the production server (a canary of the release build, random-word prompts as in
tests/gpu_decode_http.py, PLE table in the page cache; single runs, a few percent of noise, real traffic may share the
GPU). Since 2026-12-10 startup compiles every kernel variant long contexts and rare samplers reach (76 on this build;
~40 s the first start after a kernel change, 0.6 s from the compile cache), so no request compiles mid-serving:
an 8.2k-token chat with 43 tools that took 6.1 s on its first run (3 indexer-scan compiles) now takes 0.8-1.4 s cold.
What changed (`QW_PROF_PREFILL=1` logs the GPU time of every prefill stage per chunk; the chunk at ~897k went from
~819 ms to ~314 ms, a short-context chunk from ~271 to ~250 ms):
- The indexer's top-512 selection for prefill chunks no longer writes a [rows, groups] int64 sort key per pair and runs
  torch.topk over it (at ~880k: 98 ms of scoring + ~430 ms of topk / sort per chunk). `qsa.select_prefill` scores
  every 12th group to get each row's lower bound (at least 512 groups score that much), scores all groups once keeping
  only the keys above the bound (~6k per row), and picks the 512 largest with a radix select (at ~897k: 66 + 8 + 4 ms
  per chunk). Same ids bit for bit: every prefill selection of a canary sweep up to 962k was compared with the old
  path (4,660 calls, 0 rows differ), and first-token top-20 logprobs of 1k / 32k / 160k prompts equal the previous
  build's exactly.
- MoE prefill: the routing weights are applied in the w2 kernel's epilogue (the same two fp32 products torch did, so
  the same bits), which drops a 268 MB elementwise pass per layer at 4k rows; 2 pipeline stages and a 128-wide w2 tile
  (sweep on the serving GPU, `tests/kbench.py`: 2.65 -> 1.86 ms per layer at 4k rows, bit-identical).
- DeltaNet prefill scan: 16 value columns per program (256 programs instead of 128), ~4% faster, same bits.

## Prefix cache (multi-turn chats)

Next turn (+~1.9k new tokens) of a chat whose history is cached. Restored output equals a cold prefill over the same
chunk boundaries (logits and greedy tokens).

| history | cold prefill | from the GPU-parked state | from the SSD cache |
|---|---|---|---|
| 54k tokens | 5.5 s (4.1 s on 12-09) | 0.30 s TTFT | 0.43 s TTFT |
| 234k tokens | 24.5 s (20.5 s on 12-09) | 0.31 s TTFT | 0.70 s TTFT |

## Release gate and long context

| test | result |
|---|---|
| 16.7 MP image, then a document image read, then `json_schema` right after | pass (document read correctly, valid JSON) |
| ~178k prompt with 6 × ~20k queued behind it | all 200, last done at 19 s (12-09; 30 s before), 0 restarts |
| 1M needle: 8 prompts of ~1.03M tokens (HTTP, 12-09; ~942k on 12-04), needle at depths 6–94% | 8/8 (lowest free VRAM 1.60 GiB) |
| VIP request while a 60k prefill runs | VIP done first; the running prefill is never paused |
| peak VRAM with the 1M-token pool allocated | 27.1 GiB allocated, ≥ 2.0 GiB free throughout |
| lowest free VRAM (nvidia-smi, 250 ms polls) during a 962k-token prefill, 12-09 | 1.42 GiB (1.26 GiB on the build before) |

## Quality

| test | result |
|---|---|
| GSM8K, first 100 test questions, greedy, thinking off | 99/100 |
| tool calls (8 prompts, `tool_choice: auto`), thinking off / on | 8/8 / 8/8 |
| long-range recall: a code word in 4 number-dense 60k documents and 2 prose 200k documents (HTTP) | 6/6 |
| `ref.py` (fp32 reference) vs transformers `qwen4_moe`, 6 prompts | max per-layer rel. error 1.1e-6, logit KL ≤ 1.2e-6, top-1 100% |
| NVFP4 checkpoint (+ FP8 PLE) vs Qwen's BF16, 6 prompts, teacher-forced | mean KL 0.469, median 0.049, top-1 84.0% |
| same with the edit on both sides | mean KL 0.472, median 0.044, top-1 82.3% |

Most of the NVFP4 drift comes from the checkpoint's 4-bit experts (BF16 experts: mean KL 0.234 / top-1 88.7%; Qwen's FP8
scheme: 0.287 / 88.0%), but these 6 prompts are very sensitive: a perturbation below BF16 rounding already gives
0.085–0.15 / 90–94%. FP8 experts in the 12 most sensitive layers (+4.2 GB) only reach 0.405 / 84.9%. Our own FP8 dense
weights and 4-bit K/V add drift on top, measured on CPU against `ref.py` in `tests/test_model_kv.py`.

## PLE n-gram table on the SSD (CPU gather, measured on CPU)

| gather | cold (pages not cached) | warm |
|---|---|---|
| 8k tokens of prose / code | 0.69 s / 1.34 s | 0.02 s |
| 128k tokens of prose / code | 2.4 s / 16.0 s (SSD-bound, ~53k random reads/s) | 0.38 s |

The next chunk's rows are prefetched while the current chunk runs, so a warm cache costs almost nothing; cold code-like
text can bound prefill near ~7.7k tok/s on this SSD. Holding the table in RAM (20.5 GB) would remove the cold case.
