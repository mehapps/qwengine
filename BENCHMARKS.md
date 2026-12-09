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
| 1 request, short context, HTTP, spec off | 277–282 |
| 1 request after a 15k / 134k / 534k / 962k prompt, HTTP, spec off | 261 / 261–276 / 253 / 259 |
| same with `min_tokens` (device-sampled since 12-09) | 281 short / 263 at 15k / 257 at 134k |
| 962k prompt, another run, plain / `min_tokens` | 245 / 241 |
| same, 12-08 (short / 2k / 15k / 134k / 534k / 962k) | 242–247 / 212 / 196 / 189 / 168 / 172 |
| batch of 2 / 3 / 4 (aggregate, HTTP, 512 tokens each; 12-09) | 461 / 627 / 763 |
| 4 concurrent requests through the HTTP server (574 tokens incl. prefill; 12-09) | 321 |
| batch and concurrent rows on 12-08 / before the 12-08 decode work | 389, 512, 608 / 314 ; 331, 409, 478 / 257 |
| before the 12-05 kernel work (engine level): 1 request short / after 128k / batch 2, 3, 4 / 4 concurrent HTTP | 120.6 / 107.2 / 205 / 276 / 329 / 174 |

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
| code (320 tokens) | 269 tok/s | 498 tok/s (1.85x) | 4.78 | 70% |
| prose (148 tokens) | 272 tok/s | 273 tok/s (1.01x) | 1.07 | 35% |
| tools offered, `tool_choice` auto (65 tokens) | 284 tok/s | 319 tok/s (1.12x) | 1.59 | 71% |
| json_schema, greedy (77 tokens) | 273 tok/s | 292 tok/s (1.07x) | 1.35 | 79% |
| json_schema, seeded T 0.8 (88 tokens) | 276 tok/s | 271 tok/s (0.98x) | 1.13 | 56% |
| forced tool call (56 tokens) | 285 tok/s | 315 tok/s (1.10x) | 1.44 | 94% |
| presence_penalty 1.5, seeded T 0.7 (320 tokens) | 228 tok/s | 251 tok/s (1.10x) | 2.64 | 62% |
| logprobs, top 3 (200 tokens) | 289 tok/s | 543 tok/s (1.88x) | 5.13 | 74% |

Measured 2026-12-09 on the build with device sampling for grammar, logprobs and min_tokens (first run after a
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

## Concurrency (`tests/gpu_concurrency.py`, batch of up to 4)

18–20 pairs per run (last run 2026-12-05, after the decode work) of a long request (~34k / 60k tokens) running alongside
another (~17k / 20k / 34k), each compared with the same request alone: every answer kept all 8 planted codes, with no text from the other request and no junk. The request that
joins a running decode sometimes words its answer differently than alone (a batch rounds differently from one row, which
can flip a greedy near-tie), so the check is on content, not exact text.

## Prefill and time to first token

| case | result |
|---|---|
| 6.2k / 12.7k / 25k / 54k-token prompt, cold (HTTP, 12-09) | 0.49 / 0.96 / 1.87 / 4.07 s (12.6k-13.5k tok/s) |
| 134k / 233k / 534k-token prompt, cold (HTTP, 12-09) | 10.8 / 20.5 / 58.6 s (12.4k / 11.4k / 9.1k tok/s) |
| 962k-token prompt (HTTP, 12-09) | 135 s (~7.1k tok/s) |
| 178k-token prompt (release gate, 12-08) | 19 s |
| 1M needle test, 8 prompts of ~942k tokens (12-04) | 136 s each, 8/8 found |
| 54k / 234k-token prompt, cold (12-04/05) | 5.5 s (~9.8k tok/s) / 24.5 s (~9.6k tok/s) |
| 16.7-megapixel image (65,536 patches), TTFT | 5.4–11.3 s (document / noise image, two runs) |

The 12-09 prefill rows ran with the PLE table already in the page cache (read at startup since 12-09); the older
rows may have read part of it from the SSD, which likely explains most of the difference (prefill code is unchanged).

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
| ~178k prompt with 6 × ~20k queued behind it | all 200, last done at 30 s, 0 restarts |
| 1M needle: 8 prompts of ~942k tokens, needle at depths 6–94% | 8/8 |
| VIP request while a 60k prefill runs | VIP done first; the running prefill is never paused |
| peak VRAM with the 1M-token pool allocated | 27.1 GiB allocated, ≥ 2.0 GiB free throughout |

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
