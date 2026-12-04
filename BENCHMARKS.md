# Benchmarks

Measured 2026-12-04 on one RTX 5090 (32 GB, sm_120), a 6-core host with 30 GB RAM and an NVMe SSD; torch 2.15.0+cu132,
Triton 3.9. Model: Qwen4-35B-A3B, RadixArk NVFP4 build (4-bit routed experts) with OpenUncensored's edit applied at
runtime, defaults from `ARCHITECTURE.md` (FP8 dense weights, 4-bit K/V cache, PLE table mmapped from the SSD, CUDA-graph
decode, no speculative decoding yet). Single runs, greedy unless noted: expect a few percent of noise.
Scripts: `tests/gpu_profile.py`, `tests/gpu_window_a.py`, `tests/gpu_window_b.py`, and the release gate.

## Decode (tok/s)

| case | tok/s |
|---|---|
| 1 request, short context (after 100 tokens) | 120.6 |
| 1 request, after a 128k prompt | 107.2 |
| batch of 2 / 3 / 4 (aggregate, engine level) | 205.4 / 275.8 / 329.1 |
| 4 concurrent requests through the HTTP server (574 tokens incl. prefill) | 174 |

A batch of 4 gives the same greedy tokens as each request alone (4/4, identical first-step logits). Graph decode equals
eager decode token for token. No speculative decoding yet (planned: DFlash2).

## Prefill and time to first token

| case | result |
|---|---|
| 54k-token prompt, cold | 5.5 s (~9.8k tok/s) |
| 234k-token prompt, cold | 24.5 s (~9.6k tok/s) |
| 178k-token prompt (release gate) | 19 s |
| ~942k-token prompt (1M needle test) | 136 s (~6.9k tok/s) |
| 8k-token prompt | 2.3 s (~3.6k tok/s; fixed costs dominate short prompts) |
| 16.7-megapixel image (65,536 patches), TTFT | 5.4–11.3 s (document / noise image, two runs) |

## Prefix cache (multi-turn chats)

Next turn (+~1.9k new tokens) of a chat whose history is cached. Restored output equals a cold prefill over the same
chunk boundaries (logits and greedy tokens).

| history | cold prefill | from the GPU-parked state | from the SSD cache |
|---|---|---|---|
| 54k tokens | 5.5 s | 0.30 s TTFT | 0.43 s TTFT |
| 234k tokens | 24.5 s | 0.31 s TTFT | 0.70 s TTFT |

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
| `ref.py` (fp32 reference) vs transformers `qwen4_moe`, 6 prompts | max per-layer rel. error 1.1e-6, logit KL ≤ 1.2e-6, top-1 100% |
| NVFP4 checkpoint (+ FP8 PLE) vs Qwen's BF16, 6 prompts, teacher-forced | mean KL 0.469, median 0.049, top-1 84.0% |
| same with the edit on both sides | mean KL 0.472, median 0.044, top-1 82.3% |

The NVFP4 drift comes from the checkpoint's 4-bit experts (being investigated: `oracle/ablate.py`). Our own FP8 dense
weights and 4-bit K/V add drift on top of it, measured on CPU against `ref.py` in `tests/test_model_kv.py`.

## PLE n-gram table on the SSD (CPU gather, measured on CPU)

| gather | cold (pages not cached) | warm |
|---|---|---|
| 8k tokens of prose / code | 0.69 s / 1.34 s | 0.02 s |
| 128k tokens of prose / code | 2.4 s / 16.0 s (SSD-bound, ~53k random reads/s) | 0.38 s |

The next chunk's rows are prefetched while the current chunk runs, so a warm cache costs almost nothing; cold code-like
text can bound prefill near ~7.7k tok/s on this SSD. Holding the table in RAM (20.5 GB) would remove the cold case.
