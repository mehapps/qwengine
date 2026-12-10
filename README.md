# qwengine

A single-GPU inference server for [Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), written in PyTorch +
Triton for one RTX 5090 (sm_120, 32 GB). It serves an OpenAI-compatible API: `/v1/chat/completions`,
`/v1/completions` and a stateless `/v1/responses` (the whole conversation in `input`; no stored responses).

- Text + full-resolution images (up to 16.7 MP, no downscaling), tool calls, reasoning effort, `json_schema` /
  `json_object` (xgrammar), logprobs, `n`, stop strings, streaming
- 1M tokens of context on one 32 GB card: the routed experts stay 4-bit (NVFP4), dense weights run in FP8, and the
  10 sparse-attention layers keep a paged 4-bit K/V cache (~6 GiB at 1M). The 20B-parameter n-gram (PLE) table is
  read from an mmapped file by the CPU, so it costs no VRAM
- Prefix cache with GPU-parked states and an SSD tier, so multi-turn agent sessions restore their history instead of
  re-reading it (a 234k-token chat's next turn starts in ~0.3 s)
- Continuous batching (up to 4 sequences), priority queueing without pausing running work, preemption between
  prefill chunks
- CUDA-graph decode with on-device sampling; kernels for Gated DeltaNet, the sparse-attention indexer, NVFP4 MoE,
  FP8 GEMV and the hyper-connection mixes
- Optional runtime weight edit (`QWEN_EDIT`): applies a low-rank output projection such as OpenUncensored's
  abliteration (`edit.pt`) on top of the quantized weights, exactly and without requantizing

Speed on one 5090: ~310 tok/s single-stream decode at short context (spec off), ~285 at 128k, ~240-260 at 1M; with
DFlash2 speculative decoding on code ~980 tok/s for one request and ~1,200-1,300 / ~1,450-1,550 / ~1,630-1,650 tok/s
aggregate for 2 / 3 / 4 concurrent requests; prefill ~14-15k tok/s up to 534k, a ~960k-token prompt in ~71 s. Full
numbers in [BENCHMARKS.md](BENCHMARKS.md).

Status: runs in production on one machine. Tuned for one GPU model; expect work to run elsewhere.

## Run

Needs the [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) checkpoint (weights
are not in this repo).

```bash
uv venv .venv && uv pip install --python .venv -r deploy/requirements.lock \
    --extra-index-url https://download.pytorch.org/whl/cu132
QW_MODEL=/path/to/Qwen4-35B-A3B-NVFP4 PATH=$PWD/.venv/bin:$PATH python server.py   # http://127.0.0.1:30000/v1
```

Triton needs a C compiler at first use; without gcc, `ziglang` (in the lock) can stand in as `cc` (see
`deploy/Dockerfile`). Or in Docker: build `deploy/Dockerfile`, then see `deploy/compose.example.yaml`.

Main settings (env): `QW_MODEL`, `QW_HOST`, `QW_PORT`, `QW_SERVED` (model id, default `qwen4-35b-a3b`), `QW_MAX_CTX`,
`QW_MAX_BATCH`, `QW_CACHE_DIR`, `QW_CACHE_GB`, `QWEN_EDIT` (path to an `edit.pt`; unset = stock weights). The full
list of `QW_*` settings and their defaults is at the top of `server.py`, `engine.py`, `kvpool.py` and `model.py`.

## Layout

`server.py` (API, scheduler) → `engine.py` (requests, prefix cache, snapshots) → `model.py` (weights, forward,
CUDA-graph decoder) → `kernels/` (Triton). `kvpool.py` holds the paged K/V and the disk tier, `chat.py` / `grammar.py`
the Qwen4 chat format, tool parsing and constrained decoding, `vision_pre.py` the image preprocessing. `ref.py` is an
fp32 reference forward used as the oracle for every kernel; `oracle/` checks it against transformers and the BF16
checkpoint. Design: [ARCHITECTURE.md](ARCHITECTURE.md). Tests: `tests/test_*.py` run on CPU (kernels under
`TRITON_INTERPRET=1`), `tests/gpu_*.py` need the GPU, `tests/compile_sm120.py` compiles every kernel for sm_120
without one.

## License

Apache-2.0. Qwen4-35B-A3B is by the Qwen team (Apache-2.0). Third-party code and credits are listed in
[NOTICE](NOTICE).
