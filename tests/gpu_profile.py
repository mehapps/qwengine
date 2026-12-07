"""GPU profile (one window, ~6-10 min with a warm Triton cache): where prefill and decode time goes. Stop prod first.
  1. engine load + warm-up (timed: the first run on a machine also compiles every kernel, later runs load the cache)
  2. prefill 8k: tok/s with the PLE table's pages evicted (cold SSD reads) and again warm (no profiler), then the
     same 8k chunk loop under torch.profiler
  3. decode after ~100 tokens: graph == eager for 32 greedy tokens (fails the script if not), graph and eager tok/s,
     64 graph and 32 eager steps under torch.profiler (eager shows the per-kernel launch cost the graph removes).
     Every decode here is prod's plain step for a `spec: false` greedy request (Engine.decode_step -> spec.Runner.step
     -> _plain -> Engine._step_k -> Decoder.step: the B-row graph, device sampler, one event sync); the drafter is
     loaded as in prod (QW_SPEC defaults on) but no request speculates, so a step is one token
  4. prefill QW_PROF_LONG (131072) tokens under torch.profiler (PLE pages evicted first: cold), then decode after
     it: graph and eager tok/s, 64 graph steps under torch.profiler
  3b. batched decode (spec off, as 3): 4 different prompts, B = 1..4 rows per step (graphs), aggregate tok/s per
     B; and batch invariance: one prompt in all 4 slots vs alone, greedy tokens equal and the first step's max |logit
     diff|
  5. decode tile sweep: fp8.gemm at T = 1 on the decode shapes (the fused projections included), each tile candidate
     timed in a CUDA graph of 100 calls -> µs and GB/s of weight read (picks fp8.tiles for small T: by N only); the
     same for the MoE decode GEMVs (moe.pairs, moe.GEMV candidates) at T = 1 and T = 16 on layer 20's experts
Each profiled region prints: wall time; GPU busy time (union of kernel intervals) and the GPU idle rest, i.e. host-side
gaps; host sync calls and graph launches by name; the top kernels by GPU time; the top host ops by self CPU time.
Chrome traces (chrome://tracing or ui.perfetto.dev) go to QW_PROF_DIR (default prof/, gitignored).
Env: QW_MODEL, QWEN_EDIT (as prod), QW_CACHE_DIR (a scratch dir is fine).
Run: PATH=$PWD/.venv/bin:$PATH python tests/gpu_profile.py"""
import collections
import os
import sys
import time

os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')  # as server.py (prod)
import torch  # noqa: E402
from torch.autograd import DeviceType  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import engine  # noqa: E402
from gpu_window_a import GiB, filler  # noqa: E402

DIR = os.environ.get('QW_PROF_DIR', os.path.join(ROOT, 'prof'))
LONG = int(os.environ.get('QW_PROF_LONG', 131072))
SYNCS = ('cudaStreamSynchronize', 'cudaDeviceSynchronize', 'cudaEventSynchronize', 'cudaMemcpy', 'cudaGraphLaunch',
         'cudaMemcpyAsync')


def fail(msg):
    print(f'\nGPU PROFILE FAILED: {msg}', flush=True)
    sys.exit(1)


def busy_us(iv):
    """Length of the union of [start, end) intervals (µs)."""
    tot, end = 0.0, -1.0
    for a, b in sorted(iv):
        if b > end:
            tot += b - max(a, end)
            end = b
    return tot


def region(name, fn, steps=1):
    """fn() under torch.profiler; prints the breakdown (per step when steps > 1) and saves a chrome trace."""
    torch.cuda.synchronize()
    with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
        t0 = time.perf_counter()
        out = fn()
        torch.cuda.synchronize()
        wall = (time.perf_counter() - t0) * 1e6
    ev = prof.events()
    kern = [e for e in ev if e.device_type == DeviceType.CUDA]
    busy = busy_us([(e.time_range.start, e.time_range.end) for e in kern])
    calls = collections.Counter(e.name for e in ev if e.name in SYNCS)
    per = f' per step (x{steps})' if steps > 1 else ''
    print(f'\n== {name}: wall {wall / steps / 1e3:.3f} ms{per}, GPU busy {busy / steps / 1e3:.3f} ms '
          f'({busy / wall:.0%}), GPU idle (host gaps) {(wall - busy) / steps / 1e3:.3f} ms; '
          f'kernels {len(kern) / steps:.0f}{per}; calls{per}: ' +
          ', '.join(f'{k} {v / steps:g}' for k, v in sorted(calls.items())), flush=True)
    by = collections.defaultdict(lambda: [0.0, 0])
    for e in kern:
        b = by[e.name[:90]]
        b[0] += e.time_range.end - e.time_range.start
        b[1] += 1
    print(f'   top kernels by GPU time{per}:  ms   share  count  avg µs')
    for k, (t, n) in sorted(by.items(), key=lambda kv: -kv[1][0])[:25]:
        print(f'   {t / steps / 1e3:9.3f}  {t / max(busy, 1e-9):5.1%}  {n / steps:5g}  {t / n:7.1f}  {k}')
    print(f'   top host ops by self CPU time{per}:  ms  count')
    cpu = [a for a in prof.key_averages() if a.self_cpu_time_total > 0]
    for a in sorted(cpu, key=lambda a: -a.self_cpu_time_total)[:15]:
        print(f'   {a.self_cpu_time_total / steps / 1e3:9.3f}  {a.count / steps:5g}  {a.key[:90]}')
    os.makedirs(DIR, exist_ok=True)
    path = os.path.join(DIR, name.replace(' ', '_') + '.json')
    prof.export_chrome_trace(path)
    print(f'   trace: {path}', flush=True)
    return out


def evict_ple(eng):
    """Drop the PLE table's shard files from the page cache (no root needed): the next prefill reads them cold."""
    for fd in set(eng.model.ple_table.fd):
        os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)


def start(eng, ids, max_tokens, spec=None):
    """spec=False: a `spec: false` request (decodes run prod's plain step, not speculative rounds)."""
    r = eng.request(None, max_tokens=max_tokens, prompt_ids=ids, temperature=0, spec=spec)
    eng.start(r)
    return r


def prefill(eng, r):
    while not eng.prefill_chunk(r):
        pass
    torch.cuda.synchronize()


def decode(eng, r, n):
    """n decode steps of r (done cleared: an early EOS doesn't end a timing loop) -> seconds."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        r.done = False
        eng.decode_step([r])
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def batched(eng, tok):
    """3b: aggregate decode tok/s at B = 1..4 (distinct prompts, one slot each), then batch invariance."""
    def launch(prompts):
        rs = []
        for k, ids in enumerate(prompts):
            r = start(eng, ids, 4096, spec=False)
            prefill(eng, r)
            eng.to_decode(r, k)
            rs.append(r)
        return rs

    rs = launch([filler(tok, 100 + 7 * k, 10 + k) for k in range(4)])
    for B in (1, 2, 3, 4):
        decode_rows(eng, rs[:B], 8)  # (captures this B's graph)
        n = 64
        dt = decode_rows(eng, rs[:B], n)
        print(f'3b batched decode B={B}: {B * n / dt:.1f} tok/s aggregate ({dt / n * 1e3:.2f} ms per step)', flush=True)
    for r in rs:
        eng.finish(r)
    ids, runs = filler(tok, 120, 20), []
    for B in (1, 4):  # the same prompt alone, then in all 4 slots: same positions, same tokens fed
        rs = launch([ids] * B)
        decode_rows(eng, rs, 1)
        lg = eng.dec.lg[:B].clone()
        decode_rows(eng, rs, 31)
        runs.append((lg, [r.out[:33] for r in rs]))
        for r in rs:
            eng.finish(r)
    (l1, (o1,)), (l4, o4) = runs
    print(f'3b batch invariance: greedy rows of B=4 == alone for {sum(o == o1 for o in o4)}/4 (33 tokens); first '
          f'batched step max |logit diff| vs alone {(l4 - l1).abs().max().item():.3g}', flush=True)


def decode_rows(eng, rs, n):
    """n batched decode steps of rs (done cleared) -> seconds."""
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n):
        for r in rs:
            r.done = False
        eng.decode_step(rs)
    torch.cuda.synchronize()
    return time.perf_counter() - t0


def graph_us(fn, calls=100):
    """µs per fn() call, timed as CUDA graph replays (no launch gaps)."""
    fn()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(calls):
            fn()
    g.replay()
    torch.cuda.synchronize()
    t = time.perf_counter()
    for _ in range(5):
        g.replay()
    torch.cuda.synchronize()
    return (time.perf_counter() - t) / (5 * calls) * 1e6


L2_BYTES = 128 << 20  # >= the 5090's L2 (96 MB): sweeps cycle through this much weight so reads come from DRAM


def moe_sweep(eng):
    from kernels import moe
    W = eng.model.E[20].k
    mb = 8 * (W['w13'][0].numel() + W['s13'][0].numel() + W['w2'][0].numel() + W['s2'][0].numel()) / 1e6
    cands = [moe.GEMV, (8, 256, 32, 256, 4, 4), (16, 256, 32, 256, 4, 4), (8, 512, 32, 256, 4, 4),
             (8, 256, 16, 256, 4, 4), (8, 256, 64, 256, 4, 4), (8, 256, 32, 512, 4, 4), (8, 256, 32, 256, 8, 8),
             (4, 256, 32, 256, 2, 4)]
    print(f'\n5 MoE decode sweep (moe.pairs, 8 random experts per token, {mb:.1f} MB at T = 1; L2 holds ~1/4 of a '
          f'layer\'s experts, so expect some hits): GEMV tiles (BN13, BK13, BN2, BK2, warps13, warps2): µs at T = 1 / '
          f'GB/s, µs at T = 16; first = moe.GEMV')
    base, t1 = moe.GEMV, {}
    for T in (1, 16):
        x = torch.randn(T, 2048, device='cuda').bfloat16()
        # distinct experts per call, cycled past L2 (as decode: each layer's experts come from DRAM)
        idxs = [torch.stack([torch.randperm(256, device='cuda')[:8] for _ in range(T)]).int() for _ in range(32)]
        for c in cands:
            moe.GEMV = c
            it = iter(range(1 << 30))
            us = graph_us(lambda: moe.pairs(x, idxs[next(it) % 32], W))
            if T == 1:
                t1[c] = us
            else:
                print(f'   {str(c):28} {t1[c]:7.1f} µs {mb * 1e3 / t1[c]:5.0f} GB/s   T=16 {us:7.1f} µs', flush=True)
    moe.GEMV = base


def gemv_sweep():
    from kernels import fp8
    shapes = {'dn qkv|z|a|b': (12352, 2048), 'qsa q|k|v': (9216, 2048), 'dn out': (2048, 4096),
              'shared gu': (1024, 2048), 'shared down': (2048, 512), 'idx qk (bf16)': (640, 2048),
              'router|gate (bf16)': (257, 2048), 'lm_head 64k rows': (65536, 2048)}
    cands = [(1, 4, 512, 4), (16, 32, 256, 4, 4), (16, 32, 128, 4, 4), (16, 64, 256, 4, 4), (16, 32, 256, 4, 3),
             (16, 64, 128, 4, 4), (16, 32, 512, 4, 3), (16, 32, 256, 8, 4)]
    print('\n5 GEMM sweep (T = 1): µs per call / GB/s; tiles (BT, BN, BK, warps[, stages]), BN < 16 = GEMV; '
          '* = fp8.tiles(1, N)', flush=True)
    print('   ' + ' ' * 18 + ''.join(f'{str(c[1:]):>16}' for c in cands))
    x = torch.randn(1, 8192, device='cuda').bfloat16()
    for name, (N, K) in shapes.items():
        w = torch.randn(N, K, device='cuda')
        q, s = (w.bfloat16(), None) if 'bf16' in name else (w.to(torch.float8_e4m3fn), torch.ones(N, device='cuda'))
        del w
        qs = [q] + [q.clone() for _ in range(-(-L2_BYTES // q.nbytes))]  # cycled: each call reads from DRAM
        out, cells = torch.empty(1, N, device='cuda').bfloat16(), []
        for c in cands:
            it = iter(range(1 << 30))
            try:
                us = graph_us(lambda: fp8.gemm(x[:, :K], qs[next(it) % len(qs)], s, out, tile=c))
            except Exception:  # (a tile over the shared memory limit)
                cells.append('n/a')
                continue
            cells.append(f'{us:7.1f}/{N * K * q.element_size() / us / 1e3:5.0f}{"*" if c == fp8.tiles(1, N) else " "}')
        print(f'   {name:18}' + ''.join(f'{c:>16}' for c in cells), flush=True)
        del qs


def main():
    t0 = time.time()
    eng = engine.Engine('cuda', cache_dir=None)  # no disk tier, no parked states: every prefill here runs cold
    eng.park_auto = 0
    if eng.dec is None:
        fail('no kernel path (QW_KERNELS=0 or kernels not importable)')
    print(f'engine up in {time.time() - t0:.0f} s, kernels: {eng.model.kernels}', flush=True)
    print(f'1 warm-up {eng.warmup():.1f} s ({len(eng.dec.graphs)} decode graphs captured)', flush=True)
    tok = eng.tok

    # 2. prefill 8k
    ids = filler(tok, 8192, 2)
    for cold in (True, False):
        if cold:
            evict_ple(eng)
        r = start(eng, ids, 1)
        t = time.perf_counter()
        prefill(eng, r)
        print(f'2 prefill 8192: {8192 / (time.perf_counter() - t):.0f} tok/s ({"cold" if cold else "warm"} PLE '
              f'pages, no profiler)', flush=True)
        eng.finish(r)
    r = start(eng, ids, 1)
    region('prefill 8k', lambda: prefill(eng, r))
    eng.finish(r)

    # 3. decode short: graph == eager, tok/s, profile
    ids = filler(tok, 100, 1)
    outs = {}
    for graph in (True, False):
        eng.dec.graph = graph
        r = start(eng, ids, 4096, spec=False)
        prefill(eng, r)
        eng.to_decode(r, 0)
        decode(eng, r, 32)
        outs[graph] = list(r.out[:33])
        n = 256 if graph else 64
        mode = 'graph' if graph else 'eager'
        print(f'3 decode after 100 tokens, {mode}: {n / decode(eng, r, n):.1f} tok/s', flush=True)
        region(f'decode short {mode}', lambda: decode(eng, r, 64 if graph else 32), steps=64 if graph else 32)
        eng.finish(r)
    eng.dec.graph = True
    if outs[True] != outs[False]:
        fail(f'graph decode != eager decode (greedy, 33 tokens): {outs[True]} vs {outs[False]}')
    print('3 graph decode == eager decode for 32 greedy tokens (+ the first): ok', flush=True)

    batched(eng, tok)

    # 4. long prefill, decode after it
    ids = filler(tok, LONG, 2)
    evict_ple(eng)
    r = start(eng, ids, 1024, spec=False)  # as gpu_decode_http's long case (spec off: no drafter taps)
    t = time.perf_counter()
    region(f'prefill {LONG // 1024}k', lambda: prefill(eng, r))
    print(f'4 prefill {LONG}: {LONG / (time.perf_counter() - t):.0f} tok/s (incl. profiler overhead and trace '
          f'export)', flush=True)
    eng.to_decode(r, 0)
    decode(eng, r, 4)  # (captures this context's indexer bucket)
    print(f'4 decode after {LONG}, graph: {128 / decode(eng, r, 128):.1f} tok/s', flush=True)
    region(f'decode {LONG // 1024}k graph', lambda: decode(eng, r, 64), steps=64)
    eng.dec.graph = False
    print(f'4 decode after {LONG}, eager: {32 / decode(eng, r, 32):.1f} tok/s', flush=True)
    eng.dec.graph = True
    eng.finish(r)
    gemv_sweep()
    moe_sweep(eng)
    free, total = torch.cuda.mem_get_info()
    print(f'\nVRAM: peak allocated {torch.cuda.max_memory_allocated() / GiB:.2f} GiB, free {free / GiB:.2f} of '
          f'{total / GiB:.2f} GiB; decode graphs '
          f'{sorted((k for k, g in eng.dec.graphs.items() if g is not None), key=str)}, '
          f'failed captures {sorted((k for k, g in eng.dec.graphs.items() if g is None), key=str)}')
    print(f'GPU PROFILE DONE in {(time.time() - t0) / 60:.1f} min')


if __name__ == '__main__':
    main()
