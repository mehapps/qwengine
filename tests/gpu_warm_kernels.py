"""Model.warm_kernels is complete: after it, the real kernel paths at every prod shape class compile nothing. A stand-in
model (random weights of the real shapes: one DeltaNet layer, QSA layers 3 / 7 / 11 / 39) with the 1M-context page
table width runs warm_kernels, then sweeps Model._k_qsa (prefill chunks of 1..1000 rows at group counts 513..1M,
decode / verify / batched verify of every B x n at every indexer bucket; shapes as Model.forward / Decoder._body pass
them), Model._k_deltanet prefill (1..1100 rows), ple.accepted (n 2..16) and sample.process (Decoder._sample's flag
mixes), and fails on any Triton compile (or disk load) outside kernels/fp8.py (the GEMMs: the prompt warm-up's job).
Prints warm_kernels' count and time (a fresh TRITON_CACHE_DIR: compiles; a used one: disk loads). The stand-in's
select_prefill may log overflow retries past 65k groups (its one-page pool repeats keys; prod's warm-up doesn't).
VRAM: < 600 MB with the CUDA context (allocator capped at 200 MB, small stack limit; prints the process's).
QW_WARM_BUDGET_S=s: exit 3 once a compile ends past s seconds (rerun to resume: what compiled is in the disk cache),
to keep each GPU process short.
Run: TRITON_CACHE_DIR=<fresh dir> PATH=$PWD/.venv/bin:$PATH python tests/gpu_warm_kernels.py"""
import ctypes
import glob
import os
import sys
import tempfile
import time
from collections import Counter
from types import SimpleNamespace

os.environ.setdefault('TRITON_CACHE_DIR', tempfile.mkdtemp(prefix='qw-triton-'))
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
import torch  # noqa: E402

torch.cuda.init()
torch.zeros(1, device='cuda')
ctypes.CDLL(glob.glob(os.path.dirname(torch.__file__) + '/../nvidia/cu*/lib/libcudart.so*')[0]).cudaDeviceSetLimit(
    0, 32)  # (per-thread stack reservation: a ~370 MB process instead of ~530; kernels needing more grow it)
torch.cuda.set_per_process_memory_fraction(200 * 2**20 / torch.cuda.get_device_properties(0).total_memory)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import model  # noqa: E402
from model import GROUP, HID, QSA, VMAX, BSPEC_WIDTHS, JIT  # noqa: E402

DEV = torch.device('cuda')
CACHE = os.environ['TRITON_CACHE_DIR']
BUDGET = float(os.environ.get('QW_WARM_BUDGET_S', 0))
POOL_N = (1 << 20) // 256 + 1  # kvpool's page count at the prod 1M context
V = model.VOCAB  # (lm_head's rows: Decoder.V)
T0 = time.time()


class Budget(Exception):
    pass


def hook(**kw):
    model._jit_hook(**kw)
    if BUDGET and time.time() - T0 > BUDGET:
        raise Budget


def vram():
    """This process's VRAM (MiB, nvidia-smi: context + kernel images + allocator)."""
    import subprocess
    out = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True).stdout
    return next((int(u) for p, u in (x.split(', ') for x in out.splitlines()) if int(p) == os.getpid()), -1)


def cache_files():
    return len([f for f in glob.glob(os.path.join(CACHE, '*', '*.json')) if '__grp__' not in f])


def standin():
    g = torch.Generator().manual_seed(1)  # (host RNG, as warm_kernels: device RNG kernels cost ~100 MB of VRAM)
    r = lambda *s: torch.randn(*s, generator=g)  # noqa: E731

    def lin(o, i, fp8=True):  # FP8: one random row repeated (stride 0: no VRAM; the GEMMs aren't under test)
        x = model.Lin.__new__(model.Lin)
        x.w, x.q, x.s = (None, (r(1, i) * 100).to(model.F8).to(DEV).expand(o, i), torch.full((o,), 1e-3, device=DEV)) \
            if fp8 else ((r(o, i) * 0.02).bfloat16().to(DEV), None, None)
        return x
    one = lambda n: (1 + 0.1 * r(n)).to(DEV)  # noqa: E731  (small tensors: fp32, as load_layer)
    a, s = 'linear_attn.', 'self_attn.'
    Wd = {'k/dn_in': lin(12352, HID), a + 'out_proj.weight': lin(HID, 4096),
          'k/dn': {'conv': (r(8192, 1, 4) * 0.3).to(DEV), 'A_log': (r(32) * 0.5).to(DEV), 'dt_bias': r(32).to(DEV),
                   'norm': one(128)}}
    Wq = {'k/qsa_in': lin(9216, HID), s + 'indexer.index_qk_proj.weight': lin(640, HID, False),
          s + 'o_proj.weight': lin(HID, 8192),
          'k/qsa': {'q_norm': one(256), 'k_norm': one(256), 'iq_norm': one(128), 'ik_norm': one(128)}}
    m = model.Model.__new__(model.Model)
    m.dev, m.K, m.pool = DEV, model.use_kernels(DEV), SimpleNamespace(n=POOL_N, t=None)
    m.L = [Wd if i == 0 else Wq if i in (3, 7, 11, 39) else None for i in range(40)]
    return m


def sweep(m):
    """The real kernel paths at prod's shape classes (inputs as Model.forward / Decoder._body / _sample pass them)."""
    K, bf, i32 = m.K, torch.bfloat16, torch.int32
    g = torch.Generator().manual_seed(2)
    z = lambda *s, dt=bf: torch.zeros(*s, dtype=dt, device=DEV)  # noqa: E731
    pool = {k: (torch.randint(0, 255, (1, r, *s), generator=g, dtype=dt) if dt == torch.uint8 else
                torch.rand(1, r, *s, generator=g).to(dt)).to(DEV) for k, (r, s, dt) in model.PAGE_LAYOUT.items()}
    S = 4
    tbl = z(S, POOL_N, dt=torch.long)  # (Decoder.tbl; a prefill's Table.t[None]: the same row stride)
    sts = dict(itail=z(S, QSA, GROUP - 1, 128), irope=z(S, 2, 64, dt=torch.float32),
               irope_next=z(S, 2, 64, dt=torch.float32), rec=SimpleNamespace(iqk=z(QSA, VMAX, 640)),
               dn=z(1, 1, 32, 128, 128, dt=torch.float32), conv=z(1, 1, 3, 8192))
    cap, calls = POOL_N * 64, 0

    def st(n, P, B=1, ng=None, verify=False):
        return SimpleNamespace(**sts, slots=torch.arange(B, dtype=i32, device=DEV), tbl=tbl,
                               P0=torch.full((B,), P, dtype=i32, device=DEV), B=B, n=n, decode=ng is not None, ng=ng,
                               last=P + n - 1, verify=verify)

    def qsa(L, s):
        nonlocal calls
        rows = s.B * s.n
        x = (torch.randn(rows, HID, generator=g) * 0.5).bfloat16().to(DEV)
        cs = torch.rand(rows, 64, generator=g) * 2 - 1
        m._k_qsa(m.L[L], s, L, x, cs.to(DEV), cs.flip(1).to(DEV))
        calls += 1
    m.pool = SimpleNamespace(t=pool, n=POOL_N)
    for L in (3, 7, 11, 39):
        for ng in (513, 700, 1023, 1024, 1025, 1040, 2047, 2048, 4096, 5000, 65535, 65536, 65537, 100000, 262144, cap):
            for n in range(1, 17):  # a prefill chunk's last rows / a prefix-cache remainder
                qsa(L, st(n, 4 * ng - n))
            for n in (17, 20, 31, 32, 33, 48, 63, 64, 65, 100, 127, 128):
                if ng <= 65537:
                    qsa(L, st(n, 4 * ng - n))
        for n in [*range(1, 21), 24, 31, 32, 33, 37, 48, 63, 64, 65, 100, *range(120, 130), 255, 256, 1000]:
            for P in (0, 2051 - n):  # dense attention (from the start / ending at the dense limit)
                if P >= 0:
                    qsa(L, st(n, P))
        buckets = sorted({min(1 << (k - 1).bit_length(), cap) for k in range(513, cap + 1, 509)} | {cap})
        shapes = [(1, n) for n in range(1, VMAX + 1)] + [(B, 1) for B in range(2, 5)] + \
            [(B, n) for B, ns in BSPEC_WIDTHS.items() for n in ns]
        for ng in buckets:
            for B, n in shapes:
                qsa(L, st(n, 4 * ng - n - 3, B, ng=ng, verify=n > 1))
    L = 0
    for T in list(range(1, 21)) + [31, 32, 33, 48, 63, 64, 65, 80, 100, 127, 128, 129, 500, 959, 960, 961, 1000,
                                   1023, 1024, 1100]:
        m._k_deltanet(m.L[L], st(T, 0), L, (torch.randn(T, HID, generator=g) * 0.5).bfloat16().to(DEV))
        calls += 1
    for n in range(2, 17):
        K.ple.accepted(z(16, dt=torch.long), z(16, dt=torch.long), n, z(1, dt=i32))
    one, zero = torch.ones(16, device=DEV), z(16, dt=torch.float32)  # (rep / freq / pres: one per row)
    for rows in (1, 2, 16):
        for ban in (False, True):
            for mask in (False, True):
                pk = dict(ban=z(S, V, dt=torch.uint8), bsel=z(rows, dt=torch.long)) if ban else {}
                if mask:
                    pk['bits'] = z(rows, -(-V // 32), dt=i32)
                lg = z(rows, V, dt=torch.float32)
                K.sample.process(lg, z(rows, V, dt=torch.float32), z(rows, V, dt=i32), z(rows, V, dt=torch.uint8),
                                 one[:rows], zero[:rows], zero[:rows], **pk)
                if pk:
                    K.sample.process(lg, **pk)
    torch.cuda.synchronize()
    return calls


def main():
    import triton
    triton.knobs.runtime.jit_post_compile_hook = hook
    m = standin()
    print(f'TRITON_CACHE_DIR {CACHE}: {cache_files()} kernels cached at start; process VRAM {vram()} MiB', flush=True)
    f0, t = cache_files(), time.time()
    try:
        n = m.warm_kernels(V)
        torch.cuda.synchronize()
    except Budget:
        print(f'budget: {len(JIT)} kernels compiled or loaded in {time.time() - t:.1f} s (+{cache_files() - f0} '
              f'compiled to disk); rerun to resume', flush=True)
        sys.exit(3)
    tw, f1 = time.time() - t, cache_files()
    print(f'warm_kernels: {n} kernels compiled or loaded in {tw:.1f} s, {f1 - f0} of them compiled (new in the '
          f'cache); peak allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, process VRAM {vram()} MiB',
          flush=True)
    print('  by kernel:', sorted(Counter(JIT).items()), flush=True)
    sc = list(m.K.qsa._SCRATCH.values())[-1][:4]  # (select's shared histograms: prod's graphs rely on them staying 0)
    assert not any(bool(t.any()) for t in sc), 'warm_kernels left select scratch histograms nonzero'
    mark, t = len(JIT), time.time()
    try:
        calls = sweep(m)
    except Budget:
        print(f'budget during the sweep ({len(JIT) - mark} compiles: {sorted(set(JIT[mark:]))}); rerun to resume',
              flush=True)
        sys.exit(3)
    new = JIT[mark:]
    bad = sorted(set(k for k in new if not k.startswith('fp8.')))
    print(f'sweep: {calls} model calls in {time.time() - t:.1f} s; compiles: {len(new)} '
          f'({len(new) - len([k for k in new if k in bad])} fp8 GEMM, not warm_kernels\' scope); '
          f'peak allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, process VRAM {vram()} MiB', flush=True)
    if bad:
        print(f'FAILED: compiled after warm_kernels: {[(k, new.count(k)) for k in bad]}', flush=True)
        sys.exit(1)
    print('ALL OK: no kernel outside fp8 compiled after warm_kernels', flush=True)


if __name__ == '__main__':
    main()
