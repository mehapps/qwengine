"""Kernel timings and bit-identity checks on the serving GPU, run by the server's worker thread between steps
(server.py POST /debug/kbench, only with QW_BENCH=1; serving waits while a job runs, so keep jobs to seconds).
Each variant's output is compared with the default configuration's (torch.equal) and timed with CUDA events.

    {"op": "moe", "layer": 10, "T": 4096, "tiles": [[BM, BN13, BN2, BK, warps(, stages)], ...]}
    {"op": "gemm", "w": "dn_in" | "dn_out" | "qsa_in" | "o" | "shared_gu" | "shared_down" | "router", "T": 4096,
     "tiles": [[BT, BN, BK, warps(, stages)], ...]}
    {"op": "hc", "T": 4096, "cfgs": [[BT, BN down, BK, KS, BN up, warps], ...]}
    {"op": "select", "ng": 262144, "n": 4096, "ref": true, "ps": [{"BQ": 16, "BG": 64, "SEG": 2048, "NW": 4}, ...]}
    {"op": "dn", "T": 4096, "v": [{"BV": 16, "NW": 4}, ...]}         (DeltaNet prefill scan tiles)
    {"op": "attn", "ng": 240000, "n": 4096, "v": [{"NW": 4, "ST": 2}, ...]}   (sparse prefill attention)
(the select op reads whatever indexer keys the pool's pages hold: run it after a long prompt)
"""
import torch

REPS = 5


def _time(fn, reps=REPS):
    fn()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(reps):
        fn()
    b.record()
    b.synchronize()
    return round(a.elapsed_time(b) / reps, 3)


def _each(variants, run, ref):
    out = []
    for v in variants:
        try:
            y = run(v)
            out.append(dict(v=v, equal=bool(torch.equal(y, ref)), ms=_time(lambda: run(v))))
        except Exception as e:  # (a bad tile: report, go on)
            out.append(dict(v=v, error=repr(e)[:300]))
    return out


def _moe(m, b):
    K, W, T = m.K, m.E[b.get('layer', 10)].k, b.get('T', 4096)
    g = torch.Generator(device='cuda').manual_seed(0)
    x = (torch.randn(T, 2048, device='cuda', generator=g) * b.get('scale', 1.0)).bfloat16()
    idx, wts = K.moe.route(torch.randn(T, 256, device='cuda', generator=g))
    ref = K.moe.moe(x, idx, wts, W)
    # the pre-12-09 combine, (expert output * weight_scale_2) * wts then torch's sum: per-slot outputs via weight 1 / 0
    one = torch.zeros(T, 8, device='cuda')
    one[:, 0] = 1
    y = torch.stack([K.moe.moe(x, idx[:, k:k + 1].expand(T, 8).contiguous(), one, W) for k in range(8)], 1)
    legacy = bool(torch.equal((y * wts.view(T, 8, 1).float()).sum(1), ref))
    return dict(default=_time(lambda: K.moe.moe(x, idx, wts, W)), legacy_equal=legacy,
                tiles=_each(b['tiles'], lambda t: K.moe.moe(x, idx, wts, W, tile=tuple(t)), ref))


GEMM = {'dn_in': (0, 'k/dn_in'), 'dn_out': (0, 'linear_attn.out_proj.weight'), 'qsa_in': (3, 'k/qsa_in'),
        'o': (3, 'self_attn.o_proj.weight'), 'shared_gu': (0, 'k/shared_gu'),
        'shared_down': (0, 'mlp.shared_expert.down_proj.weight'), 'router': (0, 'k/router')}


def _gemm(m, b):
    li, name = GEMM[b['w']]
    lin = m.L[li][name]
    q = lin.w if lin.q is None else lin.q
    T = b.get('T', 4096)
    x = torch.randn(T, q.shape[1], device='cuda').bfloat16()
    ref = m.K.fp8.gemm(x, q, lin.s)
    return dict(shape=list(q.shape), default=_time(lambda: m.K.fp8.gemm(x, q, lin.s)),
                tiles=_each(b['tiles'], lambda t: m.K.fp8.gemm(x, q, lin.s, tile=tuple(t)), ref))


def _hc(m, b):
    hc, T = m.K.hc, b.get('T', 4096)
    Wm = m.L[b.get('layer', 4)]['k/attn']
    x = torch.randn(T, 8192, device='cuda')
    y, inj = torch.randn(T, 2048, device='cuda'), torch.rand(T, 4, device='cuda')
    xo = torch.empty_like(x)
    cfg = hc.cfg

    def run(c):
        hc.cfg = (lambda T: tuple(c)) if c is not None else cfg
        try:
            a, j = hc.mix(x, Wm, (y, inj), xo)
            return torch.cat([a.float().flatten(), j.flatten(), xo.flatten()])
        finally:
            hc.cfg = cfg

    ref = run(None)
    return dict(default=_time(lambda: run(None)), cfgs=_each(b['cfgs'], run, ref))


def _select(m, b):
    qsa, pool = m.K.qsa, m.pool.t
    NG, n, layer = b['ng'], b.get('n', 4096), b.get('layer', 5)
    pages = triton_cdiv(4 * NG + 256, 256)
    assert pages <= pool['ik'].shape[0], (pages, pool['ik'].shape[0])
    tbl = torch.arange(pages, device='cuda')[None]
    P0 = torch.tensor([4 * NG - n], dtype=torch.int32, device='cuda')
    g = torch.Generator(device='cuda').manual_seed(1)
    iq = torch.randn(n, 512, device='cuda', generator=g).bfloat16()
    cos, sin = torch.rand(n, 64, device='cuda', generator=g) * 2 - 1, torch.rand(n, 64, device='cuda', generator=g) * 2 - 1
    W = m.L[4 * layer + 3]['k/qsa']
    args = (iq, cos, sin, W, pool, layer, tbl, P0, n)
    out = {}
    ref = None
    if b.get('ref'):
        ref = qsa.select_ref(*args, ng=NG)
        out['ref_ms'] = _time(lambda: qsa.select_ref(*args, ng=NG), 2)
    ps = dict(qsa.PS)

    def run(p):
        qsa.PS.update(p or {})
        try:
            return qsa.select_prefill(*args, ng=NG)
        finally:
            qsa.PS.clear()
            qsa.PS.update(ps)

    base = run(None)
    out['default_ms'] = _time(lambda: run(None), 3)
    out['default_equal_ref'] = None if ref is None else bool(torch.equal(base, ref))
    out['ps'] = _each(b.get('ps', []), run, base)
    return out


def _dn(m, b):
    """deltanet.prefill (DeltaNet layer 0 weights, random projections) with DNP variants: output and final state."""
    K, T, dn = m.K, b.get('T', 4096), m.K.deltanet
    W = m.L[0]
    x = torch.randn(T, 2048, device='cuda').bfloat16()
    lin = W['k/dn_in']
    p = K.fp8.gemm(x, lin.w if lin.q is None else lin.q, lin.s)
    qkv, z, ab = p[:, :8192], p[:, 8192:12288], p[:, 12288:]
    s0 = torch.randn(1, 32, 128, 128, device='cuda') * 0.01
    c0 = torch.randn(1, 3, 8192, device='cuda').bfloat16()
    keep = dict(dn.DNP)

    def run(v):
        dn.DNP.update(v or {})
        try:
            s, c = s0.clone(), c0.clone()
            o = dn.prefill(qkv, ab[:, :32], ab[:, 32:], z, W['k/dn'], s, c, 0)
            return torch.cat([o.float().flatten(), s.flatten()])
        finally:
            dn.DNP.clear()
            dn.DNP.update(keep)

    ref = run(None)
    return dict(default=_time(lambda: run(None)), v=_each(b['v'], run, ref))


def _attn(m, b):
    """Sparse prefill attention (n queries at ~4 * ng positions over the pool's pages, selection from
    select_prefill) with AT variants."""
    qsa, pool = m.K.qsa, m.pool.t
    NG, n, layer = b['ng'], b.get('n', 4096), b.get('layer', 5)
    pages = triton_cdiv(4 * NG + 256, 256)
    tbl = torch.arange(pages, device='cuda')[None]
    P0 = torch.tensor([4 * NG - n], dtype=torch.int32, device='cuda')
    g = torch.Generator(device='cuda').manual_seed(2)
    iq = torch.randn(n, 512, device='cuda', generator=g).bfloat16()
    qg = torch.randn(n, 8192, device='cuda', generator=g).bfloat16()
    cos, sin = torch.rand(n, 64, device='cuda', generator=g) * 2 - 1, torch.rand(n, 64, device='cuda', generator=g) * 2 - 1
    W = m.L[4 * layer + 3]['k/qsa']
    sel = qsa.select_prefill(iq, cos, sin, W, pool, layer, tbl, P0, n, NG)
    keep = dict(qsa.AT)

    def run(v):
        qsa.AT.update(v or {})
        try:
            return qsa.attention(qg, cos, sin, W, pool, layer, tbl, P0, n, sel=sel)
        finally:
            qsa.AT.clear()
            qsa.AT.update(keep)

    ref = run(None)
    return dict(default=_time(lambda: run(None)), v=_each(b['v'], run, ref))


def triton_cdiv(a, b):
    return -(-a // b)


def run(eng, body):
    m = eng.model
    torch.cuda.synchronize()
    free0 = torch.cuda.mem_get_info()[0]
    out = dict(moe=_moe, gemm=_gemm, hc=_hc, select=_select, dn=_dn, attn=_attn)[body['op']](m, body)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    return dict(op=body['op'], free_before_mib=free0 >> 20, result=out)
