"""GPU (sm_120), stand-in model, < 1 GB VRAM: batched speculative verify (Decoder.verify_multi / commit_multi) is
exact. Stand-in: the real dense weights of layers 1 (PLE), 8-11 (3 DeltaNet + 1 QSA, with their edits) cycled to 40
layers, one set of NE synthetic NVFP4 experts (router logits past NE masked: routing stays a function of the row), the
first V / 32 lm_head rows; KV pool, indexer keys and slot states random. Four slots at positions 37 / 530 / 2203 / 1200
(different pos % 4; 2203 is past 512 indexer groups, so a batch holding it scans ng = 1024 where its partners alone
would not; 530 has rpos 250: its rows cross a cos / sin block). For every (B, n) in model.BSPEC_WIDTHS (slots out of
order, a greedy batch and a mixed one: greedy + logprobs, seeded top-p, penalties + logit_bias, min_tokens ban +
grammar bitmask rows):
  T1  every row of verify_multi (logits bits, sampled token, drafter taps, logprobs) == that sequence's own B = 1
      verify() == n plain T = 1 step()s
  T2  commit_multi with a_b in {1, middle, n} leaves the slot (DeltaNet state, conv / PLE histories, the indexer tail's
      live rows and rope, penalty counts, pos / rpos / PLE context) == plain stepping a_b tokens
verify_multi / commit_multi run as CUDA graphs (QW_GRAPH=0: eager); the B = 1 references run eager. QW_SEED: other
random tokens. Peak VRAM ~1.0 GB reserved at B = 4 (commit capture saves the 4 slots' states).
    QW_MODEL=~/llm/models/Qwen4-35B-A3B-NVFP4 .venv/bin/python tests/gpu_bspec_exact.py [B ...]   (B: 2 3 4; all)
A cold Triton cache compiles the new shapes first (a run may then need repeating to finish in a minute)."""
import os
import sys
import time
import urllib.request
from types import SimpleNamespace

os.environ.pop('TRITON_INTERPRET', None)
os.environ.setdefault('PYTORCH_CUDA_ALLOC_CONF', 'expandable_segments:True')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch  # noqa: E402

import model  # noqa: E402
import ref  # noqa: E402
from kvpool import KVPool  # noqa: E402

D = os.environ.get('QW_MODEL', os.path.expanduser('~/llm/models/Qwen4-35B-A3B-NVFP4'))
EDIT = os.environ.get('QWEN_EDIT', os.path.expanduser('~/llm/models/Qwen4-35B-A3B-Uncensored-edit/edit.pt'))
NE = 8
dev = torch.device('cuda')
F8 = torch.float8_e4m3fn


def idle():
    """Prod (if any) on localhost:30000 is idle; True when nothing answers."""
    try:
        m = urllib.request.urlopen('http://127.0.0.1:30000/metrics', timeout=5).read().decode()
    except Exception:
        return True
    v = {ln.split()[0]: float(ln.split()[1]) for ln in m.splitlines() if ln and not ln.startswith('#')}
    return v.get('qwengine_running', 1) == 0 and v.get('qwengine_queue_depth', 1) == 0


def stand_in():
    m = model.Model.__new__(model.Model)
    m.dev, m.budget = dev, model.BUDGET
    m.pool = KVPool(5120, dev, 'bspec-exact', cache_dir=None)
    ck = m.ck = ref.Checkpoint.from_dir(D)
    edit = ref.load_edit(EDIT) if os.path.exists(EDIT) else {}
    m.K = model.use_kernels(dev)
    real = {i: model.load_layer(ck, i, dev, edit) for i in (1, 8, 9, 10, 11)}
    m.L = [real[i] for i in (8, 1, 9, 10, 11)]  # (_kernel_weights converts these dicts in place)
    m.final = {k: model.Lin(v, dev, 'input_mix' in k) if v.dim() == 2 else v.float().to(dev)
               for k, v in ((k, ck.raw(model.LM + 'hyper_connection_mixer.' + k))
                            for k in ('hc_norm.weight', 'input_mix_weight_down.weight', 'input_mix_weight_up.weight'))}
    m.lm_head = model.Lin(ck.raw('lm_head.weight')[:model.VOCAB // 32], dev, True)
    m.embed_w = ck.raw(model.LM + 'embed_tokens.weight')
    e = model.LM + 'layers.1.ple.ple_embedding.'
    m.ple_hash = [ck.raw(e + n).clone()
                  for n in ('layer_multipliers', 'ngram_heads_vocab_sizes', 'ngram_heads_offsets')]
    m._kernel_weights(D)
    noedit = {i: {k: v for k, v in real[i].items() if not k.startswith('edit/')} for i in (8, 9, 10, 11)}
    m.L = [real[1] if i == 1 else real[8 + i % 4] if 8 <= i <= 33 else noedit[8 + i % 4] for i in range(40)]
    g = torch.Generator(device=dev).manual_seed(0)
    ex = {'w13': torch.randint(0, 256, (NE, 1024, 1024), dtype=torch.uint8, device=dev, generator=g),
          's13': (torch.rand(NE, 1024, 128, device=dev, generator=g) * .02 + .001).to(F8),
          'g13': torch.rand(NE, 2, device=dev, generator=g) + .5,
          'w2': torch.randint(0, 256, (NE, 2048, 256), dtype=torch.uint8, device=dev, generator=g),
          's2': (torch.rand(NE, 2048, 32, device=dev, generator=g) * .02 + .001).to(F8),
          'g2': torch.rand(NE, device=dev, generator=g) + .5}
    m.E = [SimpleNamespace(k=ex) for _ in range(40)]
    rp = m.K.moe.route_pairs

    def route_pairs(x, lg, W, shared=None):  # only the NE synthetic experts: mask the rest (row-wise, so exact)
        lg = lg.clone()
        lg[:, NE:] = -30000.
        return rp(x, lg, W, shared)
    m.K.moe.route_pairs = route_pairs
    return m


def fill_random(m, dec, P, R):
    """Random K / V / indexer keys in the pool (page 0 stays zero), random slot states, pages for each slot."""
    g = torch.Generator(device=dev).manual_seed(1)
    for name, t in m.pool.t.items():
        for i in range(1, len(t), 64):
            c = t[i:i + 64]
            if c.dtype == torch.uint8:
                c.random_(0, 256, generator=g)
            else:
                x = torch.rand(c.shape, device=dev, generator=g) * .05 + .01 if name.endswith('s') else \
                    torch.randn(c.shape, device=dev, generator=g) * .5
                c.copy_(x.to(c.dtype))
    st, pg = dec.state, 1
    for k, p in enumerate(P):
        npg = (p + 64) // model.PAGE + 1
        dec.tbl[k, :npg] = torch.arange(pg, pg + npg)
        pg += npg
        for t, sc in ((st.dn, .05), (st.conv, .5), (st.pconv, .5), (st.itail, .5), (st.irope, 1.)):
            t[k].copy_((torch.randn(t[k].shape, device=dev, generator=g) * sc).to(t.dtype))
        s = dec.seqs[k]
        s.pos, s.rpos, s.ple = p, R[k], (1000 + k, 2000 + k)
    assert pg <= m.pool.n, (pg, m.pool.n)


STATE = ('dn', 'conv', 'pconv', 'itail', 'irope')


def snap(dec, k):
    st, s = dec.state, dec.seqs[k]
    return {**{n: getattr(st, n)[k].cpu() for n in STATE}, 'counts': dec.counts[k].cpu(),
            'pos': (s.pos, s.rpos, s.ple)}


def restore(dec, base, ks):
    for k in ks:
        b = base[k]
        for n in STATE:
            getattr(dec.state, n)[k].copy_(b[n])
        dec.counts[k].copy_(b['counts'])
        s = dec.seqs[k]
        s.pos, s.rpos, s.ple = b['pos']


def same_slot(a, b, end, counted):
    """T2's comparison: rows of the indexer tail past end % 4 (and its rope when no row of the new group was fed) are
    stale in both paths and never read."""
    bad = [n for n in ('dn', 'conv', 'pconv', 'pos') if not (a[n] == b[n] if n == 'pos' else torch.equal(a[n], b[n]))]
    if not torch.equal(a['itail'][:, :end % 4], b['itail'][:, :end % 4]):
        bad.append('itail')
    if end % 4 and not torch.equal(a['irope'], b['irope']):
        bad.append('irope')
    if counted and not torch.equal(a['counts'], b['counts']):
        bad.append('counts')
    return bad


GREEDY = (0.0, 1.0, 0, 0.0, 1.0, 0.0, 0.0, 0)


def samplers(kind, V):
    """Per-sequence (sampler, logit_bias?, ban ids, grammar bitmask rows?) of a variant, rotated by the caller."""
    if kind == 'greedy':
        return [(GREEDY, False, None, False)] * 4
    return [(GREEDY + (0, 3), False, None, False),  # greedy + logprobs
            ((0.8, 0.95, 0, 0.0, 1.0, 0.0, 0.0, 11), False, None, False),  # seeded top-p
            ((0.0, 1.0, 0, 0.0, 1.1, 0.3, 0.2, 0), True, None, False),  # penalties + logit_bias
            (GREEDY + (2, None), False, list(range(0, V, 7)), True)]  # min_tokens ban (2 rows) + grammar mask


def main():
    assert idle(), 'prod busy'
    t0 = time.time()
    Bs = [int(x) for x in sys.argv[1:]] or [2, 3, 4]
    m = stand_in()
    dec = model.Decoder(m, 4)
    V, W32 = dec.V, -(-dec.V // 32)
    P, R = [37, 530, 2203, 1200], [37, 250, 2203, 1200]
    fill_random(m, dec, P, R)
    gen = torch.Generator().manual_seed(int(os.environ.get('QW_SEED', 2)))
    bias = torch.zeros(4, V, device=dev)  # a logit_bias per slot, loaded where the variant has one (else zeros)
    for k in range(4):
        ids = torch.randint(0, V, (50,), generator=gen)
        bias[k].index_add_(0, ids.to(dev), (torch.rand(50, generator=gen) * 4 - 2).to(dev))
    base = [snap(dec, k) for k in range(4)]
    torch.cuda.empty_cache()
    print(f'loaded in {time.time() - t0:.1f}s, alloc {torch.cuda.memory_allocated() / 2**20:.0f} MiB '
          f'(peak {torch.cuda.max_memory_allocated() / 2**20:.0f})', flush=True)
    torch.cuda.reset_peak_memory_stats()
    orders = [[2, 0, 3, 1], [1, 3, 0, 2], [3, 2, 1, 0], [0, 2, 1, 3], [1, 0, 3, 2]]
    bad, si = [], 0
    for B in Bs:
        for n in model.BSPEC_WIDTHS[B]:
            for kind in ('greedy', 'mixed'):
                if not idle():
                    print('prod busy: stopping')
                    sys.exit(3)
                si += 1
                ks = orders[si % len(orders)][:B]
                mix = samplers(kind, V)
                mix = [mix[(b + si) % 4] for b in range(B)]
                restore(dec, base, ks)
                dec.has_bias.clear()
                dec.ban.zero_()
                dec.bias.zero_()
                items, count = [], []
                for k, (sp, bi, ban, mask) in zip(ks, mix):
                    if bi:
                        dec.has_bias.add(k)
                        dec.bias[k] = bias[k]
                    if ban:
                        dec.ban[k][torch.tensor(ban, device=dev)] = 1
                    toks = torch.randint(0, V, (n,), generator=gen).tolist()
                    rand = lambda: torch.randint(-2 ** 31, 2 ** 31, (W32,), dtype=torch.int32, generator=gen)  # noqa
                    bits = [None if (i + k) % 3 == 2 else rand() for i in range(n)] if mask else None
                    items.append((k, toks, sp, bits))
                    count.append(sp[4] != 1 or sp[5] != 0 or sp[6] != 0 or bi)  # (what step() counts)
                a = [(1, n, max(1, n // 2), n - 1)[(b + si) % 4] for b in range(B)]
                dec.graph = model.GRAPH
                lg, tok, taps = dec.verify_multi(items, n)
                lg, taps, lps = lg.clone(), taps.clone(), dec.lps
                dec.commit_multi(a, count)
                after = [snap(dec, k) for k in ks]
                dec.graph = False
                errs = []
                for b, (k, toks, sp, bits) in enumerate(items):
                    rows = slice(b * n, b * n + n)
                    restore(dec, base, [k])
                    vl, vt, vtap = dec.verify(k, toks, sp, bits)
                    if not torch.equal(vl, lg[rows]):
                        dl = (vl - lg[rows]).abs().nan_to_num(0).amax(1).tolist()
                        errs.append(f'b{b} verify logits (max |diff| per row {[f"{x:.2g}" for x in dl]})')
                    if vt != tok[rows]:
                        errs.append(f'b{b} verify tokens {vt} != {tok[rows]}')
                    if not torch.equal(vtap, taps[rows]):
                        errs.append(f'b{b} verify taps')
                    if len(sp) > 9 and sp[9] is not None and dec.lps != lps[rows]:
                        errs.append(f'b{b} verify logprobs')
                    restore(dec, base, [k])
                    sp = dec._sp(sp)
                    for i in range(n):
                        lg1, t1 = dec.step([(k, toks[i], sp[:8] + (max(sp[8] - i, 0), sp[9]))],
                                           None if bits is None else [bits[i]])
                        r = b * n + i
                        if not torch.equal(lg1[0], lg[r]) or t1[0] != tok[r]:
                            errs.append(f'b{b} row {i}: plain step logits / token ({t1[0]} vs {tok[r]})')
                        if not torch.equal(dec.taps[0], taps[r]):
                            errs.append(f'b{b} row {i}: plain step taps')
                        if sp[9] is not None and dec.lps != [lps[r]]:
                            errs.append(f'b{b} row {i}: plain step logprobs')
                        if i + 1 == a[b]:
                            d = same_slot(snap(dec, k), after[b], P[k] + a[b], count[b])
                            if d:
                                errs.append(f'b{b} commit a={a[b]}: {d}')
                name = f'B={B} n={n} {kind:6s} slots {ks} a {a}'
                print(f'  {name}: {"ok" if not errs else "MISMATCH " + "; ".join(errs[:6])}', flush=True)
                if errs:
                    bad.append(name)
    print(f'total {time.time() - t0:.1f}s, max alloc {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB, '
          f'max reserved {torch.cuda.max_memory_reserved() / 2**20:.0f} MiB, '
          f'{len(dec.graphs)} graphs', flush=True)
    print('ALL OK' if not bad else f'FAILED: {bad}')
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
