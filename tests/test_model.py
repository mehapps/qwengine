"""CPU, real weights: model.py (torch fallbacks) against ref.py on the oracle prompts (data/prompts.pt), §10 level 3.
Per prompt: teacher-forced logits at every position vs ref.py's (same NVFP4 weights, same QWEN_EDIT): mean / max KL
and top-1 agreement, judged against the ±1-bf16-ulp self-noise baseline (our run with nudged embeddings, as inkgine's
compare.py): mean KL <= 0.01 + baseline mean, max KL <= 0.25 + baseline max, top-1 >= 0.95 or >= baseline - 0.03.
The same prompt prefilled in odd chunks must agree with the whole prompt within that noise too (not bitwise: a 1e-6
difference upstream - GEMM blocking by chunk length, the chunked delta rule's alignment - flips an int4 KV rounding now
and then, and the flip shows up downstream); its last tokens through the decode step (decode=True, the CUDA-graph path)
agree with the prefill rows within the same noise (the prefix is prefilled as a different chunk, so it flips too). Image prompts also compare the vision features with ref.vision.
ref logits are cached in data/ref_<prompt>_<edit|stock>.pt (data/ is git-ignored).
Run: QW_MODEL=... QWEN_EDIT=... PATH=$PWD/.venv/bin:$PATH python tests/test_model.py [chat raw_eos image ...]
(QW_FP8=0: dense weights BF16, to see the FP8 conversion's share of the KL.)"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import model
import ref
from engine import MODEL_DIR
from kvpool import KVPool

ROOT = os.path.join(os.path.dirname(__file__), '..')
torch.set_num_threads(int(os.environ.get('QW_THREADS', 6)))
GATE_MEAN, GATE_MAX, GATE_TOP1 = 0.01, 0.25, 0.95


def kl_top1(a, b):
    """a: reference logits, b: ours [T, V] -> (KL(a || b) per position, top-1 agreement per position)."""
    la, lb = a.float().log_softmax(-1), b.float().log_softmax(-1)
    return (la.exp() * (la - lb)).sum(-1), (a.argmax(-1) == b.argmax(-1)).float()


def ref_logits(ck, p, edit, tag):
    path = os.path.join(ROOT, 'data', f'ref_{p["name"]}_{tag}.pt')
    if os.path.exists(path):
        return torch.load(path)
    t0 = time.time()
    feats = [ref.vision(ck, p['pixels'], p['grids'])] if p['pixels'] is not None else None
    s = ref.Seq(p['ids'], p['grids'])
    with torch.no_grad():
        h = ref.forward(ck, [s], feats, edit=edit)[0]
        out = {'logits': ref.lm_head(ck, h), 'vision': feats[0] if feats else None}
    print(f'  ref.py forward {time.time() - t0:.0f} s (cached in {path})', flush=True)
    torch.save(out, path)
    return out


def image_input(m, p, ids, a, b):
    """(features, rows) of the image pads in ids[a:b] (model.prep's img), or None."""
    if p['pixels'] is None:
        return None, None
    f = m.vision(p['pixels'], p['grids'][0])
    pads = (torch.tensor(ids) == ref.IMAGE_PAD).nonzero().flatten()
    sel = (pads >= a) & (pads < b)
    return f, ((f[sel], pads[sel] - a) if sel.any() else None)


def run(m, pool, p, cuts, nudge=False):
    """Prefill p in chunks ending at `cuts` -> logits [T, V] of every position."""
    ids, pos3 = p['ids'].tolist(), ref.mrope_positions(p['ids'].tolist(), p['grids'])
    tbl = pool.new_table()
    assert pool.reserve(tbl, len(ids) + 8)
    s, out, a = model.Seq(m.dev, tbl.t), [], 0
    for b in cuts:
        img = image_input(m, p, ids, a, b)[1]
        if nudge:  # ±1 bf16 ulp on the embeddings (inkgine compare.py's noise baseline)
            prep = m.prep

            def m_prep(*args, **kw):
                x, *rest = prep(*args, **kw)
                ulp = (x.abs().clamp_min(1e-30).log2().floor() - 7).exp2()
                sign = torch.randint(0, 2, x.shape, generator=torch.Generator().manual_seed(a)) * 2 - 1
                return (x + sign * ulp, *rest)
            m.prep = m_prep
        try:
            out.append(m.forward(s, ids[a:b], pos3[:, a:b], img, logits='all'))
        finally:
            m.__dict__.pop('prep', None)
        a = b
    pool.release(tbl)
    return torch.cat(out), s, ids, pos3


def decode_tail(m, pool, p, n):
    """Prefill all but the last n tokens, feed those through the decode step. -> their logits [n, V]."""
    ids, pos3 = p['ids'].tolist(), ref.mrope_positions(p['ids'].tolist(), p['grids'])
    T = len(ids)
    tbl = pool.new_table()
    assert pool.reserve(tbl, T + 8)
    s = model.Seq(m.dev, tbl.t)
    m.forward(s, ids[:T - n], pos3[:, :T - n], image_input(m, p, ids, 0, T - n)[1])
    rows = []
    for i in range(T - n, T):
        x, emb, cos, sin, ple = m.prep(s, ids[i:i + 1], pos3[:, i:i + 1])
        rows.append(m.core(s, x, emb, cos, sin, torch.tensor([s.pos]), decode=True))
        m.post(s, 1, pos3[:, i:i + 1], ple)
    pool.release(tbl)
    return torch.cat(rows)


def main():
    names = [a for a in sys.argv[1:] if not a.startswith('--')] or ['raw_eos', 'chat', 'image']
    edit = ref.load_edit()
    tag = 'edit' if edit else 'stock'
    prompts = {p['name']: p for p in torch.load(os.path.join(ROOT, 'data', 'prompts.pt'), weights_only=False)}
    ck = ref.Checkpoint.from_dir(MODEL_DIR)
    pool = KVPool(8192, 'cpu', 'test', cache_dir=None)
    t0 = time.time()
    m = model.Model(MODEL_DIR, 'cpu', pool, edit=edit)
    print(f'model loaded in {time.time() - t0:.0f} s (FP8 dense: {model.FP8_DENSE}, edit: {tag})', flush=True)
    ok = True
    for name in names:
        p = prompts[name]
        T = len(p['ids'])
        want = ref_logits(ck, p, edit, tag)
        with torch.no_grad():
            if p['pixels'] is not None:
                f = m.vision(p['pixels'], p['grids'][0])
                print(f'  vision features vs ref.vision: rel err {((f - want["vision"]).norm() / want["vision"].norm()):.2e}')
            t0 = time.time()
            whole, _, ids, _ = run(m, pool, p, [T])
            dt = time.time() - t0
            kl, t1 = kl_top1(want['logits'], whole)
            cuts = sorted({7, 8, 9, 13, 30, 31, T // 2 + 1, T - 3, T - 1, T} - {0} & set(range(1, T + 1)))
            chunked = run(m, pool, p, cuts)[0]
            dec = decode_tail(m, pool, p, 6)
            nudged = run(m, pool, p, [T], nudge=True)[0]
        kn, tn = kl_top1(whole, nudged)
        kc, tc = kl_top1(whole, chunked)
        kd, td = kl_top1(whole[-6:], dec)
        good_dec = kd.mean() <= 3 * kn.mean() + 1e-5 and td.mean() >= tn.mean() - 0.17  # (6 rows: one flip = 0.17)
        good_ref = kl.mean() <= GATE_MEAN + kn.mean() and kl.max() <= GATE_MAX + kn.max() and \
            (t1.mean() >= GATE_TOP1 or t1.mean() >= tn.mean() - 0.03)
        good_chunk = kc.mean() <= 3 * kn.mean() + 1e-5 and tc.mean() >= tn.mean() - 0.03
        good = good_ref and good_chunk and good_dec
        ok &= good
        print(f'{name}: {T} tokens, prefill {dt:.0f} s ({T / dt:.1f} tok/s)\n'
              f'  vs ref.py: mean KL {kl.mean():.2e}, max KL {kl.max():.2e}, top-1 {t1.mean():.4f}\n'
              f'  ±1-ulp self-noise baseline: mean KL {kn.mean():.2e}, max KL {kn.max():.2e}, top-1 {tn.mean():.4f}\n'
              f'  chunked ({len(cuts)} chunks) vs whole: mean KL {kc.mean():.2e}, max KL {kc.max():.2e}, top-1 '
              f'{tc.mean():.4f}, max |dlogit| {(chunked - whole).abs().max():.2e}\n'
              f'  decode step vs prefill rows (last 6): mean KL {kd.mean():.2e}, top-1 {td.mean():.4f}\n'
              f'  {"OK" if good else "FAIL"} (ref {good_ref}, chunked {good_chunk}, decode {good_dec})', flush=True)
    print('ALL OK' if ok else 'FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
