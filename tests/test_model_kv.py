"""CPU measurement (no pass/fail): what the K/V and indexer-key formats cost end to end. Teacher-forced logits vs
ref.py (exact fp32 K/V; the engine with exact K/V storage matches ref.py at KL ~1e-8, so the gap is the K/V format +
FP8 dense), on the oracle prompts and on 'license', a ~3k-token read of the LICENSE text, where positions past 2,050
also go through the indexer's top-512 selection (KL over the positions >= 2,048 only). One setting per process (the
formats are read at import: kvpool QW_KV_K / QW_KV_V / QW_KV_GS / QW_KV_ROT / QW_IK, model QW_FP8 /
QW_KV_BF16_WINDOW), e.g.
    for r in 0 16 256; do QW_KV_ROT=$r python tests/test_model_kv.py chat long tool image license --nudge; done
--nudge also prints the ±1-bf16-ulp self-noise baseline of that setting (the model's own sensitivity: §10 judges the
KL against it). --exact=k,v,ik keeps those components exact (fp32 copies beside the pool, read instead of the stored
format), to attribute the error. On 'license' it also prints the indexer's selection agreement: the share of the
top-512 groups picked from the stored keys that the exact (fp32) keys would pick for the same query.
ref logits are cached in data/ (see test_model.py; 'license' keeps positions >= 2,048 only)."""
import os
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
import model  # noqa: E402
import ref  # noqa: E402
from engine import MODEL_DIR  # noqa: E402
import kvpool  # noqa: E402
from kvpool import GROUP, PAGE, KVPool  # noqa: E402
from test_model import image_input, kl_top1, ref_logits  # noqa: E402

torch.set_num_threads(int(os.environ.get('QW_THREADS', 6)))
FROM = 2048


def license_prompt():
    import chat
    tok = chat.Tok(MODEL_DIR)
    with open(os.path.join(ROOT, 'LICENSE')) as f:
        ids = chat.render(tok, [{'role': 'user', 'content': 'Read this license:\n\n' + f.read() * 2}], effort='off')
    return {'name': 'license', 'ids': torch.tensor(ids[:3000]), 'grids': [], 'pixels': None}


def ref_license(ck, p, edit, tag):
    path = os.path.join(ROOT, 'data', f'ref_license{FROM}_{tag}.pt')
    if not os.path.exists(path):
        t0 = time.time()
        with torch.no_grad():
            h = ref.forward(ck, [ref.Seq(p['ids'])], edit=edit)[0][FROM:]
            torch.save({'logits': ref.lm_head(ck, h)}, path)
        print(f'  ref.py forward {time.time() - t0:.0f} s', flush=True)
    return torch.load(path)['logits']


def exact_hooks(pool, exact, agree):
    """Keep fp32 copies of K / V / indexer keys beside the pool (written with them) and read the copies of the
    components in `exact` instead of the stored format; agree: list that gets each sparse_attn call's selection
    agreement (mean over its queries with > 512 finished groups) between the stored and the exact indexer keys."""
    n = pool.n * PAGE
    ex = {'k': torch.zeros(n, 10, 2, 256), 'v': torch.zeros(n, 10, 2, 256), 'ik': torch.zeros(n // GROUP, 10, 128)}
    kv_write, kv_read, ik_write, ik_read, attn = (model.OPS['kv_write'], model.kv_read, model.ik_write, model.ik_read,
                                                  model.OPS['sparse_attn'])

    def w_kv(pool, t, layer, p, k, v):
        kv_write(pool, t, layer, p, k, v)
        r = model._flat(t, PAGE, p)
        ex['k'][r, layer], ex['v'][r, layer] = k, v

    def r_kv(pool, t, layer, pos):
        k, v = kv_read(pool, t, layer, pos)
        r = model._flat(t, PAGE, pos)
        return (ex['k'][r, layer] if 'k' in exact else k), (ex['v'][r, layer] if 'v' in exact else v)

    def w_ik(pool, t, layer, g, key):
        ik_write(pool, t, layer, g, key)
        ex['ik'][model._flat(t, PAGE // GROUP, g), layer] = key

    def r_ik_exact(pool, t, layer, G):
        return ex['ik'][model._flat(t, PAGE // GROUP, torch.arange(G)), layer]

    def sparse_attn(pool, t, layer, q, qi, p, G, budget=model.BUDGET, ring=None):
        K, done = budget // GROUP, (p + 1) // GROUP
        if agree is not None and G > K and (done > K).any():
            m = done > K
            pick = []
            for kg in (ik_read(pool, t, layer, G), r_ik_exact(pool, t, layer, G)):
                sc = torch.relu(torch.einsum('thd,gd->thg', qi[m], kg)).sum(1)
                sc = sc.masked_fill(torch.arange(G)[None] >= done[m, None], float('-inf'))
                pick.append(torch.zeros_like(sc, dtype=torch.bool).scatter_(1, sc.topk(K, -1).indices, True))
            agree.append(((pick[0] & pick[1]).sum(1).float() / K).mean().item())
        return attn(pool, t, layer, q, qi, p, G, budget, ring)

    model.OPS['kv_write'], model.kv_read, model.ik_write, model.OPS['sparse_attn'] = w_kv, r_kv, w_ik, sparse_attn
    if 'ik' in exact:
        model.ik_read = r_ik_exact


def forward(m, pool, p, nudge=False):
    """Teacher-forced logits: every position, or for 'license' those >= FROM (the prefix as one chunk). nudge: ±1
    bf16 ulp on the embeddings (inkgine compare.py's self-noise baseline, as test_model.run)."""
    ids, T = p['ids'].tolist(), len(p['ids'])
    pos3 = ref.mrope_positions(ids, p['grids'])
    tbl = pool.new_table()
    assert pool.reserve(tbl, T)
    s, prep = model.Seq(m.dev, tbl.t), m.prep
    if nudge:
        def m_prep(*a, **k):
            x, *rest = prep(*a, **k)
            ulp = (x.abs().clamp_min(1e-30).log2().floor() - 7).exp2()
            sign = torch.randint(0, 2, x.shape, generator=torch.Generator().manual_seed(s.pos)) * 2 - 1
            return (x + sign * ulp, *rest)
        m.prep = m_prep
    try:
        with torch.no_grad():
            if p['name'] == 'license':
                m.forward(s, ids[:FROM], pos3[:, :FROM])
                return m.forward(s, ids[FROM:], pos3[:, FROM:], logits='all')
            return m.forward(s, ids, pos3, image_input(m, p, ids, 0, T)[1], logits='all')
    finally:
        m.__dict__.pop('prep', None)
        pool.release(tbl)


def main():
    names = [a for a in sys.argv[1:] if not a.startswith('--')] or ['chat', 'long', 'tool', 'image', 'license']
    exact = next((a[8:].split(',') for a in sys.argv if a.startswith('--exact=')), [])
    edit = ref.load_edit()
    tag = 'edit' if edit else 'stock'
    prompts = {p['name']: p for p in torch.load(os.path.join(ROOT, 'data', 'prompts.pt'), weights_only=False)}
    ck = ref.Checkpoint.from_dir(MODEL_DIR)
    pool = KVPool(8192, 'cpu', 'test', cache_dir=None)
    m = model.Model(MODEL_DIR, 'cpu', pool, edit=edit)
    agree = []
    exact_hooks(pool, exact, agree)
    print(f'format {kvpool.FORMAT}: {kvpool.KV_BYTES:.0f} B/token; FP8 dense {model.FP8_DENSE}, bf16 window '
          f'{model.KV_WINDOW}, exact {exact or "none"}', flush=True)
    for name in names:
        p = license_prompt() if name == 'license' else prompts[name]
        want = ref_license(ck, p, edit, tag) if name == 'license' else ref_logits(ck, p, edit, tag)['logits']
        t0 = time.time()
        agree.clear()
        got = forward(m, pool, p)
        kl, t1 = kl_top1(want, got)
        sel = f', indexer selection agreement {sum(agree) / len(agree):.4f}' if agree else ''
        print(f'{name}: {len(p["ids"])} tokens ({"positions >= %d" % FROM if name == "license" else "all positions"}): '
              f'mean KL {kl.mean():.4f}, max KL {kl.max():.2f}, top-1 {t1.mean():.4f}{sel} ({time.time() - t0:.0f} s)',
              flush=True)
        if '--nudge' in sys.argv:
            kn, tn = kl_top1(got, forward(m, pool, p, nudge=True))
            print(f'  self-noise baseline: mean KL {kn.mean():.4f}, max KL {kn.max():.2f}, top-1 {tn.mean():.4f}',
                  flush=True)


if __name__ == '__main__':
    main()
