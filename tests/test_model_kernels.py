"""CPU under the Triton interpreter (TRITON_INTERPRET=1), real weights: model.py's kernel path (_k_core: fp8.gemm,
hc.mix with fused write-backs, ple.gate / conv, moe.moe, deltanet prefill / step, qsa write / select / attention /
commit_tail; Decoder: batched slots, packed inputs, on-device sampling; the engine's decode glue) against the torch
path, on the first 4 layers (DeltaNet 0, DeltaNet 1 + PLE, DeltaNet 2, QSA 3) and the first 2,048 rows of lm_head.
0. Layer level, same inputs: the MoE (router, moe.moe decode path, shared expert gate|up in one GEMM) and hc.mix with
   the previous block's write-back fused, vs torch. In 1-3 the MoE returns 0 on both paths: bf16 vs fp32 router inputs
   pick a different expert at near-ties, which swamps an end-to-end comparison (measured: 24% max logit error at one of
   11 positions with it, <= 1.7% without), and the interpreter needs ~2 min per MoE call.
1. Prefill in chunks, every position's logits: kernel vs torch.
2. Decode: two sequences in slots 2 and 0, teacher-forced, batched in one Decoder step: logits vs the torch path's
   per-sequence decode; greedy rows' sampled token == argmax; batch of 2 == each row alone (bit-exact: rows never mix).
3. Engine glue: Engine.to_decode / decode_step on the Decoder for a device-sampled and a host-sampled (logprobs)
   request: both greedy, so their tokens == argmax of the logits.
The kernels compute in bf16 (activations, K/V tiles), the torch path in fp32, and their 4-bit K/V can round a few values
differently: relative logit error ~1% is the expected size. Each kernel is checked against ref.py by its own
test. Run: TRITON_INTERPRET=1 QW_MODEL=... PATH=$PWD/.venv/bin:$PATH python tests/test_model_kernels.py (~15 min)"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import chat  # noqa: E402
import engine  # noqa: E402
import model  # noqa: E402
from engine import MODEL_DIR  # noqa: E402
from kvpool import KVPool  # noqa: E402

assert os.environ.get('TRITON_INTERPRET') == '1', 'run under TRITON_INTERPRET=1'
torch.manual_seed(0)
torch.set_num_threads(int(os.environ.get('QW_THREADS', 6)))
LAYERS, V, TOL = 4, 2048, 0.03
CUTS = {'a': [5, 11], 'b': [7]}  # chunk ends
DECODE = 3


def build(kernels):
    os.environ['QW_KERNELS'] = '1' if kernels else '0'
    pool = KVPool(1024, 'cpu', 'test', cache_dir=None)
    m = model.Model(MODEL_DIR, 'cpu', pool, edit={}, layers=LAYERS)
    m.lm_head = model.Lin(m.ck.raw('lm_head.weight')[:V], m.dev, model.FP8_DENSE)
    assert (m.K is not None) == kernels
    return m


def rel(a, b):
    return ((a - b).norm(dim=-1) / b.norm(dim=-1)).max().item()


def main():
    g = torch.Generator().manual_seed(1)
    ids = {k: torch.randint(0, 200000, (c[-1] + DECODE,), generator=g).tolist() for k, c in CUTS.items()}
    ids['a'][3] = model.EOS  # (PLE history reset inside a chunk)
    for k, c in CUTS.items():  # decode feeds sampled tokens: ids inside the truncated vocabulary
        ids[k][c[-1]:] = [t % V for t in ids[k][c[-1]:]]
    m_t, m_k = build(False), build(True)
    ok, seqs = True, {}

    # 0. layer level: MoE and a fused hyper-connection write-back, same inputs
    W, Wt = m_k.L[0], m_t.L[0]
    a = (torch.randn(2, 2048, generator=g) * 0.5).bfloat16()
    e = rel(m_k._k_moe(W, 0, a), m_t.moe(Wt, 0, a.float()))
    x, y, inj = torch.randn(2, 8192, generator=g), torch.randn(2, 2048, generator=g), torch.rand(2, 4, generator=g) * 2
    ak, ik, xk = m_k._mix(W['k/mlp'], x, (y, inj))
    xt = model.hc_write(x, y, inj)
    at, it = model.hc_mix(Wt, 'mlp_hyper_connection.', xt)
    e2 = max(rel(ak, at), rel(ik, it), rel(xk, xt))
    ok &= e < 1e-2 and e2 < 1e-2
    print(f'0 layer 0, 2 rows: MoE relative error kernel vs torch {e:.2e}; hc.mix with the fused write-back {e2:.2e}',
          flush=True)
    m_t.moe = lambda W, i, x: torch.zeros(len(x), 2048)
    m_k._k_moe = lambda W, i, x: torch.zeros(len(x), 2048)

    # 1. prefill
    for k, cuts in CUTS.items():
        pos3 = model.mrope_positions(ids[k])
        for m in (m_t, m_k):
            tbl = m.pool.new_table()
            assert m.pool.reserve(tbl, len(ids[k]) + 4)
            s, a, out = model.Seq(m.dev, tbl.t, kern=m.K is not None), 0, []
            for b in cuts:
                out.append(m.forward(s, ids[k][a:b], pos3[:, a:b], logits='all'))
                a = b
            seqs[k, m is m_k] = (s, tbl, torch.cat(out))
        e = rel(seqs[k, True][2], seqs[k, False][2])
        ok &= e < TOL
        print(f'1 prefill {k} (chunks {cuts}): max per-position relative logit error kernel vs torch {e:.2e}',
              flush=True)

    # 2. decode, teacher-forced: torch per sequence, kernel batched (slots 2 and 0) and each alone
    want = {k: [] for k in CUTS}
    for k in CUTS:
        s = seqs[k, False][0]
        for t in ids[k][CUTS[k][-1]:]:
            pos3 = torch.full((3, 1), s.rpos)
            x, emb, cos, sin, ple = m_t.prep(s, [t], pos3)
            want[k].append(m_t.core(s, x, emb, cos, sin, torch.tensor([s.pos]), decode=True))
            m_t.post(s, 1, pos3, ple)
    dec, greedy = model.Decoder(m_k, 3), (0.0, 1.0, 0, 0.0, 1.0, 0.0, 0.0, 0)
    samp = (0.8, 0.9, 50, 0.0, 1.0, 0.0, 0.0, 1234)  # (no penalties: logits stay as computed)
    slot = {'a': 2, 'b': 0}
    for k in CUTS:
        dec.load(slot[k], seqs[k, True][0])
    snap = [t.clone() for t in (dec.state.dn, dec.state.conv, dec.state.pconv, dec.state.itail, dec.state.irope)]
    got, toks = {k: [] for k in CUTS}, []
    for j in range(DECODE):
        lg, tk = dec.step([(slot['a'], ids['a'][CUTS['a'][-1] + j], greedy),
                           (slot['b'], ids['b'][CUTS['b'][-1] + j], samp)])
        got['a'].append(lg[0:1].clone())
        got['b'].append(lg[1:2].clone())
        toks.append(tk)
        ok &= tk[0] == int(lg[0].argmax()) and 0 <= tk[1] < V
    for k in CUTS:
        e = rel(torch.cat(got[k]), torch.cat(want[k]))
        ok &= e < TOL
        print(f'2 decode {k} (slot {slot[k]}, batch of 2): max relative logit error kernel vs torch {e:.2e}',
              flush=True)
    # each row alone from the same start: bit-identical to the batch
    for t, v in zip((dec.state.dn, dec.state.conv, dec.state.pconv, dec.state.itail, dec.state.irope), snap):
        t.copy_(v)
    same = True
    for k, sp in (('a', greedy), ('b', samp)):
        s = dec.seqs[slot[k]]
        s.pos, s.rpos, s.ple = seqs[k, True][0].pos, seqs[k, True][0].rpos, seqs[k, True][0].ple
        dec.counts[slot[k]].zero_()
        for j in range(DECODE):
            lg, tk = dec.step([(slot[k], ids[k][CUTS[k][-1] + j], sp)])
            same &= torch.equal(lg[0:1], got[k][j]) and tk[0] == toks[j][k == 'b']
    ok &= same
    print(f'2 batch of 2 == each row alone (logits bit-identical, same tokens incl. the sampled row): {same}; '
          f'sampled tokens {[t[1] for t in toks]}', flush=True)

    # 3. engine glue: a plain and a logprobs greedy request through to_decode / decode_step (both device-sampled)
    e = engine.Engine.__new__(engine.Engine)
    e.dev, e.model, e.dec, e.tok, e.ooms, e.spec = m_k.dev, m_k, model.Decoder(m_k, 2), chat.Tok(MODEL_DIR), 0, None
    reqs = []
    for i, (k, lp) in enumerate((('a', None), ('b', 2))):
        s, tbl, lg = seqs[k, True]
        r = engine.Request(ids[k], [], None, max_tokens=4, temperature=0, logprobs=lp, tok=e.tok)
        r.seq, r.tbl, r.logits = s, tbl, lg[-1:]
        e.to_decode(r, i)
        reqs.append(r)
    want_t = [int(r.out[0]) for r in reqs]
    seen, lps = [], []
    orig = e.dec.step

    def spy(rows, bits=None):
        lg, tk = orig(rows, bits)
        seen.append(lg.argmax(-1).tolist())
        lps.append(e.dec.lps)  # (the logprobs request is the last row: its top-1 id is its greedy token)
        return lg, tk
    e.dec.step = spy
    while not all(r.done for r in reqs):
        e.decode_step([r for r in reqs if not r.done])
    glue = all(r.err is None for r in reqs) and [r.out[1:] for r in reqs] == [list(c) for c in zip(*seen)] and \
        want_t == [int(seqs[k, True][2][-1].argmax()) for k in CUTS] and \
        any(lps) and all(lp is None or int(lp[-1][1]) == s[-1] for lp, s in zip(lps, seen))
    ok &= glue
    print(f'3 engine decode glue (plain + logprobs rows, greedy == argmax == top-1 logprob): {glue}; outputs '
          f'{[r.out for r in reqs]}', flush=True)
    print('ALL OK' if ok else 'FAILED')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
