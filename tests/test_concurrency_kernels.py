"""CPU under the Triton interpreter: two long sequences on the kernel path, interleaved as server.Scheduler runs them,
give the same logits and greedy tokens as each one alone (bit for bit).
Interleaving: A starts and prefills a chunk; B is admitted, prefilled and decodes in slot 1 while A's remaining chunks
run between B's decode steps; then A joins (slot 0) and both decode batched, then B alone again.
Both contexts are past 2,051 tokens, so every prefill chunk and decode step runs the indexer selection (qsa.select),
batched over 2 sequences in the joint steps. The regression (prod 12-05): _score_kernel wrote every sequence's sort
keys into the first sequence's rows, so a batch picked groups by another sequence's scores (and by uninitialized
keys), reading positions the sequence never wrote (pages that still hold other requests' K/V).
Synthetic context: prefilling 2k tokens takes hours under the interpreter (~3 s per token), so each sequence's first P
positions are deterministic random K/V + indexer keys written straight into its pages (recurrent state zero, as after
an empty prefix); the real prompt tokens after P go through Engine.prefill_chunk.
4 layers (QSA layer 3), routed experts skipped, lm_head cut to 2,048 rows (as tests/test_engine_cache_kernels.py).
Run: TRITON_INTERPRET=1 QW_MODEL=... PATH=$PWD/.venv/bin:$PATH python tests/test_concurrency_kernels.py  (~20 min)"""
import os
import sys

assert os.environ.get('TRITON_INTERPRET') == '1', 'run under TRITON_INTERPRET=1'
os.environ.update(QW_KERNELS='1', QW_CHUNK='16', QW_MAX_BATCH='2', QW_PARK_AUTO='0', QW_GRAPH='0')
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
import engine  # noqa: E402
import kvpool  # noqa: E402
import model  # noqa: E402
import ref  # noqa: E402

V, DEC = 2048, 3  # lm_head rows; batched decode steps


def shared_only(m):
    """_k_moe without the routed experts (the interpreter needs minutes per MoE call)."""
    def moe(W, layer, x):
        g, s = m._g, 'mlp.shared_expert.'
        gu = g(x, W['k/shared_gu'])
        sh = g((torch.nn.functional.silu(gu[:, :512]) * gu[:, 512:]).to(torch.bfloat16), W[s + 'down_proj.weight'])
        return torch.sigmoid(g(x, W['mlp.shared_expert_gate.weight'])) * m._edited(W, s + 'down_proj.weight', sh)
    return moe


def start(eng, ids, P, seed):
    """A started request whose first P positions are synthetic (seeded random page rows of every pool tensor)."""
    r = eng.request(None, max_tokens=64, prompt_ids=ids, temperature=0)
    eng.start(r)
    g = torch.Generator().manual_seed(seed)
    for name, (rpp, shape, dt) in kvpool.PAGE_LAYOUT.items():
        n = P * rpp // kvpool.PAGE
        if dt == torch.uint8:  # int4 codes
            x = torch.randint(0, 256, (n, *shape), generator=g, dtype=torch.uint8)
        else:  # scales, fp8 values, bf16 keys: small and finite
            x = (torch.rand(n, *shape, generator=g) * 0.05).to(dt)
        eng.pool.put(r.tbl, name, 0, x)
    s = r.seq
    s.pos = s.rpos = r.a = r.P = P
    s.ple = tuple(ids[P - 2:P])
    return r


def step(eng, reqs, log):
    """One decode step; log[id(r)] gets each row's logits and its sampled token."""
    eng.decode_step(reqs)
    for i, r in enumerate(reqs):
        assert torch.isfinite(eng.dec.lg[i]).all()
        log.setdefault(id(r), []).append((eng.dec.lg[i].clone(), r.out[-1]))


def alone(eng, spec, steps):
    r, log = start(eng, *spec), {}
    while not eng.prefill_chunk(r):
        pass
    first = r.logits.clone()
    eng.to_decode(r, 0)
    for _ in range(steps):
        step(eng, [r], log)
    eng.finish(r)
    return first, r.out[0], log[id(r)]


def same(name, got, want):
    (lg, t0, steps), (wl, wt0, wsteps) = got, want
    assert torch.equal(lg, wl) and t0 == wt0, (name, 'prefill logits', (lg - wl).abs().max())
    assert len(steps) == len(wsteps)
    for i, ((a, ta), (b, tb)) in enumerate(zip(steps, wsteps)):
        assert torch.equal(a, b) and ta == tb, (name, f'decode step {i}', (a - b).abs().max().item(), ta, tb)
    print(f'  {name}: == alone (prefill logits, {len(steps)} decode steps bit-identical, tokens '
          f'{[t0] + [t for _, t in steps]})', flush=True)


def main():
    ref.load_edit = lambda path=None: {}
    eng = engine.Engine('cpu', max_ctx=8192, cache_dir=None, layers=4, wid='test-concurrency')
    m = eng.model
    assert m.K is not None and eng.dec is not None and eng.chunk == 16
    m._k_moe = shared_only(m)
    m.lm_head = model.Lin(m.ck.raw('lm_head.weight')[:V], m.dev, model.FP8_DENSE)
    eng.dec = model.Decoder(m, engine.SLOTS)
    toks = eng.tok.encode(open(os.path.join(os.path.dirname(HERE), 'LICENSE')).read()) * 2
    # A: 2,304 synthetic + 48 real tokens (3 chunks); B: 2,560 + 32 (2 chunks); different contexts and texts
    sa, sb = (toks[:2352], 2304, 1), (toks[100:2692], 2560, 2)
    nb = 2 + DEC + 2  # B's decode steps: during A's chunks, batched, then alone
    want_a, want_b = alone(eng, sa, DEC), alone(eng, sb, nb)
    print('alone runs done', flush=True)

    log = {}
    A = start(eng, *sa)
    assert not eng.prefill_chunk(A)                  # A: chunk 1 of 3
    B = start(eng, *sb)                              # B admitted while A is mid-prompt
    while not eng.prefill_chunk(B):
        pass
    b_first = B.logits.clone()
    eng.to_decode(B, 1)
    while True:                                      # A's chunks between B's decode steps
        step(eng, [B], log)
        if eng.prefill_chunk(A):
            break
    a_first = A.logits.clone()
    eng.to_decode(A, 0)
    for _ in range(DEC):                             # both decoding, batched (A is row 0)
        step(eng, [A, B], log)
    while len(log[id(B)]) < nb:                      # B alone again
        step(eng, [B], log)
    same('A (prefilled between B decode steps, then batched)', (a_first, A.out[0], log[id(A)]), want_a)
    same('B (decoding during A prefill, then batched)', (b_first, B.out[0], log[id(B)]), want_b)
    eng.finish(A)
    eng.finish(B)
    print('ALL OK')


if __name__ == '__main__':
    main()
