"""Does the drafter round capture as a CUDA graph? Small enough to run next to a live server (~1 GB of VRAM): the
DFlash2 weights (0.8 GB bf16), the target's embedding rows from the checkpoint (host), and a small random lm_head
stand-in instead of the real one. Steps:
  1. each piece of the round (_backbone, lattice, gumbel noise, _walk) captured on its own, eager inputs prepared
     outside: reports the first piece that breaks capture and the error;
  2. the real _capture() for greedy and sampled;
  3. graph replay == eager draft (ids, conf, q), greedy and sampled, k = 7 and 3; plus wall time per round.
Exit 1 on any failure.
Run: QW_MODEL=<NVFP4 dir> QW_DFLASH2=<drafter dir> PATH=$PWD/.venv/bin:$PATH python tests/gpu_draft_capture.py"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import dflash2  # noqa: E402
import ref  # noqa: E402
import spec  # noqa: E402

DEV = torch.device('cuda')


def fail(msg):
    print('FAILED: ' + msg, flush=True)
    sys.exit(1)


def capture(fn):
    """Capture fn() alone (after one warm-up launch on a side stream) -> None or the error."""
    try:
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            fn()
        torch.cuda.current_stream().wait_stream(side)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, capture_error_mode='thread_local'):
            fn()
        g.replay()
        torch.cuda.synchronize()
        return None
    except Exception as e:
        torch.cuda.synchronize()
        return f'{type(e).__name__}: {e}'[:400]


def main():
    embed = ref.Checkpoint.from_dir(os.environ['QW_MODEL']).raw(ref.LM + 'embed_tokens.weight')  # host, mmapped
    W = (torch.randn(len(embed), 64, generator=torch.Generator().manual_seed(0)) * 0.5).to(DEV)
    head = lambda h: h[:, :64].float() @ W.T  # noqa: E731  (stand-in lm_head: only top-16 + logits are used)
    df = dflash2.DFlash2(head, embed, device=DEV)
    if not df.graph:
        fail('DFlash2.graph is off (QW_DRAFT_GRAPH=0?)')
    st = df.state()
    df.extend(st, (torch.randn(300, 5 * dflash2.H, generator=torch.Generator().manual_seed(1)) * 3).to(DEV))
    x0, seed, step0 = 9707, 1234, st.n + 1
    print(f'drafter loaded; VRAM allocated {torch.cuda.memory_allocated() / 2**30:.2f} GiB', flush=True)

    # 1. pieces, one at a time
    b = df.gb
    b.k.copy_(st.k), b.v.copy_(st.v), b.pos.copy_(st.pos), b.x0row.copy_(df.rows(torch.tensor([x0])))
    b.p0.fill_(st.n), b.x0.fill_(x0), b.temp.fill_(0.8), b.seed.fill_(seed), b.step.fill_(step0)
    h = df._backbone(b.k, b.v, b.pos, b.p0, b.x0row)[1:]
    cand, S = df.lattice(h, b.x0)
    G = spec.gumbel(b.seed, b.step + torch.arange(7, device=DEV)[:, None], cand)
    pieces = [('_backbone', lambda: df._backbone(b.k, b.v, b.pos, b.p0, b.x0row)),
              ('lattice', lambda: df.lattice(h, b.x0)),
              ('gumbel', lambda: spec.gumbel(b.seed, b.step + torch.arange(7, device=DEV)[:, None], cand)),
              ('_walk greedy', lambda: df._walk(cand, S, 7, 0.0, None, None)),
              ('_walk sampled', lambda: df._walk(cand, S, 7, b.temp, G, None))]
    bad = []
    for name, fn in pieces:
        err = capture(fn)
        print(f'1 capture {name}: {"ok" if err is None else err}', flush=True)
        if err:
            bad.append(name)
    if bad:
        fail(f'pieces that break capture: {bad}')

    # 2. the real graphs
    for sampled in (False, True):
        df.graphs[sampled] = df._capture(sampled)
        if df.graphs[sampled] is None:
            fail(f'_capture(sampled={sampled}) failed (see the message above)')
        print(f'2 _capture(sampled={sampled}): ok', flush=True)

    # 3. graph == eager
    for sampled, T in ((False, 0.0), (True, 0.8)):
        noise = (seed, step0) if sampled else None
        for k in (7, 3):
            g = df.draft(st, x0, k, T, noise=noise)  # graph path
            e = df._eager_from_graph_inputs(st, x0, k, T, noise if sampled else (seed, step0))
            # the graph always computes 7 rows, eager k: GEMM shapes differ, so q / conf agree to rounding only (exactness
            # needs ids drawn from the q returned with them, which the graph guarantees by construction)
            same = g.ids == e[0] and torch.allclose(g.q.double(), e[2].double(), atol=1e-3, rtol=1e-2) and \
                torch.allclose(torch.tensor(g.conf, dtype=torch.float64), torch.tensor(e[3], dtype=torch.float64),
                               atol=1e-3, rtol=1e-2)
            print(f'3 sampled={sampled} k={k}: graph == eager {same} (ids {g.ids})', flush=True)
            if not same:
                fail(f'graph and eager drafts differ: graph {g.ids} {g.conf}, eager {e[0]} {e[3]}')
        for name, fn in (('graph', lambda: df.draft(st, x0, 7, T, noise=noise)),
                         ('eager', lambda: df._eager_from_graph_inputs(st, x0, 7, T, (seed, step0)))):
            fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(20):
                fn()
            torch.cuda.synchronize()
            print(f'3 sampled={sampled} {name}: {1e3 * (time.perf_counter() - t0) / 20:.2f} ms per round', flush=True)
    print(f'peak VRAM {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB')
    print('DRAFT CAPTURE PASSED')


if __name__ == '__main__':
    main()
