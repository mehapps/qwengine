"""CPU, no model: a slow prefill chunk / request start is logged (and counted) only when it compiled a Triton kernel
or captured a graph (a long chunk alone is normal); every kernel compiled mid-serving counts in jit_compiles.
Run: PATH=$PWD/.venv/bin:$PATH python tests/test_slow_log.py"""
import contextlib
import io
import os
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, os.path.dirname(__file__))
from test_batch_sched import FakeEngine, run  # noqa: E402
import model  # noqa: E402
import server  # noqa: E402

if __name__ == '__main__':
    server.SLOW_S = 0.1
    eng = FakeEngine(slots=4, chunk_s=0.15, step_s=0.01)
    eng.dec, eng.spec = SimpleNamespace(graphs={}), SimpleNamespace(df=SimpleNamespace(graphs={}))
    chunk, start = eng.prefill_chunk, eng.start

    def chunk2(r, n):  # chunk 2 of 'c' "compiles" a kernel; every chunk is slow (0.15 s)
        if r.name == 'c' and r.a == 1:
            model.JIT.append('qsa._scan_kernel')
        return chunk(r, n)

    def start2(r):  # the start of 'g' "captures" a drafter graph, slowly
        start(r)
        if r.name == 'g':
            time.sleep(0.15)
            eng.spec.df.graphs[('b', 1)] = 0
    eng.prefill_chunk, eng.start = chunk2, start2
    m0 = dict(server.M)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run(eng, [(0, 'p:3:2', 0), (0.05, 'c:3:2', 0), (0.1, 'g:1:2', 0)])
    log = buf.getvalue()
    server.SLOW_S = 0.25
    lines = [x for x in log.splitlines() if x.startswith('slow ')]
    assert len(lines) == 2, log
    assert any(x.startswith('slow prefill chunk (1..2 of') and "kernels compiled ['qsa._scan_kernel']" in x
               for x in lines), lines
    assert any(x.startswith('slow request start') and "drafter [('b', 1)]" in x for x in lines), lines
    assert server.M['slow_prefills'] == m0['slow_prefills'] + 2, server.M
    assert server.M['jit_compiles'] == m0['jit_compiles'] + 1, server.M
    print('slow prefill chunk / start logged only with a compile or capture; jit_compiles counted')
    print('ALL OK')
