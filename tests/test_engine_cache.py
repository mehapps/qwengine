"""CPU, real weights, a 4-layer model (3 DeltaNet + 1 QSA layer, torch path): the prefix cache end to end. Every warm
run is compared with a cold reference run over the same chunk boundaries (int4 K/V rounding may flip across different
chunkings, so the boundaries are recorded from the runs and replayed): first-token logits bit-identical (torch.equal)
and the same greedy tokens.
1. Cold turn 1 (a chat with an image and an assistant turn: keep): snapshots at kvpool.snap_next's positions.
2. The same prompt again: restored whole from its GPU-parked end state (no prefill, no vision), same logits.
3. Turn 2 (turn 1 + reply + a new message): restored from turn 1's parked state at its end, suffix prefilled.
4. VRAM pressure (faked mem_free): the parked states go to disk; then every tree page is evicted and the pool is
   rebuilt from the cache dir (a restart): turn 3 restores turn 2's state from disk (pages from disk too).
5. An edited newest message of turn 1: restored from the deepest mid-prompt snapshot before that message.
6. A one-off prompt (no assistant / tool turn) writes nothing to disk, even when pushed out of the GPU.
7. Prefill OOM (faked once): parked states pushed out, the prompt restarts from its best restore point, same output;
   twice: OutOfMemory, pages released.
8. A preempted prefill parks its progress and resumes there (no position prefilled twice), same output.
Run: QW_MODEL=... QWEN_EDIT=... PATH=$PWD/.venv/bin:$PATH python tests/test_engine_cache.py   (~5 min, ~4 GB RAM)"""
import base64
import io
import os
import shutil
import sys
import tempfile

os.environ.setdefault('QW_CHUNK', '96')
os.environ.setdefault('QW_SNAP_EVERY', '256')
os.environ.setdefault('QW_DISK_MIN', '300')
os.environ.setdefault('QW_SNAP_MIN', '64')
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
import engine  # noqa: E402
import kvpool  # noqa: E402
from oracle.prompts import test_image  # noqa: E402

torch.set_num_threads(int(os.environ.get('QW_THREADS', 4)))
D = tempfile.mkdtemp(prefix='qwcache-engine-')
N = 3  # greedy tokens per run
CUTS = []  # (pos, n) of every Model.forward call of the current run


def png_url():
    b = io.BytesIO()
    test_image().resize((256, 192)).save(b, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()


def run(eng, msgs):
    """One greedy request through the engine steps -> (first-token logits, tokens, cached tokens, chunk cuts, images
    through the vision tower)."""
    CUTS.clear()
    v = eng.vision_images
    r = eng.request(msgs, max_tokens=N, temperature=0, effort='high')
    eng.start(r)
    while not eng.prefill_chunk(r):
        pass
    lg = r.logits.clone()
    eng.to_decode(r, 0)
    while not r.done:
        eng.decode_step([r])
    eng.finish(r)
    return lg, r.out, r.stats['cached_tokens'], list(CUTS), eng.vision_images - v


def reference(eng, msgs, cuts):
    """Cold run over the given chunk cuts (no restore, no park) -> (first-token logits, tokens)."""
    r = eng.request(msgs, max_tokens=N, temperature=0, effort='high')
    assert sum(n for _, n in cuts) == len(r.ids) and cuts[0][0] == 0, (cuts, len(r.ids))
    tbl = eng.pool.new_table()
    assert eng.pool.reserve(tbl, r.need)
    r.tbl, r.seq = tbl, eng._seq(tbl.t)
    eng._vision(r)
    for a, n in cuts:
        b, img = a + n, None
        if len(r.feats):
            sel = (r.pads >= a) & (r.pads < b)
            img = (r.feats[sel], r.pads[sel] - a) if sel.any() else None
        lg = eng.model.forward(r.seq, r.ids[a:b], r.pos3[:, a:b], img)
    r.logits = lg
    eng.to_decode(r, 0)
    while not r.done:
        eng.decode_step([r])
    eng.finish(r)
    return lg, r.out


def check(name, eng, msgs, cuts, got):
    lg, out = reference(eng, msgs, cuts)
    assert torch.equal(lg, got[0]) and out == got[1], (name, (lg - got[0]).abs().max(), out, got[1])
    print(f'  {name}: == cold reference over {len(cuts)} chunks (logits bit-identical, tokens {out})', flush=True)


def main():
    text = open(os.path.join(ROOT, 'LICENSE')).read()
    sys_m = {'role': 'system', 'content': 'You are a careful reader.'}
    u1 = {'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': png_url()}},
                                      {'type': 'text', 'text': 'Describe the image, then read: ' + text[:1400]}]}
    a1 = {'role': 'assistant', 'content': 'A red box, a blue circle and a green triangle.',
          'reasoning_content': 'Shapes on a light background.'}
    u2 = {'role': 'user', 'content': 'Summarize section 3 of the text: ' + text[1400:2600]}
    t1 = [sys_m, u1, a1, u2]
    eng = engine.Engine('cpu', max_ctx=8192, cache_dir=D, layers=4, wid='test-weights')
    fwd = eng.model.forward
    eng.model.forward = lambda s, ids, *a, **k: (CUTS.append((s.pos, len(ids))), fwd(s, ids, *a, **k))[1]
    print(f'engine up (4 layers, chunk {eng.chunk}, snapshots every {kvpool.SNAP_EVERY})', flush=True)

    # 1. cold turn 1: snapshots where snap_next puts them
    r1 = eng.request(t1, max_tokens=N, effort='high')
    g1 = run(eng, t1)
    assert g1[2] == 0 and r1.keep and g1[4] == 1
    eng.pool.flush()
    want, a, last = [], 0, 0
    while (p := kvpool.snap_next(len(r1.ids), 0, a, last, r1.newest)) is not None:
        want.append(p)
        a = last = p
    got = sorted(P for P, ks in eng.pool.states.items() if ks)
    assert want and got == want, (want, got)
    print(f'1 cold turn 1: {len(r1.ids)} tokens, {len(g1[3])} chunks, snapshots at {got} (newest message at '
          f'{r1.newest}); tokens {g1[1]}', flush=True)

    # 2. the same prompt: its parked end state, nothing prefilled, no vision
    g = run(eng, t1)
    assert g[2] == len(r1.ids) and not g[3] and not g[4]
    assert torch.equal(g[0], g1[0]) and g[1] == g1[1]
    print('2 same prompt: restored whole from the GPU park, no prefill / vision, same logits and tokens', flush=True)

    # 3. turn 2 from turn 1's parked state
    t2 = t1 + [{'role': 'assistant', 'content': 'Section 3 covers the patent license.'},
               {'role': 'user', 'content': 'Which conditions apply when redistributing it? ' + text[2600:3400]}]
    g2 = run(eng, t2)
    assert g2[2] == len(r1.ids) and g2[3][0][0] == len(r1.ids) and not g2[4], (g2[2], g2[3][:1])
    print(f'3 turn 2: {g2[2]} of {g2[2] + sum(n for _, n in g2[3])} tokens restored from the GPU park, image not '
          're-encoded', flush=True)
    check('turn 2', eng, t2, g1[3] + g2[3], g2)

    # 4. VRAM pressure -> parked states to disk; pages evicted; pool rebuilt from the dir; turn 3 from disk
    assert eng.parked
    keep = [len(e.keys) for e in eng.parked if e.keep]
    eng.mem_free = lambda: 0
    eng.free_vram(1)
    eng.mem_free = None
    eng.pool.flush()
    assert not eng.parked and all(P in eng.pool.states for P in keep), (keep, sorted(eng.pool.states))
    eng.pool._evict(len(eng.pool.evict))
    eng.pool.flush()
    assert not eng.pool.nodes
    eng.pool = eng.model.pool = kvpool.KVPool(eng.max_ctx, 'cpu', eng.pool.wid, cache_dir=D, min_free_gb=0)
    t3 = t2 + [{'role': 'assistant', 'content': 'Keep the notice and state your changes.'},
               {'role': 'user', 'content': 'Thanks. One more line on warranties?'}]
    L2 = g2[2] + sum(n for _, n in g2[3])
    g3 = run(eng, t3)
    assert g3[2] == L2 and not g3[4], (g3[2], L2)
    print(f'4 VRAM pressure: {len(keep)} parked state(s) to disk; pages evicted, pool rebuilt from the dir; turn 3 '
          f'restored {g3[2]} tokens from disk', flush=True)
    check('turn 3 (disk)', eng, t3, g1[3] + g2[3] + g3[3], g3)

    # 5. an edited newest message of turn 1: the deepest snapshot before it
    t1e = t1[:3] + [{'role': 'user', 'content': 'Instead, list three words from the text.'}]
    ge = run(eng, t1e)
    assert ge[2] == max(p for p in got if p <= r1.newest), (ge[2], r1.newest, got)
    cut = [c for c in g1[3] if c[0] < ge[2]]
    check(f'edited newest message (snapshot at {ge[2]})', eng, t1e, cut + ge[3], ge)

    # 6. a one-off prompt is never written to disk
    eng.free_vram()  # (the keep chats' parked states go to disk first)
    eng.pool.flush()
    files = set(eng.pool.files)
    one = [{'role': 'user', 'content': 'Read this: ' + text[:2000]}]
    run(eng, one)
    eng.free_vram()
    eng.pool.flush()
    assert set(eng.pool.files) == files, set(eng.pool.files) - files
    print('6 one-off prompt: parked, pushed out, nothing written to disk', flush=True)

    # 7. prefill OOM once: restart from the best restore point, same output; twice: OutOfMemory, pages back
    base, calls = eng.pool.free_pages(), [0]

    def oom_once(s, ids, *a, **k):
        calls[0] += 1
        if calls[0] == 2:
            raise torch.OutOfMemoryError('test')
        return fwd(s, ids, *a, **k)
    t4 = t3 + [{'role': 'assistant', 'content': 'There is no warranty.'},
               {'role': 'user', 'content': 'And liability? ' + text[3400:4000]}]
    eng.model.forward = lambda s, ids, *a, **k: (CUTS.append((s.pos, len(ids))), oom_once(s, ids, *a, **k))[1]
    ooms = eng.ooms
    g4 = run(eng, t4)
    assert eng.ooms == ooms + 1, eng.ooms
    assert g4[3][0] == g4[3][2] and g4[2] == g4[3][0][0], g4[3][:3]  # chunk 2 raised; the restart redid chunk 1
    check(f'OOM restart (restored {g4[2]})', eng, t4, g1[3] + g2[3] + g3[3] + g4[3][2:], g4)

    def oom(*a, **k):
        raise torch.OutOfMemoryError('test')
    eng.model.forward = oom
    try:
        run(eng, t4 + [{'role': 'user', 'content': 'x'}])
        raise AssertionError('no OutOfMemory')
    except engine.OutOfMemory:
        pass
    eng.free_vram()
    assert eng.pool.free_pages() + len(eng.pool.evict) >= base, (eng.pool.free_pages(), base)
    eng.model.forward = lambda s, ids, *a, **k: (CUTS.append((s.pos, len(ids))), fwd(s, ids, *a, **k))[1]
    print('7 prefill OOM: restarted once with the same output; twice -> OutOfMemory, pages released', flush=True)

    # 8. preemption: park at a chunk boundary, resume there
    msgs = [{'role': 'user', 'content': 'Once more, slowly: ' + text[4000:6000]}]
    r = eng.request(msgs, max_tokens=N, temperature=0, effort='high')
    CUTS.clear()
    eng.start(r)
    for _ in range(3):
        eng.prefill_chunk(r)
    at = r.a
    eng.preempt_prefill(r)
    assert r.tbl is None and any(e.owner is r for e in eng.parked)
    eng.start(r)
    assert r.P == at and not any(e.owner is r for e in eng.parked), (r.P, at)
    while not eng.prefill_chunk(r):
        pass
    lg = r.logits.clone()
    eng.to_decode(r, 0)
    while not r.done:
        eng.decode_step([r])
    eng.finish(r)
    assert [p for p, _ in CUTS] == sorted({p for p, _ in CUTS}), CUTS  # no position prefilled twice
    check(f'preempted at {at}, resumed there', eng, msgs, list(CUTS), (lg, r.out))
    print('ALL OK')


if __name__ == '__main__':
    try:
        main()
    finally:
        shutil.rmtree(D, ignore_errors=True)
