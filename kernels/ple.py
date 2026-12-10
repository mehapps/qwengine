"""PLE, the hashed n-gram embedding injected at the start of layer 1 (ref.ngram_rows / ref.ple).

Batch shape [B, n]: B sequences of n tokens each (decode n = 1, verify n = k + 1, prefill B = 1). Per-sequence state
lives in slot-indexed pools: ple_ids [S, 2] int64 (ids at t-2, t-1, after EOS resets) and ple_conv [S, 9, 8192] bf16
(the conv input of the last 9 tokens). Kernels read the state; commit_* (torch, graph-safe) advance it afterwards,
by n tokens or by the accepted count of a speculative verify.

The n-gram history rule of ref.ngram_rows, in closed form (parallel over t): with e = [a, b, ids...] (state first),
prev1[t] = e[t+1] and prev2[t] = EOS if e[t+1] == EOS else e[t].

API
    rows = ngram(ids, ple_ids, slots, mult, sizes, offsets)   ids [B, n] int64 -> table rows [B, n, 16] int64
    emb = fetch(table, rows)        rows -> [B * n, 2048] e4m3 on rows.device (16 rows of 128 per token). v1: the CPU
                                    gathers from the mmapped checkpoint (ARCHITECTURE §14.1; one host sync). This is
                                    the one function a pinned zero-copy GPU gather replaces later.
    table = Table(model_dir)        the mmapped n-gram shards and their scalar scale (table.scale)
    table.prefetch(rows)            start reading rows' pages in the background (the next prefill chunk's, while this
                                    one runs); a cold row is a random 4 KB SSD read
    gated, normed = gate(kp, v, x, wk, wq, wc, normed=None, prev=None)
                                    kp = (emb @ key_proj^T) * scale [T, 8192], v = (emb @ value_proj^T) * scale
                                    [T, 2048] (any row strides: column views of one GEMM), x [T, 8192] residual; norm weights [8192]. -> gated fp32, normed bf16
                                    (into normed if given, e.g. a speculative verify's record). prev = (y [T, 2048],
                                    inj [T, 4]): first x += y * inj per stream, in place (hc.write).
    conv(x, gated, normed, w, hist, slots)
                                    in place: x[b, t] += gated + silu(dilated causal conv (k 4, d 3) of normed with
                                    history hist[slots[b]] (the 9 rows before the chunk)); w [8192, 1, 4] or [8192, 4]
    commit_ids(ple_ids, slots, ids, counts=None); commit_hist(hist, slots, rows, counts=None)
                                    advance the state by counts[b] (default n) tokens / rows (rows [B, n, C]).
"""
import ctypes
import json
import mmap
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch
import triton
import triton.language as tl

from .common import commit_hist, cvt, sigmoid, silu, to_bf16  # noqa: F401 (commit_hist is part of this API)
from .common import PDL, gdc_launch_dependents, gdc_wait

EOS = 248044
D, C = 2048, 8192
MADV_POPULATE_READ = 22  # (Linux >= 5.14)


@triton.jit
def _ngram_kernel(ids_ptr, st_ptr, slots_ptr, m_ptr, size_ptr, off_ptr, rows_ptr, n, EOS: tl.constexpr,
                  BT: tl.constexpr):
    b = tl.program_id(1)
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    tm = t < n
    st = st_ptr + tl.load(slots_ptr + b).to(tl.int64) * 2

    cur = tl.load(ids_ptr + b * n + t, mask=tm, other=0)
    # e[i] = state[i] for i < 2 else ids[i - 2]; p1 = e[t + 1], p2 = e[t] unless p1 is EOS
    p1 = tl.where(t < 1, tl.load(st + 1), tl.load(ids_ptr + b * n + t - 1, mask=tm & (t >= 1), other=0))
    p2 = tl.where(t < 2, tl.load(st + tl.minimum(t, 1), mask=tm, other=0),
                  tl.load(ids_ptr + b * n + t - 2, mask=tm & (t >= 2), other=0))
    p2 = tl.where(p1 == EOS, EOS, p2)
    h2 = (cur * tl.load(m_ptr)) ^ (p1 * tl.load(m_ptr + 1))
    h3 = h2 ^ (p2 * tl.load(m_ptr + 2))
    j = tl.arange(0, 16)
    h = tl.where(j[None, :] < 8, h2[:, None], h3[:, None])
    s = tl.load(size_ptr + j)[None, :]
    r = h % s
    r = tl.where(r < 0, r + s, r)  # torch.remainder (the GPU's % truncates)
    tl.store(rows_ptr + (b * n + t[:, None]) * 16 + j[None, :], r + tl.load(off_ptr + j)[None, :], mask=tm[:, None])


def ngram(ids, ple_ids, slots, mult, sizes, offsets):
    B, n = ids.shape
    rows = torch.empty(B, n, 16, dtype=torch.int64, device=ids.device)
    BT = 32
    _ngram_kernel[(triton.cdiv(n, BT), B)](ids.contiguous(), ple_ids, slots, mult, sizes, offsets, rows, n, EOS=EOS,
                                           BT=BT)
    return rows


class Table:
    """The FP8 n-gram table as mmapped shards (equal row counts, as stored), gathered on the CPU. Cold rows are random
    4 KB reads: an SSD only gets near its IOPS with many in flight, so a big gather is split over IO threads and a small
    one (decode) first hints every row's page with POSIX_FADV_WILLNEED (QD1: ~2 ms per 16 cold rows; hinted: ~0.5).
    The hints cost ~0.8 us per row, so once warm() has cached and mapped the whole table they stop (self.hint = 0), and
    come back for the next HINTS small gathers after a slow one (an evicted page)."""

    IO_THREADS = 32  # blocked on the SSD, not on a core
    HINTS = 16  # (replayed real verifies, ~16 of 128 rows cold: 16 hints mean ~105 us per gather, 1024 ~175: hinting
    # ~90% of gathers at ~0.7 us per row cost more than the cold rows it sped up; 8..32 measure the same)

    def __init__(self, model_dir, prefix='model.language_model.layers.1.ple.ple_embedding.ngram_embedding.'):
        with open(os.path.join(model_dir, 'model.safetensors.index.json')) as f:
            wmap = json.load(f)['weight_map']
        self.shards, self.fd, self.base, self.mm, maps, fds = [], [], [], [], {}, {}
        for i in range(sum(1 for k in wmap if k.startswith(prefix + 'shard_'))):
            name = f'{prefix}shard_{i}.weight'
            path = os.path.join(model_dir, wmap[name])
            with open(path, 'rb') as f:
                hlen = int.from_bytes(f.read(8), 'little')
                meta = json.loads(f.read(hlen))[name]
            assert meta['dtype'] == 'F8_E4M3'
            mm = maps.setdefault(path, np.memmap(path, np.uint8, 'r'))
            a, z = meta['data_offsets']
            # (a plain ndarray view: indexing a np.memmap costs ~3 us more per row)
            self.shards.append(mm[8 + hlen + a:8 + hlen + z].reshape(meta['shape']).view(np.ndarray))
            self.fd.append(fds.setdefault(path, os.open(path, os.O_RDONLY)))
            self.base.append(8 + hlen + a)
            self.mm.append(mm.ctypes.data)  # the file's map address (whole-file map: offset == file offset)
        for mm in maps.values():  # a miss reads its 4 KB page, not the default 128 KB around it (2.3x faster cold)
            mm._mmap.madvise(mmap.MADV_RANDOM)
        self.per_shard = self.shards[0].shape[0]
        # every shard as one numpy gather: a read-only view of 128-byte items at every byte address from the lowest
        # shard to the highest (only rows are ever read; the gaps between the file maps are never touched), so a small
        # gather is one fancy index (~0.05 us per row vs ~0.5 for a per-row copy loop)
        lo = min(a.ctypes.data for a in self.shards)
        span = max(a.ctypes.data + a.nbytes for a in self.shards) - lo
        self.off = np.array([a.ctypes.data - lo for a in self.shards], np.int64)
        self.flat = np.asarray(type('Raw', (), {'__array_interface__': dict(
            data=(lo, True), shape=(span - 127,), strides=(1,), typestr='|V128', version=3)})())
        self.hint = 1 << 62  # small gathers left that hint their rows first
        self.io = ThreadPoolExecutor(self.IO_THREADS, 'ple-io')
        self.bg = ThreadPoolExecutor(1, 'ple-prefetch')
        name = prefix + 'weight_scale'
        path = os.path.join(model_dir, wmap[name])
        with open(path, 'rb') as f:
            hlen = int.from_bytes(f.read(8), 'little')
            meta = json.loads(f.read(hlen))[name]
            f.seek(8 + hlen + meta['data_offsets'][0])
            self.scale = float(np.frombuffer(f.read(4), np.float32)[0])

    def _copy(self, rows, out, idx):
        """out[idx] = the bytes of rows[idx] (numpy releases the GIL in the copy: the IO threads fault in parallel)."""
        shard, local = np.divmod(rows[idx], self.per_shard)
        for s in np.unique(shard):
            sel = shard == s
            out[idx[sel]] = self.shards[s][local[sel]]

    def gather(self, rows):
        """rows: int64 numpy [N] -> uint8 numpy [N, 128] (the e4m3 bytes)."""
        if len(rows) <= 1024:
            t0 = time.perf_counter()
            shard, local = np.divmod(rows, self.per_shard)
            if self.hint > 0:
                self.hint -= 1
                for s, r in zip(shard.tolist(), local.tolist()):
                    os.posix_fadvise(self.fd[s], self.base[s] + r * 128, 128, os.POSIX_FADV_WILLNEED)
            # (self.off[shard] bounds-checks the shard; local is in [0, per_shard) by divmod)
            out = self.flat[self.off[shard] + local * 128].view(np.uint8).reshape(-1, 128)  # (np.take copies flat)
            if time.perf_counter() - t0 > 1e-4 + 2e-6 * len(rows):  # (cached: ~0.5 us per row; an SSD read ~80 us)
                self.hint = max(self.hint, self.HINTS)
        else:
            out = np.empty((len(rows), 128), np.uint8)
            list(self.io.map(lambda ix: self._copy(rows, out, ix), np.array_split(np.argsort(rows), 64)))
        return out

    def prefetch(self, rows):
        self.bg.submit(self.gather, rows)

    def warm(self):
        """Read the whole table into the page cache in the background (after startup, which evicts it): a cold row
        costs a decode step ~0.5 ms, and new text keeps hitting cold rows (measured 235 vs 271 tok/s). Each chunk read
        is then mapped into this process (MADV_POPULATE_READ, page-table entries only: the pages are cached by then):
        a row's first touch otherwise takes a minor fault, ~3.5 us, i.e. ~50 us per decoded token (16 rows) on new
        n-grams (measured 56 vs 6 us per 16 rows). Costs ~40 MB of page tables; the cached pages count as RssFile."""
        def run():  # (a plain read: POSIX_FADV_WILLNEED over the whole range was a no-op here)
            buf = memoryview(bytearray(1 << 20))  # (1 MB: a decode miss queues behind one small read)
            # (ctypes drops the GIL for the call; mmap.madvise holds it, stalling the decode thread up to 5 ms)
            madvise = ctypes.CDLL(None, use_errno=True).madvise
            madvise.argtypes, pop = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int], True
            for s, fd in enumerate(self.fd):
                a, n = self.base[s], self.shards[s].nbytes
                for off in range(a, a + n, len(buf)):
                    k = min(len(buf), a + n - off)
                    os.preadv(fd, [buf[:k]], off)
                    if pop:  # (page-aligned start; an older kernel says EINVAL: stop trying)
                        pop = madvise(self.mm[s] + (off & ~4095), off + k - (off & ~4095), MADV_POPULATE_READ) == 0
            if pop:  # every row cached and mapped: small gathers stop hinting
                self.hint = 0
        threading.Thread(target=run, name='ple-warm', daemon=True).start()


def fetch(table, rows):
    host = torch.from_numpy(table.gather(rows.reshape(-1).cpu().numpy()))
    if rows.is_cuda:
        host = host.pin_memory()
    return host.view(torch.float8_e4m3fn).view(-1, 16 * 128).to(rows.device, non_blocking=True)


@triton.jit
def _gate_kernel(kp_ptr, v_ptr, skp, sv, x_ptr, y_ptr, inj_ptr, wk_ptr, wq_ptr, wc_ptr, g_ptr, nrm_ptr,
                 D: tl.constexpr, HAS_W: tl.constexpr):
    t, s = tl.program_id(0), tl.program_id(1)
    i = tl.arange(0, D)
    row = t * (4 * D) + s * D + i
    gdc_wait()
    gdc_launch_dependents()
    kp = tl.load(kp_ptr + t * skp + s * D + i).to(tl.float32)
    key = kp * tl.rsqrt(tl.sum(kp * kp, 0) / D + 1e-6) * (1.0 + tl.load(wk_ptr + s * D + i).to(tl.float32))
    x = tl.load(x_ptr + row).to(tl.float32)
    if HAS_W:  # the previous block's pending write-back x += y * inj (hc.write), stored for conv to add to
        xs = cvt(x + tl.load(y_ptr + t * D + i).to(tl.float32) * tl.load(inj_ptr + t * 4 + s), x_ptr.dtype.element_ty)
        tl.store(x_ptr + row, xs)
        x = xs.to(tl.float32)
    q = x * tl.rsqrt(tl.sum(x * x, 0) / D + 1e-6) * (1.0 + tl.load(wq_ptr + s * D + i).to(tl.float32))
    g = tl.sum(key * q, 0) / 45.254833995939045  # sqrt(2048)
    g = tl.where(g > 0, 1.0, tl.where(g < 0, -1.0, 0.0)) * tl.sqrt(tl.maximum(tl.abs(g), 1e-6))
    gated = sigmoid(g) * tl.load(v_ptr + t * sv + i).to(tl.float32)
    normed = gated * tl.rsqrt(tl.sum(gated * gated, 0) / D + 1e-6) * (1.0 + tl.load(wc_ptr + s * D + i).to(tl.float32))
    tl.store(g_ptr + row, gated)
    tl.store(nrm_ptr + row, to_bf16(normed))


def gate(kp, v, x, wk, wq, wc, normed=None, prev=None):
    T = x.shape[0]
    gated = torch.empty(T, C, device=x.device)
    normed = torch.empty(T, C, dtype=torch.bfloat16, device=x.device) if normed is None else normed
    assert normed.is_contiguous() and x.is_contiguous() and kp.stride(1) == v.stride(1) == 1  # (rows: any stride)
    y, inj = (t.contiguous() for t in prev) if prev is not None else (x, x)
    _gate_kernel[(T, 4)](kp, v, kp.stride(0), v.stride(0), x, y, inj, wk, wq, wc, gated, normed, D=D,
                         HAS_W=prev is not None, num_warps=4, launch_pdl=PDL)
    return gated, normed


@triton.jit
def _conv_kernel(x_ptr, g_ptr, nrm_ptr, w_ptr, h_ptr, hs, slots_ptr, n, C: tl.constexpr, BT: tl.constexpr,
                 BC: tl.constexpr):
    b = tl.program_id(2)
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    tm = t < n
    gdc_wait()
    gdc_launch_dependents()
    hist = h_ptr + tl.load(slots_ptr + b).to(tl.int64) * hs
    acc = tl.zeros([BT, BC], tl.float32)
    for j in tl.static_range(4):
        src = t - (3 - j) * 3  # < 0: from the 9-row history
        new, old = (tm & (src >= 0))[:, None], (tm & (src < 0))[:, None]
        xin = tl.where(new, tl.load(nrm_ptr + (b * n + src[:, None]) * C + c[None, :], mask=new, other=0.),
                       tl.load(hist + (9 + src[:, None]) * C + c[None, :], mask=old, other=0.))
        acc += xin.to(tl.float32) * tl.load(w_ptr + c * 4 + j).to(tl.float32)[None, :]
    off = (b * n + t[:, None]) * C + c[None, :]
    y = tl.load(x_ptr + off, mask=tm[:, None]).to(tl.float32) + tl.load(g_ptr + off, mask=tm[:, None]) + silu(acc)
    tl.store(x_ptr + off, cvt(y, x_ptr.dtype.element_ty), mask=tm[:, None])


def conv(x, gated, normed, w, hist, slots):
    """x, gated, normed: [B * n, 8192] (rows sequence-major); hist [S, 9, 8192] (inner dims contiguous)."""
    B = len(slots)
    n = x.shape[0] // B
    BT, BC = 16, 256
    assert hist.stride(1) == C and hist.stride(2) == 1
    _conv_kernel[(triton.cdiv(n, BT), C // BC, B)](x, gated, normed, w.reshape(C, 4).contiguous(), hist,
                                                   hist.stride(0), slots, n, C=C, BT=BT, BC=BC, num_warps=4,
                                                   launch_pdl=PDL)


def commit_ids(ple_ids, slots, ids, counts=None):
    B, n = ids.shape
    e = torch.cat([ple_ids[slots.long()], ids], 1)  # [B, 2 + n]
    cnt = torch.full((B,), n, device=ids.device) if counts is None else counts.long()
    b1 = e.gather(1, (cnt + 1)[:, None])
    b0 = torch.where(b1 == EOS, EOS, e.gather(1, cnt[:, None]))
    ple_ids.index_copy_(0, slots.long(), torch.cat([b0, b1], 1))


@triton.jit(do_not_specialize=['n'])  # (one compile for every n)
def _accepted_kernel(fed_ptr, smp_ptr, cnt_ptr, n, R: tl.constexpr):
    i = tl.arange(0, R)
    m = i < n - 1
    f = tl.load(fed_ptr + 1 + i, mask=m, other=0)
    s = tl.load(smp_ptr + i, mask=m, other=0)
    tl.store(cnt_ptr, (tl.min(tl.where(m & (f != s), i, n - 1), 0) + 1).to(tl.int32))


def accepted(fed, sampled, n, cnt):
    """cnt[0] = spec.settle's emitted count of a verify of n rows, on the device: 1 + the leading drafts fed[1:n] equal
    to the rows' samples sampled[:n - 1] (fed: the rows' tokens, anchor first). One launch, no host read: the commit
    can queue behind its verify (model.Decoder.verify(commit=True))."""
    assert 1 < n <= 16, n
    _accepted_kernel[(1,)](fed, sampled, cnt, n, R=16, num_warps=1)


def compile_cases():
    yield ('ple.ngram', _ngram_kernel, dict(ids_ptr='*i64', st_ptr='*i64', slots_ptr='*i32', m_ptr='*i64',
                                            size_ptr='*i64', off_ptr='*i64', rows_ptr='*i64', n='i32'),
           dict(EOS=EOS, BT=32), 4)
    yield ('ple.gate', _gate_kernel, dict(kp_ptr='*bf16', v_ptr='*bf16', skp='i32', sv='i32', x_ptr='*fp32',
                                          y_ptr='*fp32', inj_ptr='*fp32',
                                          wk_ptr='*bf16', wq_ptr='*bf16', wc_ptr='*bf16', g_ptr='*fp32',
                                          nrm_ptr='*bf16'), dict(D=D, HAS_W=True), 4)
    yield ('ple.conv', _conv_kernel, dict(x_ptr='*fp32', g_ptr='*fp32', nrm_ptr='*bf16', w_ptr='*bf16', h_ptr='*bf16',
                                          hs='i64', slots_ptr='*i32', n='i32'), dict(C=C, BT=16, BC=256), 4)
