"""Engine: tokenizer + image preprocessing + model + sampling, as the steps server.Scheduler interleaves: request() ->
start() -> prefill_chunk()... -> to_decode(slot) -> decode_step([reqs])... -> finish(). A Request holds everything a
paused request needs (parser, stop matcher, grammar matcher, seed, tokens so far). generate() runs one request through
the same steps (tests, tools). Adapted from inkgine's engine.py (same authors, Apache-2.0): Request / step API,
logit processors, logprob entries, the feed / stop logic, park / restore, the snapshot schedule and the OOM / VRAM
pressure paths; the model, state and image paths are new.

Memory: one kvpool.KVPool of pages shared by every sequence (ARCHITECTURE §3.5). start() restores the longest cached
prefix, then reserves pages for prompt + max_tokens (NoRoom when the pool can't, even after pushing parked states out:
the scheduler requeues). Up to QW_MAX_BATCH sequences decode together (kernel path: model.Decoder slots, one CUDA graph
per batch bucket; torch path, CPU: one eager step per request), one prefill chunk at a time between decode steps.

Prefix cache (ARCHITECTURE §5; exact, decision 6): a restore = the pages of [0, P) + the sequence's state saved at P,
then the prompt is prefilled from P. Keys per position: the token id, image pads -1 - (image bytes hash + index) %
2^62 (Request.keys); the pool's chain hash adds the weights id (QWEN_EDIT included) + FORMAT, and the engine adds the
state layout (kernel / torch path), so no state is ever read into another layout or model. Sources, longest first:
- GPU-parked states (park): at the end of every prompt >= QW_SNAP_MIN tokens the state (~62 MiB) + last logits are
  cloned and the pages published to the tree; QW_PARK_AUTO of these, LRU. A preempted prefill parks its progress the
  same way (owned by the request, outside that count; dropped when it resumes or is cancelled). An unparked entry
  goes to disk if it is worth it (keep: continued chats >= QW_DISK_MIN tokens, preempted prompts >= QW_DISK_MIN).
- disk: those end states + mid-prompt snapshots (kvpool.snap_next, QW_SNAP_EVERY; only for keep prompts), pages
  spilled from the tree. Prefill chunks end on snapshot positions; a snapshot position advances even when its write is
  skipped (inkgine 2026-11-28).
Images whose pads all lie in the restored prefix skip the vision tower.
VRAM: before each prefill chunk free_vram asks for QW_VRAM_MARGIN_MB (scaled to the chunk); short, it returns the
allocator cache and pushes parked states out (LRU, to disk if keep). A prefill OOM frees all of that and restarts the
prompt once from its best restore point, then OutOfMemory (503); a decode OOM frees it and fails the batch with 503
(inkgine 2026-11-21: never a 500).
Speculative decoding (phase 4) plugs in at decode_step: with eng.spec set, spec.step(eng, reqs) runs the step instead
(drafts, one verify forward, then accept() feeds each request's accepted tokens).
Sampled tokens depend only on (seed, position): on the host through Exp(1) noise (pos_noise), on the device through
sample.py's counter-hash Gumbel noise. Either way a seeded request is reproducible however it was scheduled. The kernel
path samples every decode row on the device (grammar bitmasks, min_tokens ban and logprobs included); the host
(_take) samples each request's first token and every token on the torch path.
"""
import base64
import functools
import hashlib
import math
import mmap
import os
import threading
import time
import urllib.request
from types import SimpleNamespace

import numpy as np
import torch

import chat
import grammar
import model
import vision_pre
from kvpool import CACHE_DIR, SNAP_EVERY, KVPool, snap_next, weights_id

MODEL_DIR = os.environ.get('QW_MODEL', os.path.expanduser('~/llm/models/Qwen4-35B-A3B-NVFP4'))
CHUNK = int(os.environ.get('QW_CHUNK', 4096))
SLOTS = int(os.environ.get('QW_MAX_BATCH', 4))       # sequences decoding together (decode slots)
DEFAULT_MAX_TOKENS = 131072  # max_tokens None (the client set none): this, capped to the context the prompt leaves
DISK_MIN = int(os.environ.get('QW_DISK_MIN', 2048))  # chats worth a disk copy (and snapshots) from this length
PARK_AUTO = int(os.environ.get('QW_PARK_AUTO', 2))   # end-of-prompt states parked on the GPU (~62 MiB each), LRU
SNAP_MIN = int(os.environ.get('QW_SNAP_MIN', 512))   # shorter prompts are cheaper to re-prefill: never parked
# free VRAM wanted before a full QW_CHUNK prefill chunk (its transient peak, ARCHITECTURE §4 ~2 GiB at 4k [e], + a
# floor); a chunk of n tokens asks MARGIN * max(n, chunk / 2) / chunk. Below it parked states are pushed out.
MARGIN = int(os.environ.get('QW_VRAM_MARGIN_MB', 2560)) << 20


class BadRequest(ValueError):
    """The request can't be served as sent (-> HTTP 400)."""


class OutOfMemory(Exception):
    """CUDA out of memory after the restart path (-> HTTP 503; the client may retry)."""


class NoRoom(Exception):
    """Not enough free KV pages now: the scheduler requeues the request."""


def image_bytes(part):
    url = part.get('image_url', part.get('image'))
    url = url.get('url') if isinstance(url, dict) else url
    if not isinstance(url, str):
        raise BadRequest('image part without url')
    if url.startswith('data:'):
        return base64.b64decode(url.split(',', 1)[1])
    if url.startswith(('http://', 'https://')):
        with urllib.request.urlopen(url, timeout=30) as r:
            return r.read(64 << 20)
    raise BadRequest('image url must be data: or http(s)')


def drop_host_pages(ck, keep=('embed_tokens.weight', 'ple_embedding.ngram_embedding.')):
    """Unmap and drop from the page cache ref.Checkpoint ck's mmapped pages of every tensor except `keep`'s (read on
    the host per token: the token embedding, the PLE table). The rest went to the GPU at load, but its mapped pages (~18
    GB) stay resident and the PLE table's pages are evicted first: each decode token then waits on ~16 random SSD reads
    (~0.6 ms at B = 1). Only whole pages inside dropped tensors; a later read still works (it faults back in)."""
    P = mmap.PAGESIZE
    for path, mm in ck._maps.items():
        kept = sorted((base + a, base + b) for n, (p, base, meta) in ck.loc.items()
                      if p == path and any(x in n for x in keep) for a, b in [meta['data_offsets']])
        drop, at = [], 0
        for a, b in kept + [(len(mm), len(mm))]:  # the gaps between kept tensors, pages strictly inside them
            lo, hi = -(-at // P) * P, a // P * P
            if hi > lo:
                drop.append((lo, hi - lo))
            at = max(at, b)
        fd = os.open(path, os.O_RDONLY)
        try:
            for a, n in drop:
                mm._mmap.madvise(mmap.MADV_DONTNEED, a, n)  # out of this process's page tables (pages stay cached)
                os.posix_fadvise(fd, a, n, os.POSIX_FADV_DONTNEED)  # then out of the cache (unless mapped elsewhere)
        finally:
            os.close(fd)


def pos_noise(seed, pos, V, dev):
    """Exp(1) noise [V] for the token at position pos of a request with this seed (clamped > 0)."""
    h = hashlib.blake2b(f'{int(seed)}/{int(pos)}'.encode(), digest_size=8).digest()
    gen = torch.Generator(device=dev)
    gen.manual_seed(int.from_bytes(h, 'little') >> 1)
    return torch.empty(V, device=dev).exponential_(generator=gen).clamp_(min=torch.finfo(torch.float32).tiny)


def row_bits(c, s=None):
    """Constraint c's next-token bitmask (int32 [VOCAB / 32], host; xgrammar's layout) in state s (default its own),
    allowing what its mask() leaves finite; None: no mask ('free'). 'json': the current matcher's fill (a verify row
    walk() recorded passes its bits row instead)."""
    s = c.state if s is None else s
    if s == 'json':
        c.m.fill_next_token_bitmask(c.bits)
        return c.bits[0]
    if s == 'free':
        return None
    if s == 'start':
        return _const_bits(keep=(chat.TOOL_O,))
    if isinstance(c, grammar.ToolCall) and c._thought(s):
        return _const_bits(keep=(chat.THINK_C,))
    return _const_bits(ban=(*chat.EOS, chat.TOOL_O))  # thinking before a forced call / a JSON reply


@functools.lru_cache
def _const_bits(keep=None, ban=()):
    a = np.zeros(grammar.VOCAB, bool) if keep else np.ones(grammar.VOCAB, bool)
    a[list(keep or ())], a[list(ban)] = True, False
    return torch.from_numpy(np.packbits(a, bitorder='little').view(np.int32).copy())  # bit j of word w: token 32w + j


class Request:
    """One generation, driven by server.Scheduler through the Engine steps (or by Engine.generate). emit(kind, value)
    gets ('delta', (reasoning | content, text[, logprob entries])) and ('delta', (call_*, ...)); the scheduler adds
    done / errors."""

    def __init__(self, ids, images, pos3, max_tokens=0, temperature=1.0, top_p=1.0, top_k=0, seed=None, think=False,
                 response_format=None, stop=None, stats=None, emit=None, prio=0, cancel=None, logprobs=None,
                 presence_penalty=0.0, frequency_penalty=0.0, repetition_penalty=1.0, logit_bias=None, min_p=0.0,
                 min_tokens=0, stop_ids=None, tool_force=None, one_call=False, tok=None, tools=None, keep=False,
                 newest=None, spec=None, prediction=None, **_):
        self.spec_on, self.pred, self.sp = spec is not False, list(prediction or ()), None  # sp: spec.Spec, when on
        self.ids, self.images, self.pos3 = ids, images, pos3  # images: [(pixels, grid, bytes hash)] in prompt order
        self.keys = cache_keys(ids, images)
        self.need, self.keep, self.newest = len(ids) + max_tokens, keep, newest
        self.max_tokens, self.temperature, self.top_p, self.top_k = max_tokens, temperature, top_p, top_k
        self.emit, self.stats = emit or (lambda *a: None), {} if stats is None else stats
        self.prio, self.cancel = prio, cancel or threading.Event()
        self.seed = seed if seed is not None else int.from_bytes(os.urandom(8), 'little')
        self.parser = chat.Parser(tok, think=think, tools=tools)
        self.stopper = chat.Stop(stop) if stop else None
        # forced call: reasoning gets at most half the budget, so the call always fits
        self.cons = grammar.ToolCall(tool_force, think_max=max_tokens // 2) if tool_force is not None else \
            grammar.Json(response_format, not think) if response_format is not None else None
        self.lp, self.lp_pend = logprobs, []  # logprobs: None (off) or the top_logprobs count
        pen = (presence_penalty, frequency_penalty, repetition_penalty)
        self.pen = None if pen == (0, 0, 1) else pen
        self.bias = None if not logit_bias else (torch.tensor(list(logit_bias)),
                                                 torch.tensor(list(logit_bias.values()), dtype=torch.float))
        self.min_p, self.min_tokens, self.stop_ids, self.one_call = min_p, min_tokens, set(stop_ids or ()), one_call
        self.on_host = self.cons is not None  # host work per decode step (the grammar's next-token mask): spec cost
        self.ban = list(chat.EOS) + sorted(self.stop_ids)  # held off until min_tokens
        self.out, self.n_reason, self.err = [], 0, None
        self.seq = self.tbl = self.slot = self.feats = self.logits = None
        self.a = self.P = self.snap = 0  # next prefill position; restored prefix; deepest snapshot (snap_next's last)
        self.done = self.hit = self.oomed = self.solo = False
        self.t_start = self.t1 = time.time()


def cache_keys(ids, images):
    """Prefix-cache key per position: the token id, or for image pads -(1 + (image bytes hash + index) % 2^62)."""
    k = torch.tensor(ids, dtype=torch.long)
    pads, off = (k == chat.IMAGE_PAD).nonzero().flatten(), 0
    for _, g, h in images:
        n = g[1] * g[2] // 4
        k[pads[off:off + n]] = -1 - (h + torch.arange(n)) % (1 << 62)
        off += n
    return k


class Engine:
    def __init__(self, device='cuda', max_ctx=None, cache_dir=CACHE_DIR, layers=40, wid=None):
        """cache_dir None: no disk tier (GPU parking still on; park_auto = 0 turns it off). layers < 40: a truncated
        model (tests). wid: the weights id (default: kvpool.weights_id of QW_MODEL + QWEN_EDIT)."""
        self.dev = torch.device(device)
        self.max_ctx = max_ctx or int(os.environ.get('QW_MAX_CTX', 1 << 20 if self.dev.type == 'cuda' else 32768))
        self.tok = chat.Tok(MODEL_DIR)
        self.vcfg = vision_pre.config(MODEL_DIR)
        kern = model.use_kernels(self.dev) is not None
        wid = wid or (weights_id(MODEL_DIR, cache_dir) if cache_dir else 'no-disk-cache')
        # the state blob's layout differs by path (and the torch path's optional bf16 ring): part of the cache key
        wid += f'/{"kern" if kern else "torch"}{model.RING or ""}' + ('' if layers == 40 else f'/L{layers}')
        self.pool = KVPool(self.max_ctx, self.dev, wid, cache_dir=cache_dir)
        self.model = model.Model(MODEL_DIR, self.dev, self.pool, layers=layers)
        if self.model.kernels:
            print(f'kernels: {", ".join(self.model.kernels)}; torch for the rest', flush=True)
        self.chunk, self.slots, self.park_auto = CHUNK, SLOTS, PARK_AUTO
        self.dec = model.Decoder(self.model, SLOTS) if self.model.K is not None else None
        self.slot_seq = [None] * SLOTS   # torch path: a decode state per slot
        self.parked, self.ooms, self.vision_images = [], 0, 0
        # free = the driver's free + what torch's allocator holds unused (a finished chunk's workspace stays cached:
        # counting it as used would push the parked states out before every chunk); tests fake it
        self.mem_free = (lambda: torch.cuda.mem_get_info()[0] + torch.cuda.memory_reserved()
                         - torch.cuda.memory_allocated()) if self.dev.type == 'cuda' else None
        # speculative decoding (spec.Runner: DFlash2 + prompt copies; decode_step hands it the step). On by default on
        # CUDA when the drafter weights are there; QW_SPEC=0 turns it off, QW_SPEC=1 forces it on (also on CPU)
        import dflash2
        import spec
        want = os.environ.get('QW_SPEC', '1' if self.dev.type == 'cuda' else '0') != '0'
        self.spec = spec.Runner(self) if want and os.path.exists(os.path.join(dflash2.PATH, 'model.safetensors')) \
            else None
        if self.dev.type == 'cuda':  # (the torch path on CPU computes from the mapped weights)
            drop_host_pages(self.model.ck)
            self.model.ple_table.warm()
        grammar.compiler(self.tok)       # build the xgrammar vocab once at startup

    # ------------------------------------------------------------------ prefix cache: park / restore / snapshots
    @staticmethod
    def _state(s, clone=True):
        """The sequence's state blob (Seq.TENSORS + the PLE n-gram context), cloned or as views (disk writes copy)."""
        st = {n: getattr(s, n).clone() if clone else getattr(s, n) for n in model.Seq.TENSORS}
        st['ple_ids'] = torch.tensor(s.ple, dtype=torch.long)
        return st

    def _seq_from(self, r, tbl, P, st):
        """r continues from a saved state at P: a fresh Seq over tbl with the state copied in."""
        s = self._seq(tbl.t)
        for n in model.Seq.TENSORS:
            getattr(s, n).copy_(st[n])
        s.pos, s.ple = P, tuple(st['ple_ids'].tolist())
        s.rpos = int(r.pos3[:, P - 1].max()) + 1  # (as Model.post sets it after a chunk ending at P)
        r.logits = st['lg'].clone() if P == len(r.ids) else None
        return s

    def _park(self, keys, s, tbl, lg, keep, owner=None):
        """Keep sequence s (pages tbl) at len(keys) on the GPU: shared pages (published to the tree) + a cloned state
        blob. lg: the prompt's last logits (an end-of-prompt state; a preempted prefill has none). owner: the preempted
        request."""
        P = len(keys)
        try:  # near the memory limit the clone can OOM: skip parking, the finished prefill stays good
            st = self._state(s)
            if lg is not None:
                st['lg'] = lg.clone()
            tbl = self.pool.fork(tbl, P)
        except torch.OutOfMemoryError:
            print(f'park skipped at {P} tokens: CUDA OOM', flush=True)
            return
        if tbl is None:
            return
        self.pool.publish(tbl, keys, P, keep)
        if owner is None:  # an earlier turn of this chat (a prefix of it): superseded, no disk write
            old = [e for e in self.parked if e.owner is None and len(e.keys) <= P and torch.equal(keys[:len(e.keys)],
                                                                                                    e.keys)]
            self._unpark(old, disk=False)
        self.parked.append(SimpleNamespace(keys=keys.clone(), tbl=tbl, st=st, keep=keep, owner=owner))
        auto = [e for e in self.parked if e.owner is None]
        self._unpark(auto[:max(0, len(auto) - self.park_auto)])

    def _unpark(self, entries, disk=True):
        """Release parked entries (identity, never ==: entries hold tensors); to disk first if keep and disk."""
        for e in entries:
            self.parked = [x for x in self.parked if x is not e]
            if disk and e.keep and self.pool.dir:
                self.pool.save_state(e.tbl, e.keys, e.st)
            self.pool.release(e.tbl)

    def parked_bytes(self):
        return sum(x.numel() * x.element_size() for e in self.parked for x in e.st.values())

    def drop_parked(self, r):
        """r was cancelled while waiting after a preemption: its parked progress goes, no disk write."""
        self._unpark([e for e in self.parked if e.owner is r], disk=False)

    def free_vram(self, need=None):
        """Get free VRAM to `need` bytes: return the allocator cache, then push parked states out (LRU; to disk if
        keep). need None: all of it (OOM recovery). -> enough free now (always True on CPU)."""
        short = lambda: need is None or self.mem_free() < need  # noqa: E731
        if need is not None and (self.mem_free is None or not short()):
            return True
        if self.dev.type == 'cuda':
            torch.cuda.empty_cache()
        while self.parked and short():
            self._unpark(self.parked[:1])
            if self.dev.type == 'cuda':
                torch.cuda.empty_cache()
        return need is None or not short()

    def restore(self, r):
        """-> (Table, P, state) of the longest GPU-parked or disk-saved state whose keys prefix r.keys (an exact-length
        one only with its logits), or (None, 0, None). The table covers [0, P)."""
        keys, L = r.keys, len(r.keys)
        ok = lambda e: len(e.keys) <= L and torch.equal(keys[:len(e.keys)], e.keys) and (  # noqa: E731
            len(e.keys) < L or 'lg' in e.st)
        best = max(filter(ok, self.parked), key=lambda e: len(e.keys), default=None)
        n = len(best.keys) if best else 0
        tbl, P, st = self.pool.restore(keys, min_len=n)
        if tbl is not None and P == L and 'lg' not in st:  # a snapshot at the very end: its last token is prefilled
            self.pool.release(tbl)
            tbl, P, st = self.pool.restore(keys[:-1], min_len=n)
        if tbl is not None:
            return tbl, P, st
        if best is not None and (tbl := self.pool.fork(best.tbl, n)) is not None:
            self.parked = [e for e in self.parked if e is not best] + [best]  # LRU touch
            return tbl, n, best.st
        return None, 0, None

    def _ckpt(self, r, b):
        """Disk snapshot of r at b = r.a: publish its full pages (keep) and queue the state for disk (no clone: the
        pool enqueues the device -> host copy now, ahead of the next chunk). r.snap = b even if the write is skipped."""
        r.snap = b
        self.pool.publish(r.tbl, r.keys[:b], b, keep=True)
        if self.pool.save_ckpt(r.keys[:b], self._state(r.seq, clone=False), r.tbl):
            r.stats['ckpts'] = r.stats.get('ckpts', 0) + 1

    def _snap(self, r):
        if not (SNAP_EVERY and r.keep and self.pool.dir):
            return None
        return snap_next(len(r.ids), r.P, r.a, r.snap, r.newest)

    # ------------------------------------------------------------------ requests
    def _render(self, messages, tools, effort, image_tokens, starts=None):
        try:
            return chat.render(self.tok, messages, tools, effort, image_tokens, starts)
        except BadRequest:
            raise
        except ValueError as e:
            raise BadRequest(str(e))

    def count(self, messages, tools=None, effort=chat.DEFAULT_EFFORT, memo=None):
        """Prompt length in tokens, images sized from their headers only (input_tokens, truncation). memo: {id(part):
        tokens} across calls on the same messages (an http image is fetched once)."""
        memo = {} if memo is None else memo

        def tokens(part):
            if id(part) not in memo:
                try:
                    _, h, w = vision_pre.grid(image_bytes(part), self.vcfg)
                except BadRequest:
                    raise
                except Exception as e:
                    raise BadRequest(f'bad image: {e}')
                memo[id(part)] = h * w // 4
            return memo[id(part)]
        return len(self._render(messages, tools, effort, tokens))

    def request(self, messages, max_tokens=512, effort=chat.DEFAULT_EFFORT, tools=None, prefill_text=False,
                prompt_ids=None, **kw):
        """-> Request (tokenized, images preprocessed; BadRequest if it can't fit). prompt_ids: a raw prompt instead of
        rendered messages (/v1/completions): no template, the reply is plain text to the end-of-message token."""
        images, starts = [], []

        def tokens(part):
            raw = image_bytes(part)
            try:
                px, g = vision_pre.preprocess(raw, self.vcfg)
            except BadRequest:
                raise
            except Exception as e:
                raise BadRequest(f'bad image: {e}')
            images.append((px, g, int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), 'little')))
            return g[1] * g[2] // 4
        ids = list(prompt_ids) if prompt_ids is not None else self._render(messages, tools, effort, tokens, starts)
        if max_tokens is None:
            max_tokens = max(1, min(DEFAULT_MAX_TOKENS, self.max_ctx - len(ids)))
        if len(ids) + max_tokens > self.max_ctx:
            raise BadRequest(f'prompt {len(ids)} + max_tokens {max_tokens} > context {self.max_ctx}')
        # SSD wear: only chats likely to continue (earlier assistant/tool turns, or tools) are worth a disk copy
        keep = len(ids) >= DISK_MIN and bool(tools or {'assistant', 'tool'} & {m.get('role') for m in messages or ()})
        think = prompt_ids is None and ids[-1] == chat.THINK_O  # the prompt ends in <think>: reasoning first
        return Request(ids, images, model.mrope_positions(ids, [g for _, g, _ in images]), max_tokens, think=think,
                       tok=self.tok, tools=tools, keep=keep, newest=starts[-1] if starts else None, **kw)

    def can_start(self, r):
        """Cheap pre-check for start (no restore or disk reads while a request waits for pages)."""
        return bool(self.parked) or self.pool.can_admit(r.need)

    def uncached(self, r):
        """For the scheduler: prefill tokens r still has. Running: exact. Waiting: the prompt minus its longest
        GPU-parked prefix (disk states are not looked at: an upper bound)."""
        if r.seq is not None:
            return len(r.ids) - r.a
        k = r.keys
        return len(k) - max((len(e.keys) for e in self.parked if len(e.keys) <= len(k) and
                             torch.equal(k[:len(e.keys)], e.keys)), default=0)

    def start(self, r):
        """Restore the longest parked / saved prefix of r, then reserve pages for prompt + max_tokens (NoRoom if the
        pool is short even after pushing parked states out; nothing held then)."""
        try:
            self._start(r)
        except torch.OutOfMemoryError as e:
            self._oom(r, e)
            self._start(r)

    def _start(self, r):
        r.t_start = time.time()
        tbl, P, st = self.restore(r)
        if tbl is None:
            tbl = self.pool.new_table()
        while not self.pool.reserve(tbl, r.need):
            if not self.parked:
                self.pool.release(tbl)
                raise NoRoom(f'{-(-r.need // 256)} pages')
            self._unpark(self.parked[:1])
        r.tbl, r.P, r.a, r.feats = tbl, P, P, None
        r.seq = self._seq_from(r, tbl, P, st) if P else self._seq(tbl.t)
        if P < len(r.ids):  # start loading the first chunk's PLE rows from the SSD now (later chunks prefetch in _chunk)
            self.model.prefetch(r.seq, r.ids[P:P + self.chunk])
        r.sp = self.spec.new(r, P) if self.spec is not None else None
        r.snap = self.pool.deepest(r.keys, P) if SNAP_EVERY and r.keep and self.pool.dir else 0
        self.drop_parked(r)  # a resumed preemption: its parked progress has done its job

    def _seq(self, t):
        return model.Seq(self.dev, t, kern=self.model.K is not None)

    def _oom(self, r, e):
        """Prefill OOM: release the pages, push every parked state out; the caller restarts once, then OutOfMemory."""
        self.ooms += 1
        self.finish(r)
        self.free_vram()
        if r.oomed:
            raise OutOfMemory(f'out of GPU memory (prompt {len(r.ids)} tokens)') from e
        r.oomed = True
        print(f'prefill OOM ({len(r.ids)} tokens), parked states pushed out, retrying once: {e}'[:300], flush=True)

    @torch.no_grad()
    def prefill_chunk(self, r, n=None):
        """One prefill chunk of n tokens (default QW_CHUNK) -> True when the prompt is done (then parked, if worth it).
        A CUDA OOM restarts the prefill once from its best restore point (a chunk can't be retried: it updates the
        state in place); twice -> OutOfMemory. The restart may raise NoRoom."""
        try:
            return self._chunk(r, n or self.chunk)
        except torch.OutOfMemoryError as e:
            self._oom(r, e)
        self.start(r)
        return False

    def _vision(self, r):
        """Features of the images not wholly inside the restored prefix (the vision tower runs once per request)."""
        t0, feats, pos, off = time.time(), [], [], 0
        pads = (torch.tensor(r.ids) == chat.IMAGE_PAD).nonzero().flatten()
        for px, g, _ in r.images:
            p = pads[off:off + g[1] * g[2] // 4]
            off += len(p)
            if p[-1] >= r.P:
                feats.append(self.model.vision(px, g))
                pos.append(p)
                self.vision_images += 1
        r.feats, r.pads = (torch.cat(feats), torch.cat(pos)) if feats else ((), None)
        r.stats['vision_s'] = time.time() - t0

    def _chunk(self, r, n):
        ids, a, m = r.ids, r.a, self.model
        if r.feats is None:
            self._vision(r)
        if a < len(ids):
            b = min(len(ids), a + n)
            ck = self._snap(r)
            if ck == a:  # since >= SNAP_EVERY at the read start: snapshot the restored state first
                self._ckpt(r, a)
                ck = self._snap(r)
            if ck is not None:  # chunks end on snapshot positions
                b = min(b, ck)
            self.free_vram(MARGIN * max(b - a, self.chunk // 2) // self.chunk)
            img = None
            if len(r.feats):
                sel = (r.pads >= a) & (r.pads < b)
                img = (r.feats[sel.to(r.feats.device)], r.pads[sel] - a) if sel.any() else None
            r.logits = m.forward(r.seq, ids[a:b], r.pos3[:, a:b], img, taps=r.sp is not None)
            if r.sp is not None:  # the drafter's context follows the prompt
                r.logits, taps = r.logits
                r.sp.prefill(taps, b - a)
            r.a = b
            if b < len(ids):  # cold PLE rows are SSD reads: overlap the next chunk's with this chunk's GPU work
                m.prefetch(r.seq, ids[b:b + n])
            if ck == b:
                self._ckpt(r, b)
            if len(ids) > 8 * n and (a // n) % 16 == 15:
                print(f'prefill {b}/{len(ids)} tokens, {time.time() - r.t_start:.0f} s', flush=True)
            if b < len(ids):
                return False
        if r.P < len(ids) and len(ids) >= SNAP_MIN and self.park_auto:
            self._park(r.keys, r.seq, r.tbl, r.logits, r.keep)
        if not r.out:
            r.stats.update(prompt_tokens=len(ids), cached_tokens=r.P, prefill_s=time.time() - r.t_start)
        return True

    def preempt_prefill(self, r, park=True):
        """Stop a prefill between chunks: its progress is parked (the next start resumes there), pages released."""
        if park and r.a > r.P:
            self._park(r.keys[:r.a], r.seq, r.tbl, None, keep=r.a >= DISK_MIN, owner=r)
        self.finish(r)

    @torch.no_grad()
    def to_decode(self, r, slot):
        """Prompt done: load the sequence into decode slot `slot` and sample the first token. May finish r (r.done)."""
        r.solo = False
        try:
            if self.dec is not None:
                s = self.dec.load(slot, r.seq, r.bias, r.ban if r.min_tokens > 0 else None)
            else:
                s = self.slot_seq[slot]
                if s is None:
                    s = self.slot_seq[slot] = self._seq(torch.zeros_like(r.tbl.t))
                s.load(r.seq)
            r.seq, r.slot, r.t1 = s, slot, time.time()
            if not r.out:
                self._take([r], r.logits)
                r.logits = None
        except torch.OutOfMemoryError as e:
            self._decode_oom(e)

    @torch.no_grad()
    def decode_step(self, reqs):
        """One step: every request feeds its pending token and samples the next (own grammar mask, sampler settings
        and seed). Finished requests get r.done; the caller finish()es them. With self.spec (phase 4) the speculative
        decoder runs the step: drafts, one verify forward over the slots, then accept() per request."""
        try:
            if self.spec is not None:
                self.spec.step(self, reqs)
            elif self.dec is None:
                self._take(reqs, torch.cat([self._step(r) for r in reqs]))
            else:
                self._step_k(reqs)
        except torch.OutOfMemoryError as e:  # tokens may be out already and the state half-updated: no retry
            self._decode_oom(e)

    def accept(self, r, toks, infos=None):
        """Feed verified tokens in order until r is done (speculative decoding's commit; infos: take_rows'), advancing
        r's grammar as _take does. -> tokens fed."""
        n = 0
        for t in toks:
            if r.done:
                break
            if r.cons is not None:
                r.cons.accept(t)
            self._feed(r, t, infos[n] if infos else None)
            n += 1
        return n

    def _step(self, r, taps=None):
        """Torch path decode step of r (taps: a dict for core's drafter taps)."""
        m, s = self.model, r.seq
        pos3 = torch.full((3, 1), s.rpos)
        x, emb, cos, sin, ple = m.prep(s, r.out[-1:], pos3)
        p = torch.full((1,), s.pos, device=self.dev)
        lg = m.core(s, x, emb, cos, sin, p, decode=True, taps=taps)
        m.post(s, 1, pos3, ple)
        return lg

    def sampler(self, r):
        """r's device sampler tuple (Decoder.step / verify): mt = output tokens still under the min_tokens ban."""
        pres, freq, rep = r.pen or (0.0, 0.0, 1.0)
        return (float(r.temperature or 0), 1.0 if r.top_p is None else float(r.top_p), int(r.top_k or 0),
                float(r.min_p or 0), float(rep), float(freq), float(pres), r.seed, r.min_tokens - len(r.out), r.lp)

    def _step_k(self, reqs):
        """Kernel path: one batched step, every row sampled on the device (grammar rows with the bitmask their state
        allows now), then the grammars advance and the tokens are fed."""
        bits = []
        for r in reqs:
            try:
                bits.append(None if r.cons is None else row_bits(r.cons))
            except Exception as e:  # (as a mask failure in _take: only this request fails; its row still runs)
                bits.append(None)
                self._fail_one(r, e)
        _, toks = self.dec.step([(r.slot, r.out[-1], self.sampler(r)) for r in reqs], bits)
        for i, (r, t) in enumerate(zip(reqs, toks)):
            if r.done:
                continue
            try:
                if r.cons is not None:
                    r.cons.accept(t)
                self._feed(r, t, self.lp_info(r, self.dec.lps, i))
            except Exception as e:
                self._fail_one(r, e)

    @staticmethod
    def lp_info(r, lps, i):
        """Row i of Decoder.lps -> r's logprob info (logprob, top [(id, logprob)]) as _info gives, or None."""
        if r.lp is None:
            return None
        h, K = lps[i], model.LPK
        return h[0], [(int(h[1 + j]), h[1 + K + j]) for j in range(r.lp)]

    def _decode_oom(self, e):
        self.ooms += 1
        self.free_vram()
        raise OutOfMemory('out of GPU memory during decode') from e

    def finish(self, r):
        """Release the request's slot and pages (done, error, cancel, preemption). Decoded rows are not cached: the
        next turn renders the reply differently (reasoning, tool calls)."""
        if r.tbl is not None:
            self.pool.release(r.tbl)
        r.tbl = r.seq = r.slot = r.feats = r.sp = None

    # ------------------------------------------------------------------ sampling
    def _take(self, reqs, lg):
        """Logit processors, grammar masks, logprobs, sampling, then feed. A failure in one request's part fails only
        that request (r.err). logprobs come from the processed + masked logits before temperature / top-p / top-k /
        min-p: the model's distribution as OpenAI reports it."""
        lg = lg.float()
        for i, r in enumerate(reqs):
            try:
                self._process(r, lg[i])
            except Exception as e:
                self._fail_one(r, e)
        try:
            if any(r.cons is not None for r in reqs):
                grammar.mask_rows(lg, [r.cons for r in reqs])
        except Exception as e:
            for r in reqs:
                self._fail_one(r, e)
            return
        for i, r in enumerate(reqs):
            if r.done:
                continue
            try:
                t, info = self._pick(r, lg[i], len(r.out))
                if r.cons is not None:
                    r.cons.accept(t)
                self._feed(r, t, info)
            except Exception as e:
                self._fail_one(r, e)

    def _pick(self, r, row, n):
        """Sample r's output token n from its processed + masked row -> (token, logprob info or None)."""
        t, lp, top = self._draw(r, row, n)
        return self._info(r, [t], [lp], [top])[0]

    def _draw(self, r, row, n):
        """_pick on the device, no host sync -> (token [1], log-softmax row or None, top-k or None)."""
        lp = torch.log_softmax(row, -1) if r.lp is not None else None
        if r.min_p and r.temperature and r.temperature > 0:  # p >= min_p * p_max <=> l >= l_max + T ln(min_p)
            row = row.masked_fill(row < row.max() + r.temperature * math.log(r.min_p), float('-inf'))
        noise = pos_noise(r.seed, len(r.ids) + n, len(row), row.device) \
            if r.temperature and r.temperature > 0 else None
        t = model.OPS['sample'](row, r.temperature, r.top_p, r.top_k, noise).view(1)
        return t, lp, lp.topk(r.lp) if lp is not None and r.lp else None

    @staticmethod
    def _info(r, ts, lps, tops):
        """_draw's results of several rows -> [(token, info)] with one host read."""
        ts = torch.cat(ts)
        if r.lp is None:
            return [(t, None) for t in ts.tolist()]
        parts = [ts.double(), torch.stack(lps).gather(1, ts[:, None])[:, 0].double()]
        if r.lp:
            parts += [torch.stack([x.indices for x in tops]).double().view(-1),
                      torch.stack([x.values for x in tops]).double().view(-1)]
        h, n = torch.cat(parts).tolist(), len(ts)
        out = []
        for j in range(n):
            top = []
            if r.lp:
                i0, v0 = 2 * n + j * r.lp, 2 * n + n * r.lp + j * r.lp
                top = [(int(i), v) for i, v in zip(h[i0:i0 + r.lp], h[v0:v0 + r.lp])]
            out.append((int(h[j]), (h[n + j], top)))
        return out

    def take_rows(self, r, lg, d, rows=None, bits=None):
        """Speculative verify rows on the host (torch path; the kernel path samples them in Decoder.verify): lg
        [len(d) + 1, V] raw logits of anchor + drafts d; row j sampled exactly as _take would after r had emitted
        d[:j] (penalty counts and min_tokens over r.out + d[:j], the grammar state walk() recorded in rows / bits,
        logprobs, min_p, the noise of that position). -> (tokens, infos); a DEAD row's
        token is -1 (never emitted: r is done before it)."""
        lg = lg.float()
        for j in range(len(d) + 1):
            self._process(r, lg[j], r.out + d[:j])
        if r.cons is not None:
            grammar.mask_spec(lg, r.cons, rows, bits)
        live = [j for j in range(len(d) + 1) if rows is None or rows[j] != grammar.DEAD]  # (DEAD rows: only the last)
        got = self._info(r, *zip(*[self._draw(r, lg[j], len(r.out) + j) for j in live]))
        got += [(-1, None)] * (len(d) + 1 - len(live))
        return [t for t, _ in got], [i for _, i in got]

    def _fail_one(self, r, e):
        import traceback
        traceback.print_exc()
        r.err, r.done = e, True

    def _process(self, r, row, out=None):
        """logit_bias, repetition penalty (divide positive / multiply negative logits of tokens already out), then
        presence / frequency penalties (minus pres * [count > 0] + freq * count over the output): the order of
        kernels/sample.process. Stop tokens held off until min_tokens. In place on row [VOCAB]. out: the output so far
        (default r.out)."""
        out = r.out if out is None else out
        if r.bias is not None:
            row.index_add_(0, r.bias[0].to(row.device), r.bias[1].to(row.device))
        if r.pen is not None and out:
            cnt = torch.bincount(torch.tensor(out, device=row.device), minlength=len(row)).float()
            pres, freq, rep = r.pen
            seen = cnt > 0
            if rep != 1:
                row.copy_(torch.where(seen, torch.where(row > 0, row / rep, row * rep), row))
            if pres or freq:
                row.sub_(freq * cnt + pres * seen)
        if len(out) < r.min_tokens:
            row[r.ban] = float('-inf')

    def tok_entry(self, t, lp):
        """OpenAI logprob entry of token t: text, logprob (-inf -> -9999.0, OpenAI's floor), utf-8 bytes."""
        b = self.tok.token_bytes(t) if t < chat.FIRST_SPECIAL else self.tok.decode([t]).encode()
        return {'token': b.decode('utf-8', 'replace'), 'logprob': max(lp, -9999.0), 'bytes': list(b)}

    def _feed(self, r, t, li=None):
        """Emit token t (li: (logprob, top [(id, logprob)]) when the request wants logprobs)."""
        r.out.append(t)
        n, st = len(r.out), r.stopper
        r.n_reason += r.parser.kind == 'reasoning'
        if li is not None and r.parser.kind == 'content' and t < chat.FIRST_SPECIAL:  # a content token: its entry
            r.lp_pend.append(dict(self.tok_entry(t, li[0]), top_logprobs=[self.tok_entry(i, v) for i, v in li[1]]))

        def emit(k, d):
            if k == 'content' and r.lp_pend:
                r.emit('delta', (k, d, r.lp_pend))
                r.lp_pend = []
            else:
                r.emit('delta', (k, d))
        # a stop token ends the output as EOS does (the parser flushes, e.g. a call cut short), its text not shown
        for k, d in r.parser.feed(chat.IM_END if t in r.stop_ids else t):
            if st is not None:
                if k != 'content':  # the held content tail goes out before other kinds (order kept)
                    if held := st.flush():
                        emit('content', held)
                else:
                    d, r.hit = st.feed(d)
            if d or k.startswith('call_'):
                emit(k, d)
            if r.hit:
                break
        cdone = r.cons is not None and r.cons.done
        one = r.one_call and r.parser.tool_calls  # parallel_tool_calls false: the reply ends after its first call
        if t in chat.EOS or t in r.stop_ids or r.hit or cdone or one or n >= r.max_tokens:
            r.done = True
            if st is not None and (held := st.flush()):
                emit('content', held)
            if r.lp_pend:  # entries of tokens whose text was held back or cut (stop string)
                emit('content', '')
            natural = r.hit or t in chat.EOS or t in r.stop_ids or cdone or one
            r.stats.update(completion_tokens=n, reasoning_tokens=r.n_reason, decode_s=time.time() - r.t1,
                           tool_calls=r.parser.tool_calls,
                           finish_reason='length' if n >= r.max_tokens and not natural else 'stop')

    # ------------------------------------------------------------------ single-request wrappers
    @torch.no_grad()
    def warmup(self, mix=2048):
        """Startup warm-up, so first requests don't pay first-use compiles (Triton compiles per specialization: an int
        argument == 1, divisible by 16, or neither, and the tiles change with T at 16 / 64 rows). Prompts of 1, 5, 16,
        37, 48 tokens, a `mix` chunk and 2 full chunks + 100 (past the dense-attention limit: indexer selection, group
        counts of both kinds, a short last chunk) cover every class; each decodes a greedy step, then sampled ones (the
        B = 1 graphs of both indexer buckets and both sampler variants). Batch sizes 2..SLOTS reuse those compiles and
        are captured on first use. The prompts share no prefix (all prefill cold); nothing stays parked. Then
        Model.warm_kernels: the variants only long contexts / rare samplers reach. -> seconds."""
        t0 = time.time()
        for n in sorted({1, 5, 16, 37, 48, mix, 2 * self.chunk + 100}):
            r = self.request(None, max_tokens=5, prompt_ids=[1000 + (n + i) % 5000 for i in range(n)], temperature=0,
                             top_p=0.9)
            self.start(r)
            while not self.prefill_chunk(r):
                pass
            self.to_decode(r, 0)
            while not r.done:
                self.decode_step([r])
                r.temperature = 0.7  # (same request, now sampled: the sort variant)
            self.finish(r)
        if self.spec is not None and self.dec is not None:  # verify graphs of every width, greedy and sampled
            r = self.request(None, max_tokens=4, prompt_ids=[1000 + i for i in range(37)], temperature=0, spec=False)
            self.start(r)
            while not self.prefill_chunk(r):
                pass
            self.to_decode(r, 0)
            for n in range(2, model.VMAX + 1):
                for sp in ((0.0, 1.0, 0, 0.0, 1.0, 0.0, 0.0, 0), (0.7, 0.9, 0, 0.0, 1.0, 0.0, 0.0, 0)):
                    toks = [1000 + i for i in range(n)]
                    self.dec.verify(0, toks, sp)
                    self.dec.commit(0, toks, 1)
            _, x, _ = self.dec.verify(0, [1000, 1001], sp, commit=True)  # (spec's verify: the device count's compile)
            self.dec.commit(0, [1000, 1001], 2 if x[0] == 1001 else 1)
            # min_tokens ban / grammar mask / logprobs / mask + logprobs variants of the step and every verify width,
            # greedy and sampled (each a graph of its own: ~70 ms to capture, more than a short json reply decodes in)
            ones = torch.full((self.dec.bits_h.shape[1],), -1, dtype=torch.int32)
            for g in ((0.0, 1.0, 0, 0.0, 1.0, 0.0, 0.0, 0), (0.7, 0.9, 0, 0.0, 1.0, 0.0, 0.0, 0)):
                for tail, masked in (((8, None), False), ((0, None), True), ((0, 5), False), ((0, 5), True)):
                    self.dec.step([(0, 1000, g + tail)], [ones] if masked else None)
                    for n in range(2, model.VMAX + 1):
                        toks = [1000 + i for i in range(n)]
                        self.dec.verify(0, toks, g + tail, [ones] * n if masked else None)
                        self.dec.commit(0, toks, 1)
            self.finish(r)
            df = self.spec.df  # the drafter round's CUDA graphs (greedy, sampled; dflash2 adds each full-head twin)
            if df.graph:
                df.draft(df.state(), 1000, 7, 0.0)
                df.draft(df.state(), 1000, 7, 0.7, noise=(0, 1))
            if self.spec.bspec:
                self._warm_bspec(ones)
        self._unpark(list(self.parked), disk=False)
        if self.model.K is not None:  # long-context / rare variants: their kernels directly, on throwaway inputs
            t1 = time.time()
            n = self.model.warm_kernels()
            print(f'kernel warm-up: {n} kernels compiled or loaded in {time.time() - t1:.1f} s', flush=True)
        return time.time() - t0

    def _warm_bspec(self, ones):
        """Batched speculation (2..4 requests): the multi-verify + commit graphs of every allowed (B, n) at the short
        indexer bucket, greedy / sampled / greedy with one grammar-masked sequence, the plain batched steps (greedy /
        sampled) and the batched drafter rounds. Rarer variants (ban, logprobs, penalties, long context) are captured on first use."""
        rs = []
        for b in range(min(4, self.slots)):  # distinct 37-token prompts; each commit advances pos 1 (one page)
            r = self.request(None, max_tokens=64, prompt_ids=[2000 + 50 * b + i for i in range(37)], temperature=0,
                             spec=False)
            self.start(r)
            while not self.prefill_chunk(r):
                pass
            self.to_decode(r, b)
            rs.append(r)
        g, s = (0.0, 1.0, 0, 0.0, 1.0, 0.0, 0.0, 0), (0.7, 0.9, 0, 0.0, 1.0, 0.0, 0.0, 0)
        for B, ns in model.BSPEC_WIDTHS.items():
            if B > len(rs):
                continue
            for n in ns:
                toks = [1000 + i for i in range(n)]
                for sp, masked in ((g, False), (s, False), (g, True)):
                    self.dec.verify_multi([(b, toks, sp, [ones] * n if masked and b == 0 else None)
                                           for b in range(B)], n)
                    self.dec.commit_multi([1] * B, [False] * B)
        for B in range(2, len(rs) + 1):  # plain batched steps (no width pays or fits; a B = 4 capture: 250 MB spike)
            for sp in (g, s):
                self.dec.step([(b, 1000, sp) for b in range(B)])
        df = self.spec.df
        if df.graph:  # (dflash2._capture_all also captures each key's full-head twin: a wide request's rounds)
            for L in range(2, len(rs) + 1):
                df.draft_batch([df.state() for _ in range(L)], [1000] * L, [0.0] * L, [None] * L)
                df.draft_batch([df.state() for _ in range(L)], [1000] * L, [0.7] * L, [(0, 1)] * L)
        for r in rs:
            self.finish(r)

    def generate(self, messages=None, **kw):
        """One request through the step functions (tests, tools). -> (deltas [(kind, value...)], Request)."""
        out = []
        r = self.request(messages, emit=lambda kind, v: out.append(v), **kw)
        try:
            self.start(r)
            while not self.prefill_chunk(r):
                pass
            self.to_decode(r, 0)
            while not r.done:
                self.decode_step([r])
            if r.err is not None:
                raise r.err
        finally:
            self.finish(r)
        return out, r
