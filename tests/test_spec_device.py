"""CPU, Triton interpreter, tokenizer only (no weights): the kernel path's device-sampled decode (model.Decoder step /
verify with the min_tokens ban, grammar bitmasks and logprobs in its sampler) against the host path (Engine._take, the
torch path), on the fake target of test_spec_host.py. A real Decoder runs over a stub model whose _k_core writes the
target's logits for the fed tokens. Checks:
- greedy: device-sampled output == host-sampled output, token for token and delta for delta (logprob entries
  included), for json_schema, a forced tool call (think -> start -> call states), min_tokens, logprobs;
- greedy and seeded: speculation on (`prediction` copies, right and corrupted) == off on the device path;
- row_bits() allows exactly what each constraint state's mask() leaves finite.
Run: PATH=$PWD/.venv/bin:$PATH python tests/test_spec_device.py (a few minutes)"""
import os
import sys
from types import SimpleNamespace

os.environ['TRITON_INTERPRET'] = '1'
import numpy as np  # noqa: E402
import torch  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import chat  # noqa: E402
import engine  # noqa: E402
import grammar  # noqa: E402
import model  # noqa: E402
import spec  # noqa: E402
from kernels import sample  # noqa: E402

torch.set_num_threads(int(os.environ.get('QW_THREADS', 4)))
V = grammar.VOCAB
tok = chat.Tok(engine.MODEL_DIR)
enc = tok.encode
FAV = [enc(s)[0] for s in ('"', '}', ']', '",', '7')]
CLOSE = enc('\n</parameter>\n</function>\n')
SCHEMA = {'type': 'object', 'properties': {'city': {'type': 'string'}, 'n': {'type': 'integer'}},
          'required': ['city', 'n'], 'additionalProperties': False}
TOOLS = [{'type': 'function', 'function': {'name': 'get_weather', 'parameters': {
    'type': 'object', 'properties': {'city': {'type': 'string'}, 'days': {'type': 'integer'}}, 'required': ['city']}}}]
EOS = [9]


def target(hist, n_prompt):  # (test_spec_host.py's)
    g = torch.Generator().manual_seed(hash(tuple(hist[-3:])) % (1 << 31))
    x = torch.randn(V, generator=g) * 3
    x[FAV] += 12 if hist[-1] != FAV[-1] else -30
    x[hist[-8:]] += 6
    out = hist[n_prompt:]
    for k in range(1, len(CLOSE)):
        if out[-k:] == CLOSE[:k]:
            x[CLOSE[k]] += 40
    if len(out) > 40:
        x[CLOSE[0]] += 10
    if len(out) == 12:
        x[chat.THINK_C] += 60
    x[chat.EOS[0]] += EOS[0] if len(out) > 20 else -100
    return x


class StubModel:
    """What Decoder reads of a Model; _k_core = the target's logits after each row's history."""

    def __init__(self):
        self.dev, self.pool, self.lm_head = torch.device('cpu'), SimpleNamespace(n=4), range(V)
        self.embed_w = torch.zeros(1, model.HID, dtype=torch.bfloat16).expand(V, -1)
        self.ple_hash = [torch.tensor([3, 5, 7]), torch.full((16,), 1000), torch.zeros(16, dtype=torch.long)]
        self.ple_table = SimpleNamespace(gather=lambda ids: np.zeros((len(ids), model.HID // 16), np.uint8))
        self.K = SimpleNamespace(sample=sample, qsa=SimpleNamespace(TOPK=512))
        self.hist, self.n0, self.dec = {}, {}, None

    def _k_core(self, v, emb, pe, cos, sin, last=False, out=None):
        d = self.dec.d
        toks = d['tok'][:len(out)].tolist()
        if v.verify:
            k = int(d['slots'][0])
            rows = [target(self.hist[k] + toks[:i + 1], self.n0[k]) for i in range(len(toks))]
        else:
            rows = []
            for i, t in enumerate(toks):
                k = int(d['slots'][i])
                self.hist[k].append(t)
                rows.append(target(self.hist[k], self.n0[k]))
        out.copy_(torch.stack(rows))
        return out


m = StubModel()
dec = m.dec = model.Decoder(m, 1)
dec._commit_body = lambda n: None
commit0 = dec.commit


def commit(k, toks, a, count=False):
    m.hist[k] += toks[:a]
    commit0(k, toks, a, count)


dec.commit = commit
run = object.__new__(spec.Runner)
run.df, run.t_plain, run.sync, run.host = None, None, lambda: None, {}
run.n = dict(rounds=0, drafted=0, kept=0, plain=0, tokens=0)
run._caps = lambda eng: 0
run._fit = run._hfit = lambda *a, **k: None  # (interpreter wall times would turn speculation off: keep the priors)


def engine_(device):
    e = object.__new__(engine.Engine)
    e.tok, e.dev, e.model, e.spec = tok, torch.device('cpu'), m, run
    e.dec = dec if device else None
    e._step = lambda r, td=None: target(r.ids + r.out, len(r.ids))[None]
    return e


def verify_fake(eng_, r, toks, d, rows):  # torch-path verify on the fake target
    lg = torch.stack([target(r.ids + r.out + d[:j], len(r.ids)) for j in range(len(toks))])
    sampled, infos = eng_.take_rows(r, lg, d, *rows)
    return spec.settle(d, sampled), infos, None


spec.Runner._verify_torch = staticmethod(verify_fake)
model.stack_taps = lambda *a: None


def gen(kw, device, pred=None, on=True):
    ev, eng = [], engine_(device)
    ids = enc('Give me the answer: ') + [chat.THINK_O] * kw.pop('think_prompt', 0)
    r = engine.Request(ids, [], None, emit=lambda k, v: ev.append((k, v)), tok=tok, prediction=pred, spec=on, **kw)
    r.sp = run.new(r, len(ids))
    if device:
        s = dec.seqs[0]
        s.pos = s.rpos = len(ids)
        m.hist[0], m.n0[0] = list(ids), len(ids)
        r.seq, r.logits = s, target(ids, len(ids))[None]
        eng.to_decode(r, 0)
    else:
        r.seq = SimpleNamespace(pos=len(ids))
        eng._take([r], target(ids, len(ids))[None])
    while not r.done:
        eng.decode_step([r])
    assert r.err is None, r.err
    return r, ev


def close(a, b):
    """Host vs device deltas: equal, but logprobs within 5e-4 and the ids of -inf entries free (ties: the device
    takes the lowest ids, torch's topk any). (torch's fp32 log_softmax on CPU is the inexact one: 2.6e-5 off an fp64
    reference at this vocab where kernels/sample.logprobs is 8e-8; on CUDA the two agree to ~2e-6.)"""
    if isinstance(a, dict) and isinstance(b, dict) and 'logprob' in a:
        if a['logprob'] == b['logprob'] == -9999.0:
            return close(a.get('top_logprobs'), b.get('top_logprobs'))
        return abs(a['logprob'] - b['logprob']) <= 5e-4 and a['token'] == b['token'] and \
            close(a.get('top_logprobs'), b.get('top_logprobs'))
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    return a == b


def check(name, kw, vs_host):
    plain, pev = gen(dict(kw), True, on=False)
    if vs_host:
        host, hev = gen(dict(kw), False, on=False)
        assert host.out == plain.out, f'{name}: device {plain.out[:40]} != host {host.out[:40]}'
        assert len(hev) == len(pev) and all(close(a, b) for a, b in zip(hev, pev)), \
            f'{name}: device deltas != host deltas: ' + \
            str(next(((a, b) for a, b in zip(hev, pev) if not close(a, b)), (len(hev), len(pev))))[:1500]
    bad = [t if i % 6 != 5 else t + 1 for i, t in enumerate(plain.out)]
    tms = []
    for pname, pred in (('right', plain.out), ('bad', bad)):
        fast, fev = gen(dict(kw), True, pred)
        assert fast.out == plain.out, f'{name} {pname}: {fast.out[:40]} != {plain.out[:40]}'
        assert fev == pev, f'{name} {pname}: deltas differ'
        tm = fast.stats['tm']
        assert pname == 'bad' or tm.get('spec_rounds', 0) > 0, (name, pname, tm)
        tms.append({k[5:]: v for k, v in tm.items()})
    print(f'{name}: {len(plain.out)} tokens; device == {"host == " if vs_host else ""}device + spec '
          f'(right {tms[0]}, bad {tms[1]})', flush=True)
    return plain


# row_bits == what mask() leaves finite, every state
JS = grammar.compile_format(tok, {'type': 'json_schema', 'json_schema': {'schema': SCHEMA}})
TF = grammar.compile_tools(tok, TOOLS, 'required', think=True, parallel=False)
cases = [(grammar.Json(JS, True), None), (grammar.Json(JS, False), None)]
c = grammar.ToolCall(TF, think_max=5)
cases += [(c, ('think', 0)), (c, ('think', 5)), (c, 'start'), (c, 'free')]
c2 = grammar.ToolCall(TF)
c2.accept(chat.THINK_C)
c2.accept(chat.TOOL_O)
cases.append((c2, None))
for c, s in cases:
    st = c.state if s is None else s
    b = engine.row_bits(c, s)
    ok = torch.ones(V, dtype=torch.bool) if b is None else grammar.unpack(b[None].clone(), 'cpu')[0]
    row = torch.zeros(V)
    if st == 'json':
        grammar.mask_rows(row[None], [c])
    elif st != 'free':
        c.mask(row, st)
    assert torch.equal(ok, row.isfinite()), (type(c).__name__, st)
print('row_bits == mask() in every constraint state')

GREEDY, SEEDED = dict(temperature=0), dict(temperature=0.8, top_p=0.95, seed=11)
ONLY = os.environ.get('QW_ONLY', 'greedy seeded')  # (QW_ONLY=greedy: one half)
for sname, smp in [x for x in (('greedy', GREEDY), ('seeded', SEEDED)) if x[0] in ONLY]:
    host = sname == 'greedy'  # (seeded: the device's Gumbel noise is not the host's pos_noise)
    check(f'json_schema + logprobs {sname}', dict(smp, response_format=JS, logprobs=3, max_tokens=60), host)
    p = check(f'forced tool call, thinking {sname}', dict(smp, tool_force=TF, tools=TOOLS, think=True, think_prompt=1,
                                                          max_tokens=120), host)
    assert chat.THINK_C in p.out and chat.TOOL_O in p.out, tok.decode(p.out)  # think -> start -> call body
    EOS[0] = 40
    p = check(f'min_tokens 25 + stop id {sname}', dict(smp, min_tokens=25, stop_ids=[FAV[0]], max_tokens=40), host)
    EOS[0] = 9
    assert len(p.out) == 26, len(p.out)
    check(f'logprobs 5 + presence 1.5 {sname}', dict(smp, logprobs=5, presence_penalty=1.5, max_tokens=30), host)
print('ALL OK')
