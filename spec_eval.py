"""Offline DFlash2 evaluation on CPU with ref.py as the target (ARCHITECTURE §13 row 4).

    python spec_eval.py record NAME [--edit|--stock]     teacher-forced ref.py forward over a prompt + continuation;
                                                         saves the tap candidates, the final hidden and logit stats
    python spec_eval.py tau [--edit|--stock]             acceptance per prompt from the recordings (greedy and T=1)

A recording (data/spec_<name>_<edit|stock>.pt, never committed) holds, per position t:
    res[L]   the residual (4 streams x 2048, bf16) after target layer L, for L in dflash2.TAP_LAYERS
    mix[L]   layer L+1's attention-side hyper-connection read of that residual (2048, bf16)
    h        the final hidden lm_head reads (fp32), lse its logsumexp, top the top-64 (ids, logits)
so any tap definition and any target probability p_t(x) = exp(h_t . W_x - lse_t) can be evaluated later without
re-running the target.
"""
import os
import sys
import time

import torch

import ref

ROOT = os.path.dirname(os.path.abspath(__file__))
MODEL = os.environ.get('QW_MODEL', os.path.expanduser('~/llm/models/Qwen4-35B-A3B-NVFP4'))
TAPS = (19, 23, 27, 31, 35)


def path(name, tag):
    return os.path.join(ROOT, 'data', f'spec_{name}_{tag}.pt')


@torch.no_grad()
def record(ck, seqs, edit, stats=True, rows=256):
    """Teacher-forced ref.py forward over several id lists at once (the MoE dequantizes each expert once per layer
    for all of them); see the module docstring for what is kept. stats=False: no lm_head pass (ids, res, mix, h)."""
    recs = [dict(ids=torch.as_tensor(ids), res={}, mix={}) for ids in seqs]

    def on_layer(layer, ss):
        ck._maps.clear()  # unmap the checkpoint's shards after each layer: touched pages otherwise stay in our RSS
        if layer in TAPS:
            W = ck.prefix(f'{ref.LM}layers.{layer + 1}.attn_hyper_connection.')
            for r, s in zip(recs, ss):
                r['res'][layer] = s.x.bfloat16()
                r['mix'][layer] = ref.hc_mix(W, '', s.x)[0].bfloat16()

    hs = ref.forward(ck, [ref.Seq(ids) for ids in seqs], on_layer=on_layer, edit=edit)
    for r, h in zip(recs, hs):
        r['h'] = h
        if stats:
            lse, top_v, top_i = [], [], []
            for i in range(0, len(h), rows):
                lg = ref.lm_head(ck, h[i:i + rows])
                lse.append(lg.logsumexp(-1))
                v, j = lg.topk(64, -1)
                top_v.append(v)
                top_i.append(j)
            r.update(lse=torch.cat(lse), top_v=torch.cat(top_v), top_i=torch.cat(top_i))
    return recs


def taps_of(rec, mode):
    """[T, 5 x 2048] drafter taps from a recording: dflash2.tap modes on the residual, or 'mix' (the next layer's
    hyper-connection read)."""
    import dflash2
    if mode == 'mix':
        return torch.cat([rec['mix'][L].float() for L in TAPS], -1)
    return torch.cat([dflash2.tap(rec['res'][L].float(), mode) for L in TAPS], -1)


def drafter(ck, dtype=torch.float32):
    import dflash2
    return dflash2.DFlash2(lm_head=ck.raw('lm_head.weight').float(), embed=ck.raw(ref.LM + 'embed_tokens.weight'),
                           dtype=dtype)


@torch.no_grad()
def tf_accept(df, rec, taps, start=1, stride=1, k=7, confs=None):
    """Teacher-forced greedy acceptance over a recording: for each anchor p >= start, the drafter (context = taps of
    positions < p) drafts k; accepted = leading drafts j with d_j == text[p + j] == the target's argmax at p + j - 1
    (exactly speculative decoding's count where the text is the target's own greedy output). -> list of counts.
    confs: a list that gets (draft confidences, count) per anchor."""
    ids, top = rec['ids'].tolist(), rec['top_i'][:, 0].tolist()
    st, out = df.state(), []
    for p in range(start, len(ids) - 1, stride):
        df.extend(st, taps[st.n:p])
        dr = df.draft(st, ids[p], k)
        d, n = dr.ids, 0
        while n < k and p + n + 1 < len(ids) and d[n] == ids[p + n + 1] == top[p + n]:
            n += 1
        out.append(n)
        if confs is not None and p + k < len(ids) - 1:  # (anchors whose whole block lies inside the text)
            confs.append((dr.conf, n))
    return out


@torch.no_grad()
def tf_spec(df, rec, taps, start, fixed=None):
    """Teacher-forced greedy speculative decoding over a recording from position start: spec.Spec proposes (drafter
    context = the recorded taps before each anchor), drafts count as kept while equal to text == the target's argmax,
    and the next anchor is the text token after them (the target's bonus where text == argmax). Exact where the text is
    the target's greedy output. -> (tokens emitted, verify steps)."""
    import spec
    ids, top = rec['ids'].tolist(), rec['top_i'][:, 0].tolist()
    sp = spec.Spec(df, ids[:start], fixed=fixed)
    sp.prefill(taps[:start])
    p, steps, emitted = start, 0, 0
    while p < len(ids) - 1:
        d, _ = sp.propose(ids[p], left=len(ids) - p)
        n = 0
        while n < len(d) and p + n + 1 < len(ids) and d[n] == ids[p + n + 1] == top[p + n]:
            n += 1
        out = ids[p + 1:p + n + 2]
        sp.commit(taps[p:p + n + 1], d, out)
        steps, emitted, p = steps + 1, emitted + len(out), p + n + 1
    return emitted, steps


EOS_IDS = (248046, 248044)  # <|im_end|>, <|endoftext|>


@torch.no_grad()
def generate(ck, df, jobs, n_new, edit, seed=0, mode=None, log=None):
    """Speculative decoding with ref.py as the target, batched over jobs: every verify step is one teacher-forced
    forward over each sequence (prompt + output + drafts), so the target never carries state. A job is
    dict(ids=prompt, temperature=, top_p=, top_k=, fixed=) (fixed=k: always k drafter drafts, no gate or copy;
    None: spec.Spec's own policy). -> per job dict(out, steps, kept: [(drafted, kept)])."""
    import dflash2
    import spec
    mode = mode or dflash2.TAP
    gen = torch.Generator().manual_seed(seed)
    runs = [dict(out=[], steps=0, kept=[], ids=list(j['ids']),
                 sp=spec.Spec(df, j['ids'], j.get('temperature', 0.0), j.get('top_p', 1.0), j.get('top_k', 0),
                              stop=EOS_IDS, fixed=j.get('fixed'))) for j in jobs]
    for r, rec in zip(runs, record(ck, [r['ids'] for r in runs], edit, stats=False)):
        r['sp'].prefill(taps_of(rec, mode))
        r['out'] += r['sp'].accept(ref.lm_head(ck, rec['h'][-1:]), [], None, gen)
    while True:
        act = [r for r in runs if len(r['out']) < n_new and r['out'][-1] not in EOS_IDS]
        if not act:
            break
        props = [r['sp'].propose(r['out'][-1], left=n_new - len(r['out']), gen=gen) for r in act]
        t0 = time.time()
        recs = record(ck, [r['ids'] + r['out'] + d for r, (d, _) in zip(act, props)], edit, stats=False)
        for r, (d, q), rec in zip(act, props, recs):
            k = len(d)
            out = r['sp'].accept(ref.lm_head(ck, rec['h'][-k - 1:]), d, q, gen)
            r['sp'].commit(taps_of(rec, mode)[-k - 1:], d, out)
            r['steps'] += 1
            r['kept'].append((k, len(out) - 1))
            if EOS_IDS[0] in out or EOS_IDS[1] in out:
                out = out[:min(out.index(e) for e in EOS_IDS if e in out) + 1]
            r['out'] += out
            if log and (len(r['out']) >= n_new or r['out'][-1] in EOS_IDS):
                log(f'  job {runs.index(r)} done: {len(r["out"])} tokens, tau {tau(r):.2f} over {r["steps"]} steps, '
                    f'kept {r["kept"]}')
        if log:
            log(f'  step {max(r["steps"] for r in runs)}: {time.time() - t0:.0f} s, kept ' +
                ' '.join(f'{r["kept"][-1][1]}/{r["kept"][-1][0]}' for r in act))
    for r in runs:
        r['out'] = r['out'][:n_new]
        del r['sp']
    return runs


def tau(run):
    """Accepted length as the card counts it: tokens emitted by verify steps / verify steps."""
    return sum(n + 1 for _, n in run['kept']) / max(1, run['steps'])


def main():
    torch.set_num_threads(int(os.environ.get('QW_THREADS', 4)))
    cmd, args = sys.argv[1], sys.argv[2:]
    edit = {} if '--stock' in args else ref.load_edit()
    tag = 'edit' if edit else 'stock'
    ck = ref.Checkpoint.from_dir(MODEL)
    if cmd == 'record':
        import spec_prompts
        name = args[0]
        ids = spec_prompts.ids(name)
        t0 = time.time()
        torch.save(record(ck, [ids], edit)[0], path(name, tag))
        print(f'{name} {tag}: {len(ids)} tokens recorded in {time.time() - t0:.0f} s', flush=True)
    elif cmd == 'taps':  # which target hidden state the drafter was trained on: first-draft acceptance per definition
        df = drafter(ck)
        for name in args[0].split(','):
            rec = torch.load(path(name, tag), weights_only=False)
            for mode in ('mean', 's0', 's1', 's2', 's3', 'mix'):
                n = tf_accept(df, rec, taps_of(rec, mode))
                a1 = sum(x > 0 for x in n) / len(n)
                print(f'{name} {tag} tap {mode:4s}: a1 {a1:.3f}  mean accepted {sum(n) / len(n):.2f} ({len(n)} anchors)',
                      flush=True)
    elif cmd == 'gen':  # 8-wide greedy and T=1 runs (as the card), Spec-policy greedy runs, the greedy checks
        import spec_prompts
        names, n_new, k = args[0].split(','), int(args[1]), len(args[0].split(','))
        df = drafter(ck)
        prompts = [spec_prompts.ids(n) for n in names]
        jobs = [dict(ids=p, fixed=7) for p in prompts]
        jobs += [dict(ids=p, temperature=1.0, top_p=0.95, top_k=20, fixed=7) for p in prompts]
        jobs += [dict(ids=p) for p in prompts] if '--policy' in args else []
        t0 = time.time()
        runs = generate(ck, df, jobs, n_new, edit, log=lambda m: print(m, flush=True))
        recs = record(ck, [list(p) + r['out'] for p, r in zip(prompts, runs)], edit)  # the greedy texts
        tok = spec_prompts.tok()
        for i, (name, r, rec) in enumerate(zip(names, runs, recs)):
            T, pol = len(prompts[i]), runs[2 * k + i] if '--policy' in args else r
            same = rec['top_i'][T - 1:-1, 0].tolist() == r['out']
            n = len(pol['out'])
            print(f'{name} {tag}: greedy 8-wide {len(r["out"])} tokens {"==" if same else "!="} ref.py argmax chain '
                  f'(plain greedy), tau {tau(r):.2f} over {r["steps"]} steps; Spec policy {n} tokens '
                  f'{"==" if pol["out"] == r["out"][:n] else "!="} it, tau {tau(pol):.2f} over {pol["steps"]} steps; '
                  f'T=1 tau {tau(runs[k + i]):.2f} over {runs[k + i]["steps"]} steps', flush=True)
            print(f'   greedy: {tok.decode(r["out"])!r}\n   T=1: {tok.decode(runs[k + i]["out"])!r}', flush=True)
            for mode in ('mix', 'mean'):
                acc = tf_accept(df, rec, taps_of(rec, mode), start=T)
                print(f'   teacher-forced tap {mode}: tau {1 + sum(acc) / len(acc):.2f} ({len(acc)} anchors)', flush=True)
        for rec in recs:
            del rec['res']
        torch.save(dict(names=names, jobs=jobs, runs=runs, recs=recs), path('gen_' + '_'.join(names), tag))
        print(f'done in {time.time() - t0:.0f} s', flush=True)
    elif cmd == 'gate':  # spec.Gate.PRIOR from gen recordings: P(draft kept | drafts before kept, confidence bin)
        import spec
        df, g = drafter(ck), spec.Gate()
        seen, kept = [0] * (len(g.EDGES) + 1), [0] * (len(g.EDGES) + 1)
        for f in args[0].split(','):
            G = torch.load(path('gen_' + f, tag), weights_only=False)
            for rec, job in zip(G['recs'], G['jobs']):
                confs = []
                tf_accept(df, rec, taps_of(rec, 'mix'), start=len(job['ids']), confs=confs)
                for conf, n in confs:
                    for j in range(min(n + 1, len(conf))):
                        b = g.bin(conf[j])
                        seen[b] += 1
                        kept[b] += j < n
        print('bins', g.EDGES)
        print('n   ', seen)
        print('rate', [round(k / max(s, 1), 2) for k, s in zip(kept, seen)])
    elif cmd == 'tfspec':  # teacher-forced greedy tau over 'long_reply' (or gen files): 8-wide vs Spec's policy
        import spec_prompts
        df = drafter(ck)
        if args[0] == 'long_reply':
            recs = [torch.load(path('long_reply', tag), weights_only=False)]
            starts = [len(spec_prompts.ids('long'))]
        else:
            G = torch.load(path('gen_' + args[0], tag), weights_only=False)
            recs, starts = G['recs'], [len(j['ids']) for j in G['jobs']]
        for rec, start in zip(recs, starts):
            taps = taps_of(rec, 'mix')
            agree = (rec['top_i'][start - 1:-1, 0] == rec['ids'][start:]).float().mean()
            for fixed in (7, None):
                e, n = tf_spec(df, rec, taps, start, fixed)
                print(f'{args[0]} {tag} (text == argmax at {agree:.0%}): {"8-wide" if fixed else "Spec policy"} tau '
                      f'{e / n:.2f} ({e} tokens / {n} steps)', flush=True)


if __name__ == '__main__':
    main()
