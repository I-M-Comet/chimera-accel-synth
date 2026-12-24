"""Train and score the decoder on one person's words, per condition (accel/decoder/README.md):

  real100         every training word's recording (the ceiling)
  real100_synth   those, and every training word's synthetic signal beside its recording (signals.py --shares 100)
  real            a % of them
  synth           those, and the other words' synthetic signals
  synth_new       as synth, and the test session's 100 words as synthetic signals (signals.py --new): the words to be
                  recognized are known beforehand but never recorded
  synth_then_real the other words' synthetic signals alone, then the a % recorded alone for the last quarter of the updates
  mix_then_real   as synth, then the a % recorded alone for the last quarter
  synth_null      as synth, the synthetic signals' labels swapped among themselves (splits.py)
  synth_noisy, synth_noisy_null    the same with the lending recording's residual as noise (signals.py)

Every run takes the same number of updates of 32 trials, however many words it has; no validation, the last
update's model is scored. The model, optimizer, learning-rate schedule and augmentation (each trial as it is,
time-warped, and sped up, equally often) are the decoder project's accel-conv ones.

Scored on the test session's 100 words (new words) and on session 7 (session 1's words again: some trained on
recorded, some only synthetic). A word's score: the edit distance of the greedy output to its label, and whether
it has the best CTC score of the 600 words, and of its session's 100 (words of one label share the point).
-> <results>/decoder/runs/<unit>/<person>_s<test>_<condition>[_a<a>]_seed<n>.json; runs that are there are skipped.
A band (--band 0.3 2: the recordings, trained on and scored, keep only 0.3-2 Hz) and every option of DEFAULTS that is
not at its default add to <unit>'s folder name. With --wandb each run is also followed in Weights & Biases (track.py).
Many of these at once, from a TOML file: run_experiments.py.
    python accel/decoder/train.py --tests 6 --shares 25 [--wandb] [--part 0/2] [--people HHJ ...] [--conds ...] [--unit phoneme]"""
import argparse
import json
import math
import os
import time
import warnings

import numpy as np
import torch
import torch.nn.functional as F

from common import FULL, N_CLASS, OUT, PEOPLE, SHARES, SPLITS, STEPS, load_words, prepare, recordings
from model import AccelCRNN
import track

# what the comparisons so far were run with; another value names its own results folder (folder())
DEFAULTS = dict(steps=STEPS, batch_size=32, min_lr=1e-4, max_lr=5e-4, warmup=0.2, weight_decay=0.01, filter_order=4)
LAST = 0.25                            # the *_then_real conditions: the share of the updates on recordings alone
CONDS = ["real100", "real100_synth", "real", "synth", "synth_new", "synth_then_real", "mix_then_real", "synth_null", "synth_noisy", "synth_noisy_null"]


def augment(x, mode, g):
    """x [B, 300, 15]; mode [B]: 0 as it is, 1 time-warped (a moment moved up to 0.3 s), 2 sped up 1.1-1.5 times, the
    end filled with noise like its last 0.1 s"""
    B, L, _ = x.shape
    u = torch.arange(L, device=x.device, dtype=torch.float32).expand(B, L)
    r = torch.rand(3, B, 1, generator=g, device=x.device)
    W = L // 10
    c = torch.floor(W + r[0] * (L - 2 * W))
    lo, hi = (c - W).clamp(min=1), (c + W).clamp(max=L - 1)
    w = torch.floor(lo + r[1] * (hi - lo + 1)).clamp(max=L - 1)
    warp = torch.where(u < w, u * c / w, c + (u - w) * (L - c) / (L - w))
    n = torch.floor(L / (1.1 + 0.4 * r[2]))
    fast = (u + 0.5) * L / n - 0.5
    m = mode[:, None]
    src = torch.where(m == 1, warp, torch.where(m == 2, fast, u)).clamp(0, L - 1)
    i = src.floor().long().clamp(max=L - 2)
    f = (src - i)[..., None]
    at = lambda k: x.gather(1, k[..., None].expand(-1, -1, x.shape[2]))
    y = at(i) * (1 - f) + at(i + 1) * f
    tail = x[:, -10:]
    noise = tail.mean(1, True) + tail.std(1, unbiased=False, keepdim=True).clamp(min=1e-6) * torch.randn(
        x.shape, generator=g, device=x.device)
    return torch.where(((m == 2) & (u >= n))[..., None], noise, y)


def pad(labels, device):
    n = torch.tensor([len(l) for l in labels], device=device)
    t = torch.zeros(len(labels), int(n.max()), dtype=torch.long, device=device)
    for i, l in enumerate(labels):
        t[i, :len(l)] = torch.tensor(l)
    return t, n


def stages(cond, n_real, n, steps):
    """[(first update, the trials drawn from then on)]; data() puts the recordings first"""
    if not cond.endswith("then_real"):
        return [(0, range(n))]
    return [(0, range(n_real if cond == "synth_then_real" else 0, n)), (round((1 - LAST) * steps), range(n_real))]


def fit(x, labels, n_class, seed, o, device, plan, log=None):
    """o: the options (DEFAULTS); plan: stages()"""
    steps, batch, low, high, warm = o.steps, o.batch_size, o.min_lr, o.max_lr, o.warmup
    torch.manual_seed(seed)
    g = torch.Generator(device).manual_seed(seed)
    x = torch.tensor(x, device=device)
    y, n = pad(labels, device)
    net = AccelCRNN(n_class).to(device).train()
    opt = torch.optim.AdamW(net.parameters(), lr=low, weight_decay=o.weight_decay)
    plan, trace = dict(plan), []
    frames = torch.full((batch,), 75, device=device)
    for s in range(steps):
        if s in plan:
            pool, queue = torch.tensor(list(plan[s]), device=device), torch.zeros(0, dtype=torch.long, device=device)
        p = s / steps
        lr = low + (high - low) * (p / warm if p < warm else (1 + math.cos(math.pi * (p - warm) / (1 - warm))) / 2)
        for q in opt.param_groups:
            q["lr"] = lr
        while len(queue) < batch:                          # each pass: every trial once in each of the three forms
            queue = torch.cat([queue, torch.randperm(3 * len(pool), generator=g, device=device)])
        b, queue = queue[:batch], queue[batch:]
        i, mode = pool[b // 3], b % 3
        loss = F.ctc_loss(net(augment(x[i], mode, g)), y[i], frames, n[i], zero_infinity=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (s + 1) % (steps // 20) == 0:
            trace.append(round(loss.item(), 4))
        if log and (s + 1) % 50 == 0:
            log({"loss": loss.item(), "lr": lr}, step=s + 1)
    return net.eval(), trace


def distance(a, b):
    d = list(range(len(b) + 1))
    for i, u in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, v in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (u != v))
    return d[-1]


@torch.no_grad()
def score(net, x, ids, labels, device):
    """per trial: the word, the edit distance and label length, the point among the 600 words and among these 100"""
    lp = net(torch.tensor(x, device=device))                # [75, B, V]
    y, n = pad(labels, device)
    ll = torch.stack([-F.ctc_loss(lp[:, b:b + 1].expand(-1, 600, -1).contiguous(), y, torch.full((600,), 75, device=device),
                                  n, reduction="none") for b in range(lp.shape[1])]).cpu().numpy()
    best = lp.argmax(-1).T.tolist()
    out = []
    for b, w in enumerate(ids):
        seq = [v for v, u in zip(best[b], [0] + best[b][:-1]) if v and v != u]
        pts = []
        for cand in (range(600), ids):
            top = max(cand, key=lambda i: ll[b, i])
            same = [i for i in cand if labels[i] == labels[top]]
            pts.append(1 / len(same) if labels[w] == labels[top] else 0.0)
        out.append(dict(word=int(w), distance=distance(labels[w], seq), length=len(labels[w]), all600=pts[0], own100=pts[1]))
    return out


def summary(rows):
    return dict(per=float(np.mean([r["distance"] / r["length"] for r in rows])), all600=float(np.mean([r["all600"] for r in rows])),
                own100=float(np.mean([r["own100"] for r in rows])))


def data(person, test, cond, share, words, unit, split, X):
    """(signals, labels) to train on, and which words are recorded"""
    label = [w[unit] for w in words]
    rec = lambda i: X[person, words[i]["session"], words[i]["number"]]
    real = split["train"] if cond in FULL else split["real"][str(share)]
    x, y = [rec(i) for i in real], [label[i] for i in real]
    if cond == "real100_synth":
        z = np.load(f"{OUT}/signals/{person}_s{test}_a100.npz")
        assert list(z["words"]) == real and set(z["donor"]) <= set(real) and not (z["words"] == z["donor"]).any()
        x += list(z["clean"])
        y += [label[i] for i in z["words"]]
    elif not cond.startswith("real"):
        z = np.load(f"{OUT}/signals/{person}_s{test}_a{share}.npz")
        assert not set(z["words"]) & set(real) and len(z["words"]) + len(real) == len(split["train"])
        x += list(z["noisy" if "noisy" in cond else "clean"])
        swap = split["swap"][str(share)]
        y += [label[swap[str(i)]] if cond.endswith("null") else label[i] for i in z["words"]]
    if cond == "synth_new":
        z = np.load(f"{OUT}/signals/{person}_s{test}_a{share}_new.npz")
        assert not set(z["words"]) & set(split["train"]) and set(z["donor"]) <= set(real)
        x += list(z["clean"])
        y += [label[i] for i in z["words"]]
    return np.stack(x), y, real


def band_name(o):
    return f"{o.band[0]:g}-{o.band[1]:g}Hz" if o.band else ""


def variant(o):
    """what differs from the main comparison, in words: the band, then each setting not at its default"""
    odd = {k: getattr(o, k) for k, v in DEFAULTS.items() if getattr(o, k) != v and (o.band or k != "filter_order")}
    return [band_name(o)] * bool(o.band) + [f"{k}{v:g}" if isinstance(v, float) else f"{k}{v}" for k, v in odd.items()]


def folder(o):
    return f"{OUT}/runs/" + "_".join([o.unit, *variant(o)])


def runs(o):
    """every training these options ask for: [(seed, test, person, condition, share, its result file)]"""
    return [(seed, t, q, c, s, f"{folder(o)}/{q}_s{t}_{c}{'' if c in FULL else f'_a{s}'}_seed{seed}.json")
            for seed in o.seeds for t in o.tests for s in o.shares for c in o.conds for q in o.people
            if c not in FULL or s == o.shares[0]]


def parser():
    p = argparse.ArgumentParser(prog="train.py")
    p.add_argument("--tests", type=int, nargs="+", default=[2, 3, 4, 5])
    p.add_argument("--shares", type=int, nargs="+", default=SHARES)
    p.add_argument("--people", nargs="+", default=PEOPLE)
    p.add_argument("--conds", nargs="+", default=CONDS, choices=CONDS)
    p.add_argument("--unit", default="viseme", choices=list(N_CLASS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--band", type=float, nargs=2, metavar=("LOW", "HIGH"),
                   help="Hz: only this part of the recordings (LOW 0: a low-pass); left out: as recorded. real100 and real only")
    p.add_argument("--filter_order", type=int, default=DEFAULTS["filter_order"], help="the band's Butterworth order, run both ways")
    p.add_argument("--steps", type=int, default=DEFAULTS["steps"], help="updates of a run")
    p.add_argument("--batch_size", type=int, default=DEFAULTS["batch_size"])
    p.add_argument("--min_lr", type=float, default=DEFAULTS["min_lr"])
    p.add_argument("--max_lr", type=float, default=DEFAULTS["max_lr"])
    p.add_argument("--warmup", type=float, default=DEFAULTS["warmup"], help="share of the updates until max_lr, then a cosine down")
    p.add_argument("--weight_decay", type=float, default=DEFAULTS["weight_decay"])
    p.add_argument("--wandb", action="store_true", help="follow the runs in Weights & Biases (track.py)")
    p.add_argument("--wandb_project", default=track.PROJECT)
    p.add_argument("--wandb_entity", help="left out: the account's default team")
    p.add_argument("--wandb_mode", default="online", choices=["online", "offline"], help="offline: send later with wandb sync")
    p.add_argument("--wandb_tags", nargs="*", default=[])
    p.add_argument("--part", default="0/1", help="i/n: this process takes every n-th run from the i-th")
    return p


def check(o):
    """what the parser cannot see"""
    if o.band:
        if not 0 <= o.band[0] < o.band[1] < 50:
            raise ValueError(f"band {o.band}: 0 <= low < high < 50 Hz (the decoder's input is at 100 Hz)")
        if set(o.conds) - {"real100", "real"}:
            raise ValueError("band: only the recordings are filtered, so only with real100 and real")
    if o.steps < 20 or not 0 < o.warmup < 1 or o.filter_order < 1:
        raise ValueError("steps from 20, warmup between 0 and 1, filter_order from 1")
    return o


def go(a):
    """train what is missing of runs(a)"""
    i, n = map(int, a.part.split("/"))
    todo = [r for r in runs(a)[i::n] if not os.path.exists(r[-1])]
    if not todo:
        return
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(SPLITS, encoding="utf-8") as f:
        splits = json.load(f)
    words = load_words()
    X = {k: prepare(v, k, a.band, a.filter_order) for k, v in recordings("meas").items() if k[0] in a.people}
    label = [w[a.unit] for w in words]
    os.makedirs(folder(a), exist_ok=True)
    for seed, test, person, cond, share, path in todo:
        if os.path.exists(path):
            continue
        t0 = time.time()
        x, y, real = data(person, test, cond, share, words, a.unit, splits[str(test)], X)
        cfg = dict(person=person, test=test, cond=cond, share=100 if cond in FULL else share, seed=seed, unit=a.unit,
                   trials=len(x), band=a.band, variant=[v for v in variant(a) if not v.startswith("steps")],
                   **{k: getattr(a, k) for k in DEFAULTS})
        run = None
        if a.wandb:
            try:
                run = track.start(cfg, a.wandb_project, a.wandb_entity, a.wandb_mode, a.wandb_tags)
            except Exception as e:                          # the training matters more; track.py sends it afterwards
                warnings.warn(f"not followed in wandb ({type(e).__name__}: {e}); logged in? (wandb login)")
        net, trace = fit(x, y, N_CLASS[a.unit], seed, a, device, stages(cond, len(real), len(x), a.steps),
                         run and run.log)
        res = {}
        for name, session, first in (("new", test, (test - 1) * 100), ("again", 7, 0)):
            ids = list(range(first, first + 100))
            res[name] = score(net, np.stack([X[person, session, k + 1] for k in range(100)]), ids, label, device)
        for r in res["again"]:
            r["recorded"] = r["word"] in real
        out = dict(**cfg, seconds=round(time.time() - t0, 1), loss=trace,
                   new=summary(res["new"]), again=summary(res["again"]), words=res)
        with open(path + ".part", "w", encoding="utf-8") as f:
            json.dump(out, f)
        os.replace(path + ".part", path)
        if run:
            track.finish(run, out)
        print(band_name(a), os.path.basename(path), f"{out['seconds']:.0f} s | loss {trace[-1]:.3f} | new words PER {out['new']['per']:.3f} "
              f"600 {out['new']['all600']:.3f} 100 {out['new']['own100']:.3f} | again PER {out['again']['per']:.3f}", flush=True)


if __name__ == "__main__":
    go(check(parser().parse_args()))
