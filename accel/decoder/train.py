"""Train and score the decoder on one person's words, per condition (accel/decoder/README.md):

  real100         every training word's recording (the ceiling)
  real            a % of them
  synth           those, and the other words' synthetic signals
  synth_null      as synth, the synthetic signals' labels swapped among themselves (splits.py)
  synth_noisy, synth_noisy_null    the same with the lending recording's residual as noise (signals.py)

Every run takes the same number of updates of 32 trials, however many words it has; no validation, the last
update's model is scored. The model, optimizer, learning-rate schedule and augmentation (each trial as it is,
time-warped, and sped up, equally often) are the decoder project's accel-conv ones.

Scored on the test session's 100 words (new words) and on session 7 (session 1's words again: some trained on
recorded, some only synthetic). A word's score: the edit distance of the greedy output to its label, and whether
it has the best CTC score of the 600 words, and of its session's 100 (words of one label share the point).
-> <results>/decoder/runs/<unit>/<person>_s<test>_<condition>[_a<a>]_seed<n>.json; runs that are there are skipped.
    python accel/decoder/train.py --tests 6 --shares 25 [--part 0/2] [--people HHJ ...] [--conds ...] [--unit phoneme]"""
import argparse
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from common import N_CLASS, OUT, PEOPLE, SHARES, SPLITS, load_words, prepare, recordings
from model import AccelCRNN

STEPS, BATCH = 12000, 32
LR_LOW, LR_HIGH, WARM = 1e-4, 5e-4, 0.2
CONDS = ["real100", "real", "synth", "synth_null", "synth_noisy", "synth_noisy_null"]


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


def fit(x, labels, n_class, seed, steps, device):
    torch.manual_seed(seed)
    g = torch.Generator(device).manual_seed(seed)
    x = torch.tensor(x, device=device)
    y, n = pad(labels, device)
    net = AccelCRNN(n_class).to(device).train()
    opt = torch.optim.AdamW(net.parameters(), lr=LR_LOW, weight_decay=0.01)
    N, queue, trace = 3 * len(x), torch.zeros(0, dtype=torch.long, device=device), []
    frames = torch.full((BATCH,), 75, device=device)
    for s in range(steps):
        p = s / steps
        lr = LR_LOW + (LR_HIGH - LR_LOW) * (p / WARM if p < WARM else (1 + math.cos(math.pi * (p - WARM) / (1 - WARM))) / 2)
        for q in opt.param_groups:
            q["lr"] = lr
        while len(queue) < BATCH:                          # each pass: every trial once in each of the three forms
            queue = torch.cat([queue, torch.randperm(N, generator=g, device=device)])
        b, queue = queue[:BATCH], queue[BATCH:]
        i, mode = b // 3, b % 3
        loss = F.ctc_loss(net(augment(x[i], mode, g)), y[i], frames, n[i], zero_infinity=True)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (s + 1) % (steps // 20) == 0:
            trace.append(round(loss.item(), 4))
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
    real = split["train"] if cond == "real100" else split["real"][str(share)]
    x, y = [rec(i) for i in real], [label[i] for i in real]
    if cond.startswith("synth"):
        z = np.load(f"{OUT}/signals/{person}_s{test}_a{share}.npz")
        assert not set(z["words"]) & set(real) and len(z["words"]) + len(real) == len(split["train"])
        x += list(z["noisy" if "noisy" in cond else "clean"])
        swap = split["swap"][str(share)]
        y += [label[swap[str(i)]] if cond.endswith("null") else label[i] for i in z["words"]]
    return np.stack(x), y, real


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tests", type=int, nargs="+", default=[2, 3, 4, 5])
    p.add_argument("--shares", type=int, nargs="+", default=SHARES)
    p.add_argument("--people", nargs="+", default=PEOPLE)
    p.add_argument("--conds", nargs="+", default=CONDS, choices=CONDS)
    p.add_argument("--unit", default="viseme", choices=list(N_CLASS))
    p.add_argument("--seeds", type=int, nargs="+", default=[0])
    p.add_argument("--steps", type=int, default=STEPS)
    p.add_argument("--part", default="0/1", help="i/n: this process takes every n-th run from the i-th")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    with open(SPLITS, encoding="utf-8") as f:
        splits = json.load(f)
    words = load_words()
    X = {k: prepare(v, k) for k, v in recordings("meas").items() if k[0] in a.people}
    label = [w[a.unit] for w in words]
    folder = f"{OUT}/runs/{a.unit}" + ("" if a.steps == STEPS else f"_steps{a.steps}")
    os.makedirs(folder, exist_ok=True)
    runs = [(seed, t, q, c, s) for seed in a.seeds for t in a.tests for s in a.shares for c in a.conds for q in a.people
            if c != "real100" or s == a.shares[0]]
    i, n = map(int, a.part.split("/"))
    for seed, test, person, cond, share in runs[i::n]:
        path = f"{folder}/{person}_s{test}_{cond}{'' if cond == 'real100' else f'_a{share}'}_seed{seed}.json"
        if os.path.exists(path):
            continue
        t0 = time.time()
        x, y, real = data(person, test, cond, share, words, a.unit, splits[str(test)], X)
        net, trace = fit(x, y, N_CLASS[a.unit], seed, a.steps, device)
        res = {}
        for name, session, first in (("new", test, (test - 1) * 100), ("again", 7, 0)):
            ids = list(range(first, first + 100))
            res[name] = score(net, np.stack([X[person, session, k + 1] for k in range(100)]), ids, label, device)
        for r in res["again"]:
            r["recorded"] = r["word"] in real
        out = dict(person=person, test=test, cond=cond, share=100 if cond == "real100" else share, seed=seed, unit=a.unit,
                   steps=a.steps, trials=len(x), seconds=round(time.time() - t0, 1), loss=trace,
                   new=summary(res["new"]), again=summary(res["again"]), words=res)
        with open(path + ".part", "w", encoding="utf-8") as f:
            json.dump(out, f)
        os.replace(path + ".part", path)
        print(os.path.basename(path), f"{out['seconds']:.0f} s | loss {trace[-1]:.3f} | new words PER {out['new']['per']:.3f} "
              f"600 {out['new']['all600']:.3f} 100 {out['new']['own100']:.3f} | again PER {out['again']['per']:.3f}", flush=True)


if __name__ == "__main__":
    main()
