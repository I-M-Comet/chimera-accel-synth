"""The decoder runs (train.py) in tables, and the comparisons between conditions paired by word.

Measures (%): PER (edit distance over label length, lower is better), the word right among the 600 and among the
session's 100. Sets: new (the test session's words), and session 7's words split by how the run knew them:
again_recorded (trained on recorded) and again_replaced (synthetic in synth*, absent in real; the ceiling had all
recorded, so its rows show the same words). A comparison is the mean difference over the same person, test session,
seed and word, with a 95 % interval from drawing the words again (a word's trials of all people together) and how
many people moved the good way.
-> <results>/decoder/summary_<unit>.csv, comparisons_<unit>.csv
    python accel/decoder/summarize.py [--unit viseme] [--tests 6]"""
import argparse
import glob
import json

import numpy as np
import pandas as pd

from common import FULL, OUT

MEASURES = {"per": -1, "all600": 1, "own100": 1}          # +1: higher is better
PAIRS = [("real100_synth", "real100"), ("synth", "real"), ("synth_new", "synth"), ("synth_new", "real"),
         ("synth_then_real", "synth"), ("mix_then_real", "synth"), ("mix_then_real", "synth_then_real"),
         ("synth_then_real", "real"), ("mix_then_real", "real"),
         ("synth_noisy", "real"), ("synth", "synth_null"), ("synth_noisy", "synth_noisy_null"),
         ("synth_null", "real"), ("synth_noisy_null", "real"), ("synth_noisy", "synth"), ("real100", "real")]
KEYS = ["person", "test", "seed", "word"]


def load(unit, tests):
    rows, replaced = [], {}
    runs = [json.load(open(f, encoding="utf-8")) for f in sorted(glob.glob(f"{OUT}/runs/{unit}/*.json"))]
    runs = [r for r in runs if not tests or r["test"] in tests]
    for r in runs:                                          # which of session 7's words a share leaves recorded
        if r["cond"] not in FULL:
            replaced[r["test"], r["share"]] = {w["word"] for w in r["words"]["again"] if not w["recorded"]}
    shares = sorted({s for _, s in replaced})
    for r in runs:
        for share in (shares if r["cond"] in FULL else [r["share"]]):            # all recorded: beside every share
            for name, ws in r["words"].items():
                for w in ws:
                    part = name if name == "new" else (
                        "again_replaced" if w["word"] in replaced[r["test"], share] else "again_recorded")
                    rows.append(dict(cond=r["cond"], share=share, person=r["person"], test=r["test"], seed=r["seed"], set=part,
                                     word=w["word"], per=100 * w["distance"] / w["length"], all600=100 * w["all600"],
                                     own100=100 * w["own100"]))
    return pd.DataFrame(rows)


def compare(D, a, b, rng, draws=2000):
    x = D[D.cond == a].set_index(KEYS)[list(MEASURES)]
    y = D[D.cond == b].set_index(KEYS)[list(MEASURES)]
    d = (x - y).dropna().reset_index()
    if d.empty:
        return None
    w = d.groupby("word")[list(MEASURES)].agg(["sum", "count"])
    out = dict(a=a, b=b, trials=len(d))
    pick = rng.integers(len(w), size=(draws, len(w)))
    for m, good in MEASURES.items():
        s, n = w[m]["sum"].to_numpy(), w[m]["count"].to_numpy()
        lo, hi = np.percentile(s[pick].sum(1) / n[pick].sum(1), [2.5, 97.5])
        out |= {m: d[m].mean(), f"{m}_lo": lo, f"{m}_hi": hi, f"{m}_people": int((good * d.groupby("person")[m].mean() > 0).sum())}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--unit", default="viseme")
    p.add_argument("--tests", type=int, nargs="+", default=[])
    a = p.parse_args()
    D = load(a.unit, a.tests)
    pd.set_option("display.width", 200, "display.max_columns", 50)
    order = ["real100_synth", "real100", "mix_then_real", "synth_then_real", "synth_new", "synth", "synth_noisy", "real", "synth_null", "synth_noisy_null"]
    order = [c for c in order if c in set(D.cond)]
    means = D.groupby(["set", "share", "cond", "person"])[list(MEASURES)].mean()
    means.reset_index().to_csv(f"{OUT}/summary_{a.unit}.csv", index=False)
    rng, rows = np.random.default_rng(0), []
    for (name, share), d in D.groupby(["set", "share"], sort=True):
        t = means.loc[name, share].groupby("cond").mean().loc[lambda t: [c for c in order if c in t.index]]
        by = means.loc[name, share].per.unstack("person").loc[t.index]
        print(f"\n{name}, a = {share} % ({d.word.nunique()} words, {d.person.nunique()} people, test sessions "
              f"{sorted(d.test.unique().tolist())}); right: PER by person")
        print(pd.concat([t, by], axis=1).round(1).to_string())
        for x, y in PAIRS:
            c = compare(d, x, y, rng)
            if c:
                rows.append(dict(set=name, share=share, **c))
                print(f"  {x} - {y}: " + ", ".join(f"{m} {c[m]:+.1f} [{c[m + '_lo']:+.1f}, {c[m + '_hi']:+.1f}] "
                                                   f"{c[m + '_people']}/{d.person.nunique()}" for m in MEASURES))
    pd.DataFrame(rows).to_csv(f"{OUT}/comparisons_{a.unit}.csv", index=False)


if __name__ == "__main__":
    main()
