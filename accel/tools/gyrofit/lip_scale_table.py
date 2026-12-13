"""lipTilt 0 / 1 / 2 / 3 side by side: per-trial means of the 15 axes, trial means; Wilcoxon of each against 1."""
import numpy as np
from paths import DATA, RESULTS, CACHE, ARTIC  # noqa: F401
import pandas as pd
from scipy.stats import wilcoxon

R = f"{RESULTS}"
RUNS = {0: f"{R}/compare/trials.csv", 1: f"{R}/compare_lip/trials.csv", 2: f"{R}/compare_lip2/trials.csv", 3: f"{R}/compare_lip3/trials.csv"}
K = ["subject", "kind", "session", "number"]
D = {m: pd.read_csv(p).query("axis != 'mag'") for m, p in RUNS.items()}


def per_trial(d):
    d = d.assign(span=d.r - d.r_null, fit=d.r_fit - d.r_null_fit)
    return d.groupby(K)[["r", "r_null", "r_fit", "r_null_fit", "span", "fit"]].mean()


for kind in ("word", "sentence"):
    T = {m: per_trial(d[d.kind == kind]) for m, d in D.items()}
    print(f"\n{kind} ({len(T[1])} trials)    m:      " + "      ".join(str(m) for m in RUNS))
    for col, name in (("r", "r span"), ("r_null", "null"), ("span", "r - null"), ("r_fit", "r fitted"), ("r_null_fit", "null"), ("fit", "r - null")):
        print(f"  {name:14s} " + "  ".join(f"{T[m][col].mean():+.4f}" for m in RUNS))
    rms = {m: np.median(d[d.kind == kind].rms_synth_g / d[d.kind == kind].rms_meas_g) for m, d in D.items()}
    print(f"  {'RMS ratio':14s} " + "  ".join(f"{rms[m]:7.2f}" for m in RUNS))
    for m in (2, 3):
        for col in ("span", "fit"):
            a, b = T[m][col], T[1][col].reindex(T[m].index)
            print(f"  m={m} vs 1, {col}: higher in {100 * (a > b).mean():.0f}% of trials, Wilcoxon p {wilcoxon(a, b).pvalue:.2g}")
    print("  per axis: r - null span | fitted | RMS ratio, m = 0 / 1 / 2 / 3")
    for s in ("S1", "S2", "S3", "S4", "S5"):
        for ax in ("x", "y", "z"):
            q = {m: d[(d.kind == kind) & (d.sensor == s) & (d.axis == ax)] for m, d in D.items()}
            sp = " ".join(f"{(q[m].r - q[m].r_null).mean():+.3f}" for m in RUNS)
            ft = " ".join(f"{(q[m].r_fit - q[m].r_null_fit).mean():+.3f}" for m in RUNS)
            rr = " ".join(f"{np.median(q[m].rms_synth_g / q[m].rms_meas_g):.2f}" for m in RUNS)
            print(f"    {s} {ax}: {sp} | {ft} | {rr}")
