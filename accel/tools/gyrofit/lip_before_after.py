"""Baseline (results/compare, or the trials.csv given second) vs a new compare run: per-trial means of the 15 axes' r, then trial
means (as accel.md 12.3-12.5); Wilcoxon on paired trials; per sensor/axis r - null; RMS ratios."""
import sys
import numpy as np
from paths import DATA, RESULTS, CACHE, ARTIC  # noqa: F401
import pandas as pd
from scipy.stats import wilcoxon

base = pd.read_csv(sys.argv[2] if len(sys.argv) > 2 else f"{RESULTS}/compare/trials.csv")
new = pd.read_csv(sys.argv[1])
K = ["subject", "kind", "session", "number"]


def per_trial(d):
    d = d[d.axis != "mag"].copy()
    d["ratio"] = d.rms_synth_g / d.rms_meas_g
    g = d.groupby(K)
    return g[["r", "r_null", "r_fit", "r_null_fit"]].mean().join(g.ratio.median().rename("ratio_med")).join(g.speed_ratio.first())


for kind in ("word", "sentence"):
    b, n = per_trial(base[base.kind == kind]), per_trial(new[new.kind == kind])
    j = b.join(n, lsuffix="_b", rsuffix="_n", how="inner")
    print(f"\n{kind}: {len(j)} trials")
    for col in ("r", "r_null", "r_fit", "r_null_fit"):
        print(f"  {col:11s} base {j[col + '_b'].mean():+.3f}  new {j[col + '_n'].mean():+.3f}")
    for a, nl in (("r", "r_null"), ("r_fit", "r_null_fit")):
        db, dn = j[a + "_b"] - j[nl + "_b"], j[a + "_n"] - j[nl + "_n"]
        p = wilcoxon(dn, db).pvalue
        print(f"  {a} - null: base {db.mean():+.4f}  new {dn.mean():+.4f}  (Wilcoxon p {p:.2g}; new higher in {100 * (j[a + '_n'] > j[a + '_b']).mean():.0f}% of trials for {a})")
    bb, nn = base[(base.kind == kind) & (base.axis != "mag")], new[(new.kind == kind) & (new.axis != "mag")]
    print(f"  RMS synth/meas median: base {np.median(bb.rms_synth_g / bb.rms_meas_g):.2f}  new {np.median(nn.rms_synth_g / nn.rms_meas_g):.2f}")
    print("  per sensor/axis: r - null (span only)  base -> new   |  r_fit - null_fit  base -> new   |  RMS ratio base -> new")
    for s in ("S1", "S2", "S3", "S4", "S5"):
        for ax in ("x", "y", "z"):
            q0, q1 = bb[(bb.sensor == s) & (bb.axis == ax)], nn[(nn.sensor == s) & (nn.axis == ax)]
            print(f"    {s} {ax}: {(q0.r - q0.r_null).mean():+.3f} -> {(q1.r - q1.r_null).mean():+.3f}   |  "
                  f"{(q0.r_fit - q0.r_null_fit).mean():+.3f} -> {(q1.r_fit - q1.r_null_fit).mean():+.3f}   |  "
                  f"{np.median(q0.rms_synth_g / q0.rms_meas_g):.2f} -> {np.median(q1.rms_synth_g / q1.rms_meas_g):.2f}")
