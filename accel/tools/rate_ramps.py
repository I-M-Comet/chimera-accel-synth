"""The engine's slow speech against rate 1 + linear stretch (docs/accel.md 12.4, "램프도 늘이기"): compare.py
--frac 0.2 --kinds word on the same word trials of synth/male_lip (rate 1), male_lip_rate<r> (the engine's slow
rate: the phones longer, the movements between them as fast) and male_lip_rate<r>_ramps (synth-batch.ts
--slow-ramps: the gestures' ramps and release holds x 1/rate too). Mean over trial x axis (x, y, z) rows of r_fit,
its null and their difference; RMS ratio, the median.

  python accel/tools/rate_ramps.py        (results: $ACCEL_RESULTS, else ../results beside the repository)
"""
import os
import numpy as np, pandas as pd
from scipy.stats import wilcoxon
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
R = os.environ.get("ACCEL_RESULTS", os.path.join(ROOT, "results")).replace("\\", "/")
RUNS = {"rate 1": "compare_lip_f0.2", "0.5": "compare_lip_rate0.5_f0.2", "0.5 ramps": "compare_lip_rate0.5_ramps_f0.2",
        "0.33": "compare_lip_rate0.33_f0.2", "0.33 ramps": "compare_lip_rate0.33_ramps_f0.2"}
key = ["subject", "session", "number", "sensor", "axis"]
D = {}
for k, f in RUNS.items():
    d = pd.read_csv(f"{R}/{f}/trials.csv"); d = d[(d.kind == "word") & (d.axis != "mag")]
    D[k] = d.set_index(key).sort_index()
common = D["rate 1"].index
for d in D.values(): common = common.intersection(d.index)
rows = {}
for k, d in D.items():
    d = d.loc[common]
    t = d.reset_index().drop_duplicates(["subject", "session", "number"])
    rows[k] = {"stretch left": t.speed_ratio.median(), "r_fit": d.r_fit.mean(), "null": d.r_null_fit.mean(),
               "r - null": (d.r_fit - d.r_null_fit).mean(), "no-fit r - null": (d.r - d.r_null).mean(),
               "RMS synth/meas": (d.rms_synth_g / d.rms_meas_g).median()}
pd.set_option("display.width", 200)
print(f"{len(common)} trial x axis rows")
print(pd.DataFrame(rows).T.round(3).to_string())
m = lambda d: (d.r_fit - d.r_null_fit)
print("\nr - null per sensor")
print(pd.DataFrame({k: m(d.loc[common]).groupby("sensor").mean() for k, d in D.items()}).round(3).to_string())
print("\nr - null per subject")
print(pd.DataFrame({k: m(d.loc[common]).groupby("subject").mean() for k, d in D.items()}).round(3).to_string())
print("\nr - null, the axes rate 1 fits best")
ax = m(D["rate 1"].loc[common]).groupby(["sensor", "axis"]).mean().sort_values(ascending=False).index[:5]
print(pd.DataFrame({k: m(d.loc[common]).groupby(["sensor", "axis"]).mean().loc[ax] for k, d in D.items()}).round(3).to_string())
tr = lambda d: d.loc[common].groupby(["subject", "session", "number"]).r_fit.mean()
for a, b in [("0.5", "0.5 ramps"), ("0.33", "0.33 ramps"), ("rate 1", "0.5 ramps"), ("rate 1", "0.33 ramps")]:
    x, y = tr(D[a]), tr(D[b])
    print(f"r_fit per trial, {b} above {a}: {100 * (y > x).mean():.0f}% of trials (Wilcoxon p {wilcoxon(x, y).pvalue:.1g})")
