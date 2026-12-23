"""What each person's fitted extra movement of the sites (fit_shift12.py's articShift_<person>.json) does to the
engine's own movement (docs/accel.md 14.8, "개인 병진 맞춤 자세히"): per person x sensor x head axis, over the
600 words of synth/male_tilt_<person> (the engine's paths) and male_tilt_<person>_shift (with the extra), the
paths' standard deviations about rest (mm), the extra's regression slope on the engine's movement (beta; -1: it
cancels it), their correlation r, and keep = the movement with the extra / the engine's (RMS ratio).

    python accel/tools/gyrofit/shift_vs_engine.py   -> <results>/gyrofit/shift_vs_engine.csv"""
import json, os
import numpy as np, pandas as pd
from paths import RESULTS, CACHE  # noqa: E402
R = f"{RESULTS}/synth"
rows = []
for p in ["HHJ", "JJH", "LJSA", "LTG", "SMC"]:
    A, B = (json.load(open(f"{R}/{f}/index.json", encoding="utf-8")) for f in (f"male_tilt_{p}", f"male_tilt_{p}_shift"))
    nf = A["settings"]["kinFields"]
    E, X = [], []
    for w, it in A["items"].items():
        if w not in B["items"] or " " in w:
            continue
        a = np.fromfile(f"{R}/male_tilt_{p}/{it['kinFile']}", "<f4").reshape(-1, 6, nf)[:, :5, :3] * 1000
        b = np.fromfile(f"{R}/male_tilt_{p}_shift/{B['items'][w]['kinFile']}", "<f4").reshape(-1, 6, nf)[:, :5, :3] * 1000
        E.append(a - a[0]); X.append(b - a)
    E, X = np.concatenate(E), np.concatenate(X)
    for s in range(5):
        for c, ax in enumerate("xyz"):
            e, x = E[:, s, c], X[:, s, c]
            if e.std() < 1e-3:
                rows.append(dict(person=p, sensor=f"S{s+1}", axis=ax, eng_mm=e.std(), extra_mm=x.std(), beta=np.nan, r=np.nan, keep=np.nan)); continue
            beta = (x * e).sum() / (e * e).sum()
            rows.append(dict(person=p, sensor=f"S{s+1}", axis=ax, eng_mm=e.std(), extra_mm=x.std(), beta=beta,
                             r=np.corrcoef(x, e)[0, 1], keep=(e + x).std() / e.std()))
D = pd.DataFrame(rows)
D.to_csv(os.path.join(CACHE, "shift_vs_engine.csv"), index=False)
pd.set_option("display.width", 200)
print(D.groupby(["sensor", "axis"])[["eng_mm", "extra_mm", "beta", "r", "keep"]].median().round(2).to_string())
xy = D[D.axis != "z"]
print("\nx, y over 25 cells: beta median", round(xy.beta.median(), 2), "r median", round(xy.r.median(), 2), "r < -0.9:", (xy.r < -0.9).sum(), "/", len(xy))
print(D[D.sensor == "S4"].pivot_table(index="person", columns="axis", values="r").round(2).to_string())
