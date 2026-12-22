"""The fits at the speech spans' two thresholds side by side, on the same windows (docs/accel.md 14.8, 2026-12-22).

Each word trial of sessions 6 (new words) and 7 (the words of 1-5 again) is scored twice, each with its own
timing and its own syntheses:
  0.3  results/compare_lip's timing, the synthetic's span at 0.3, the syntheses in results/synth_f0.3/
  0.2  results/compare_lip_f0.2's timing, the synthetic's span at 0.2, the syntheses in results/synth/
and both over the same window: the union of the two speech spans, +- 0.4 s (prep_artic.py's PAD). A model fitted
on longer spans would otherwise be scored on more of the slow movement. The models as score_shift.py: model
(male_lip, the same in both), tilt, tilt_scale, own_tilt, own_tilt_shift. R^2 of the measured band per person x
sensor x session (the 3 axes and the person's trials pooled), in 0.3-2, 2-20 and 0.3-20 Hz
-> <results>/gyrofit/score_frac.csv."""
import os
import numpy as np
import pandas as pd

from paths import RESULTS, CACHE  # noqa: E402  (puts accel/tools on the path)
import compare as C  # noqa: E402

FS = 111.0
PAD = 0.4
BANDS = [(0.3, 2.0), (2.0, 20.0), (0.3, 20.0)]
SENS = ["S1", "S2", "S3", "S4", "S5"]
MODELS = {"model": "male_lip", "tilt": "male_tilt", "tilt_scale": "male_tilt_scale",
          "own_tilt": "male_tilt_{p}", "own_tilt_shift": "male_tilt_{p}_shift"}
RUNS = {"0.3": (0.3, f"{RESULTS}/compare_lip/trials.csv", f"{RESULTS}/synth_f0.3"),
        "0.2": (0.2, f"{RESULTS}/compare_lip_f0.2/trials.csv", f"{RESULTS}/synth")}

z = np.load(os.path.join(CACHE, "prep_artic.npz"), allow_pickle=True)
acc, subj, sess, content, lens = (z[k] for k in ("acc", "subj", "sess", "content", "lens"))
offs = np.r_[0, np.cumsum(lens)]
meta = np.load(os.path.join(CACHE, "meas.npz"), allow_pickle=True)["meta"]


def table(path):
    t = pd.read_csv(path)
    return t[t.kind == "word"].drop_duplicates(["subject", "session", "number"]).set_index(["subject", "session", "number"])


tris = {r: table(p) for r, (_, p, _) in RUNS.items()}
bases = {r: C.Rates([f"{RESULTS}/synth/male_lip"], FS, (0.3, 20.0), f, 0.3) for r, (f, _, _) in RUNS.items()}
syns = {}


def synth(root, name):
    folder = f"{RESULTS}/synth/male_lip" if name == "male_lip" else f"{root}/{name}"   # male_lip has no fitted tables
    if folder not in syns:
        if not os.path.exists(f"{folder}/index.json"):
            raise SystemExit(f"no {folder}")
        syns[folder] = C.Synth(folder, FS)
    return syns[folder]


sse, yy = {}, {}
for i in np.flatnonzero(sess >= 6):
    s_, se, num, cont = meta[i][0], int(meta[i][1]), int(meta[i][2]), meta[i][3]
    assert (s_, se, cont) == (subj[i], sess[i], content[i])
    a_raw = acc[offs[i]:offs[i + 1]].astype(float)
    n = len(a_raw)
    spans = {r: (int(round(t.loc[(s_, se, num)].meas_start_s * FS)), int(round(t.loc[(s_, se, num)].meas_end_s * FS))) for r, t in tris.items()}
    l0 = max(0, min(m0 for m0, _ in spans.values()) - int(PAD * FS))
    l1 = min(n, max(m1 for _, m1 in spans.values()) + int(PAD * FS))
    mbs = [C.bandpass(a_raw, FS, lo, hi)[l0:l1] for lo, hi in BANDS]
    for b, mb in enumerate(mbs):
        key = (s_, se, b)
        yy[key] = yy.get(key, 0) + (mb ** 2).sum((0, 2))
    for r, (_, _, root) in RUNS.items():
        tr = tris[r].loc[(s_, se, num)]
        m0, m1 = spans[r]
        _, nat, s0, s1 = bases[r].pick(cont, m1 - m0)
        R = np.array([C.rot_between(g, h) for g, h in zip(C.gravity_dirs(nat), C.gravity_dirs(a_raw))])
        k = (m1 - m0) / max(1, s1 - s0) * tr.fit_scale
        tau = (s0 + s1) / 2 / FS + (np.arange(n) / FS - (m0 + m1) / 2 / FS - tr.fit_shift_s) / k
        for m, f in MODELS.items():
            y = np.einsum("tsc,sdc->tsd", synth(root, f.format(p=s_)).readings(cont, tau, k), R)
            for b, (lo, hi) in enumerate(BANDS):
                d = ((mbs[b] - C.bandpass(y, FS, lo, hi)[l0:l1]) ** 2).sum((0, 2))
                sse[(s_, se, b, r, m)] = sse.get((s_, se, b, r, m), 0) + d
    if i % 200 == 0:
        print(i, flush=True)

rows = []
for (p, se, b), Y in yy.items():
    for si, sn in enumerate(SENS):
        for r in RUNS:
            rows.append(dict(subject=p, session=se, score_band="%g-%g" % BANDS[b], sensor=sn, frac=r,
                             **{m: 1 - sse[(p, se, b, r, m)][si] / Y[si] for m in MODELS}))
D = pd.DataFrame(rows)
D.to_csv(os.path.join(CACHE, "score_frac.csv"), index=False)
pd.set_option("display.width", 220)
for se in (6, 7):
    print(f"\nsession {se}: R^2 (%), mean of the 25 person x sensor cells, the same windows for both thresholds")
    t = (D[D.session == se].groupby(["score_band", "frac"])[list(MODELS)].mean() * 100).round(1)
    print(t.to_string())
d = D[(D.session == 6)]
print("\nper person, session 6 (mean of sensors): own_tilt_shift, 0.3 | 0.2")
print((d.pivot_table(index="subject", columns=["score_band", "frac"], values="own_tilt_shift") * 100).round(1).to_string())
print("\nper person, session 6, 0.3-2 Hz (mean of sensors): own_tilt, 0.3 | 0.2")
print((d[d.score_band == "0.3-2"].pivot_table(index="subject", columns="frac", values="own_tilt") * 100).round(1).to_string())
