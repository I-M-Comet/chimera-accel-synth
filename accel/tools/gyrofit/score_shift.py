"""The syntheses with the fitted movement of the sites (fit_shift12.py's tables) scored on the recordings as
fit_shift12.py scores its linear model, to check the synthesis does what the fit says (docs/accel.md 14.8).

Each word trial of sessions 6 (new words) and 7 (the words of 1-5 again), every synthesis on the recording's
clock with the current model's timing and gravity alignment (results/synth/male_lip, paths.TRIALS; the
engine's articulators are the same in all of them, only the sensor model differs):
  model           male_lip                  no fitted tilt
  tilt            male_tilt                 + the shared tilt (ARTIC_TILT)
  tilt_scale      male_tilt_scale           + the sites' own movement scaled (SHIFT_SCALE, --shift-scale 1)
  own_tilt        male_tilt_<person>        the person's own tilt instead
  own_tilt_shift  male_tilt_<person>_shift  + their own extra movement (articShift_<person>.json, --shift-table)
  own_curve       male_curve_<person>       their tilt as curves of the articulators with the movement fitted with
                                            it, jointly (articCurve_<person>.json, --curve-table)
  own_filter      male_filter_<person>      those curves with a filter in the synthesis's time on top, and lateral
                                            (articFilter_<person>.json, --curve-table)
R^2 of the measured band per person x sensor x session (the 3 axes and the person's trials pooled), in
0.3-2, 2-20 and 0.3-20 Hz, next to fit_shift12.py's prediction (fit_shift12.csv, fitted in 0.3-20 Hz; own_curve:
fit_shift_spline.py's joint fit, tilt curved, shift straight, fit_shift_spline.csv; own_filter: fit_filter.py's,
the variant its tables are of, fit_filter.csv)
-> <results>/gyrofit/score_shift.csv."""
import os
import numpy as np
import pandas as pd

from paths import RESULTS, CACHE, TRIALS, FRAC  # noqa: E402  (puts accel/tools on the path)
import compare as C  # noqa: E402

FS = 111.0
BANDS = [(0.3, 2.0), (2.0, 20.0), (0.3, 20.0)]
SENS = ["S1", "S2", "S3", "S4", "S5"]
MODELS = {"model": "male_lip", "tilt": "male_tilt", "tilt_scale": "male_tilt_scale",
          "own_tilt": "male_tilt_{p}", "own_tilt_shift": "male_tilt_{p}_shift", "own_curve": "male_curve_{p}",
          "own_filter": "male_filter_{p}"}

z = np.load(os.path.join(CACHE, "prep_artic.npz"), allow_pickle=True)
acc, trial, subj, sess, content, lens = (z[k] for k in ("acc", "trial", "subj", "sess", "content", "lens"))
offs = np.r_[0, np.cumsum(lens)]
meta = np.load(os.path.join(CACHE, "meas.npz"), allow_pickle=True)["meta"]
tri = pd.read_csv(TRIALS)
tri = tri[tri.kind == "word"].drop_duplicates(["subject", "session", "number"]).set_index(["subject", "session", "number"])
base = C.Rates([f"{RESULTS}/synth/male_lip"], FS, (0.3, 20.0), FRAC, 0.3)
syns = {}


def synth(name):
    if name not in syns:
        folder = f"{RESULTS}/synth/{name}"
        if not os.path.exists(f"{folder}/index.json"):
            raise SystemExit(f"no {folder}: synthesize it first (accel/tools/gyrofit/README.md, 6)")
        syns[name] = C.Synth(folder, FS)
    return syns[name]


sse, yy = {}, {}
for i in np.flatnonzero(sess >= 6):
    s_, se, num, cont = meta[i][0], int(meta[i][1]), int(meta[i][2]), meta[i][3]
    assert (s_, se, cont) == (subj[i], sess[i], content[i])
    a_raw = acc[offs[i]:offs[i + 1]].astype(float)
    n = len(a_raw)
    tr = tri.loc[(s_, se, num)]
    m0, m1 = int(round(tr.meas_start_s * FS)), int(round(tr.meas_end_s * FS))
    _, nat, s0, s1 = base.pick(cont, m1 - m0)
    R = np.array([C.rot_between(g, h) for g, h in zip(C.gravity_dirs(nat), C.gravity_dirs(a_raw))])
    k = (m1 - m0) / max(1, s1 - s0) * tr.fit_scale
    tau = (s0 + s1) / 2 / FS + (np.arange(n) / FS - (m0 + m1) / 2 / FS - tr.fit_shift_s) / k
    l0, l1 = trial[i]
    ys = {m: np.einsum("tsc,sdc->tsd", synth(f.format(p=s_)).readings(cont, tau, k), R) for m, f in MODELS.items()}
    for b, (lo, hi) in enumerate(BANDS):
        mb = C.bandpass(a_raw, FS, lo, hi)[l0:l1]
        e = (mb ** 2).sum((0, 2))
        key = (s_, se, b)
        yy[key] = yy.get(key, 0) + e
        for m, y in ys.items():
            d = ((mb - C.bandpass(y, FS, lo, hi)[l0:l1]) ** 2).sum((0, 2))
            sse[key + (m,)] = sse.get(key + (m,), 0) + d
    if i % 200 == 0:
        print(i, flush=True)

rows = []
for (p, se, b), Y in yy.items():
    for si, sn in enumerate(SENS):
        rows.append(dict(subject=p, session=se, score_band="%g-%g" % BANDS[b], sensor=sn,
                         **{m: 1 - sse[(p, se, b, m)][si] / Y[si] for m in MODELS}))
D = pd.DataFrame(rows)
D.to_csv(os.path.join(CACHE, "score_shift.csv"), index=False)
F = pd.read_csv(os.path.join(CACHE, "fit_shift12.csv"))
F = F[F.fit_band == "0.3-20"]
G = pd.read_csv(os.path.join(CACHE, "fit_shift_spline.csv"))
G = G[(G.fit == "joint") & (G.tilt == "spline") & (G["shift"] == "linear") & ~G.null]
F = F.merge(G.rename(columns={"band": "score_band", "r2": "own_curve"})[["subject", "sensor", "session", "score_band", "own_curve"]],
            on=["subject", "sensor", "session", "score_band"])
import json  # noqa: E402
VARIANT = json.load(open(os.path.join(CACHE, "articFilter_HHJ.json"), encoding="utf-8"))["variant"]
H = pd.read_csv(os.path.join(CACHE, "fit_filter.csv"))
H = H[(H.variant == VARIANT) & ~H.null]
F = F.merge(H.rename(columns={"band": "score_band", "r2": "own_filter"})[["subject", "sensor", "session", "score_band", "own_filter"]],
            on=["subject", "sensor", "session", "score_band"])
pd.set_option("display.width", 220)
for se in (6, 7):
    print(f"\nsession {se}: R^2 (%), mean of the 25 person x sensor cells; synthesized | fit_shift12's linear prediction")
    t = (D[D.session == se].groupby("score_band")[list(MODELS)].mean() * 100).round(1)
    f = (F[F.session == se].groupby("score_band")[list(MODELS)].mean() * 100).round(1)
    print(pd.concat({"synthesized": t, "fit": f}, axis=1).to_string())
d = D[(D.session == 6) & (D.score_band == "0.3-20")]
print("\nsession 6, 0.3-20 Hz, per sensor (synthesized)")
print((d.groupby("sensor")[list(MODELS)].mean() * 100).round(1).to_string())
print("\nper person, session 6, 0.3-20 Hz (mean of sensors, synthesized)")
print((d.groupby("subject")[list(MODELS)].mean() * 100).round(1).to_string())
for se in (6, 7):
    d = D[(D.session == se) & (D.score_band == "0.3-20")]
    print(f"session {se}, 0.3-20 Hz: own_curve above own_tilt_shift in {(d.own_curve > d.own_tilt_shift).sum()} of {len(d)} cells; "
          f"own_filter ({VARIANT}) above own_curve in {(d.own_filter > d.own_curve).sum()}")
