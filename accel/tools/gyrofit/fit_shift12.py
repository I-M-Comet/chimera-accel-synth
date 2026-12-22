"""Each board's extra translation from all 12 articulators, fitted to the accelerometers on top of
the tilt fit (fit_tilt12.py): shared by the five people, and each person's own (docs/accel.md 14.8).

The model: besides what the engine's geometry moves it, the site moves by p = sum_k D_k (a_k - neutral_k)
(head frame x forward, y up, z lateral; D_k in m per unit articulator: 12 x 3 per sensor). Its
acceleration adds U p'' to the still board's reading (U = R axes0 / g: the board's axes, then the
per-trial gravity alignment R of compare.py), so on top of the model with a tilt table G:
  meas ~ R synth + V sum_k G_k x_k(t) + U sum_k D_k x_k''(t),
x_k the articulator re-timed onto the measured clock (prep_artic.npz), smoothed as synth-batch smooths
the paths (12 Hz in synth time: 12 / stretch on the measured clock) and band-passed. Linear in D: ridge
least squares on the residual over sessions 1-5 with the tilt held (the shared table for the shared
shift, the person's own for theirs), the ridge chosen by leaving one session out; scored on session 6
(new words) and 7 (the words of 1-5 again) as R^2 against the measured energy, in three bands. Fitted
in two bands: 0.3-2 Hz (the tilt's) and 0.3-20 Hz (compare.py's). Also: the new person (shared tilt and
shift both fitted without the person scored), the own tilt and shift fitted jointly (refit tilt), and
simpler: the engine's own site movement scaled per head axis (3 per sensor; "still": scaled to 0).
-> <results>/gyrofit/fit_shift12.csv, fit_shift12_info.csv.

From the 0.3-20 Hz fit, the tables the synthesis reads (regenerate, never edit):
  accel/src/shiftScale.generated.json   the shared scale of each site's own movement per head axis (sensors.ts
                                         SHIFT_SCALE, coupling.shiftScale; synth-batch.ts --shift-scale 1);
                                         an axis the engine does not move a site along keeps 1
  <results>/gyrofit/articShift_<person>.json  that person's own extra movement, on top of their own tilt, in
                                         mm per unit articulator (synth-batch.ts --shift-table)
  accel/src/articShiftPeople.generated.json  the five together (sensors.ts ARTIC_SHIFT_PEOPLE)"""
import json, os
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from paths import RESULTS, CACHE, SYNTHS, TRIALS, FRAC  # noqa: E402  (puts accel/tools on the path)
import compare as C  # noqa: E402

FS = 111.0
SMOOTH = 12.0                     # synth-batch's default path smoothing, Hz in synth time
CAND = ["jaw", "lipAp", "lipProt", "lipWidth", "labiodental", "tbX", "tbY", "ttX", "ttY", "ttCurl", "root", "larynx"]
SENS = ["S1", "S2", "S3", "S4", "S5"]
K = len(CAND)
BANDS = [(0.3, 2.0), (2.0, 20.0), (0.3, 20.0)]
FIT_BANDS = [0, 2]                # indices into BANDS
TABLE_BAND = 2                    # the fit the tables come from
SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))


def tilt_table(path):
    t = json.load(open(path, encoding="utf-8"))["sensors"]
    return np.radians([[[t[sn]["x"][a], t[sn]["z"][a]] for a in CAND] for sn in SENS])   # [5, K, 2]


TILT_SHARED = tilt_table(os.path.join(SRC, "articTilt.generated.json"))

z = np.load(os.path.join(CACHE, "prep_artic.npz"), allow_pickle=True)
acc, reg, trial, subj, sess, content, lens = (z[k] for k in ("acc", "reg", "trial", "subj", "sess", "content", "lens"))
keys = list(z["keys"])
ix = [keys.index(k) for k in CAND]
N = len(lens)
offs = np.r_[0, np.cumsum(lens)]
people = sorted(set(subj))
TILT_OWN = {p: tilt_table(os.path.join(CACHE, f"articTilt_{p}.json")) for p in people}
tri = pd.read_csv(TRIALS)
tri = tri[tri.kind == "word"].drop_duplicates(["subject", "session", "number"]).set_index(["subject", "session", "number"])
meta = np.load(os.path.join(CACHE, "meas.npz"), allow_pickle=True)["meta"]
syn = C.Rates([f"{RESULTS}/synth/{s}" for s in SYNTHS], FS, (0.3, 20.0), FRAC, 0.3)
axes0 = syn.syns[0].axes0                                   # [5, 3 axes, 3 head comps]
UP = np.array([0.0, 1.0, 0.0])
Msens = np.stack([np.cross(axes0[:, c], UP) for c in range(3)], 1)[:, :, [0, 2]]   # [5, 3, 2] per rad


def lowpass(x, hi):
    if hi >= 0.45 * FS:
        return x
    sos = butter(2, hi, btype="low", fs=FS, output="sos")
    n = int(2 * FS); flat = x.reshape(len(x), -1)
    padded = np.concatenate([np.repeat(flat[:1], n, 0), flat, np.repeat(flat[-1:], n, 0)])
    return sosfiltfilt(sos, padded, axis=0)[n:-n].reshape(x.shape)


def d2(x):
    return np.gradient(np.gradient(x, 1 / FS, axis=0), 1 / FS, axis=0)


nb = len(BANDS)
Gxx, Gxa, Gaa = (np.zeros((nb, N, K, K)) for _ in range(3))
bG, bD = np.zeros((nb, N, 5, K, 2)), np.zeros((nb, N, 5, K, 3))
rr, yy = np.zeros((nb, N, 5)), np.zeros((nb, N, 5))
PVV, PVU, PUU = np.zeros((N, 5, 2, 2)), np.zeros((N, 5, 2, 3)), np.zeros((N, 5, 3, 3))
engine_ms = np.zeros((nb, N, 5))   # the engine's own site displacement, summed square (m^2) in the band
# the engine's own site acceleration e (head frame, m/s^2) as a regressor: scaling it per axis (the scale model)
XE, EE, ER = np.zeros((nb, N, 5, K, 3)), np.zeros((nb, N, 5, 3, 3)), np.zeros((nb, N, 5, 3))
for i in range(N):
    s_, se, num, cont = meta[i][0], int(meta[i][1]), int(meta[i][2]), meta[i][3]
    assert (s_, se, cont) == (subj[i], sess[i], content[i])
    a_raw = acc[offs[i]:offs[i + 1]].astype(float)
    n = len(a_raw)
    t = np.arange(n) / FS
    gm = C.gravity_dirs(a_raw)
    tr = tri.loc[(s_, se, num)]
    m0, m1 = int(round(tr.meas_start_s * FS)), int(round(tr.meas_end_s * FS))
    one, nat, s0, s1 = syn.pick(cont, m1 - m0)
    assert one.rate == tr.synth_rate
    R = np.array([C.rot_between(g, h) for g, h in zip(C.gravity_dirs(nat), gm)])
    k = (m1 - m0) / max(1, s1 - s0) * tr.fit_scale
    cs, cb = (s0 + s1) / 2 / FS, (m0 + m1) / 2 / FS
    tau = cs + (t - cb - tr.fit_shift_s) / k
    y = np.einsum("tsc,sdc->tsd", one.readings(cont, tau, k), R)
    Tn, pos = one.paths(cont)[:2]
    p_eng = pos(np.clip(tau, 0, Tn)).reshape(n, 5, 3)
    V = np.einsum("sdc,scj->sdj", R, Msens) * 1000.0              # mg per rad
    U = np.einsum("sdj,sjc->sdc", R, axes0) * 1000.0 / C.G        # mg per m/s^2 (head frame)
    PVV[i], PVU[i], PUU[i] = (np.einsum("sdj,sdm->sjm", V, V), np.einsum("sdj,sdc->sjc", V, U), np.einsum("sdc,sde->sce", U, U))
    xs = lowpass(reg[offs[i]:offs[i + 1]][:, ix].astype(float), SMOOTH / k)
    l0, l1 = trial[i]
    for b, (lo, hi) in enumerate(BANDS):
        xb = C.bandpass(xs, FS, lo, hi)
        xa, x = d2(xb)[l0:l1], xb[l0:l1]
        r = (C.bandpass(a_raw, FS, lo, hi) - C.bandpass(y, FS, lo, hi))[l0:l1] * 1000.0
        mb = C.bandpass(a_raw, FS, lo, hi)[l0:l1] * 1000.0
        Gxx[b, i], Gxa[b, i], Gaa[b, i] = x.T @ x, x.T @ xa, xa.T @ xa
        bG[b, i] = np.einsum("tk,tsd,sdj->skj", x, r, V)
        bD[b, i] = np.einsum("tk,tsd,sdc->skc", xa, r, U)
        rr[b, i], yy[b, i] = (r ** 2).sum((0, 2)), (mb ** 2).sum((0, 2))
        pb = C.bandpass(p_eng, FS, lo, hi)
        engine_ms[b, i] = (pb[l0:l1] ** 2).sum((0, 2))
        e = d2(pb)[l0:l1]                                          # [t, 5, 3]
        XE[b, i] = np.einsum("tk,tsc->skc", x, e)
        EE[b, i] = np.einsum("tsc,tse->sce", e, e)
        ER[b, i] = np.einsum("tsc,sdc,tsd->sc", e, U, r)
    if i % 500 == 0:
        print(i, flush=True)


def blocks(b, s, idx):
    AGG = np.einsum("ikl,ijm->kjlm", Gxx[b, idx], PVV[idx, s]).reshape(2 * K, 2 * K)
    AGD = np.einsum("ikl,ijc->kjlc", Gxa[b, idx], PVU[idx, s]).reshape(2 * K, 3 * K)
    ADD = np.einsum("ikl,ice->kcle", Gaa[b, idx], PUU[idx, s]).reshape(3 * K, 3 * K)
    return AGG, AGD, ADD, bG[b, idx, s].sum(0).reshape(-1), bD[b, idx, s].sum(0).reshape(-1)


def sse(b, s, idx, g, d):
    """per trial: the residual's summed square with tilt g [K, 2] (rad) and shift d [K, 3] (m) added"""
    return (rr[b, idx, s] - 2 * np.einsum("kj,ikj->i", g, bG[b, idx, s]) - 2 * np.einsum("kc,ikc->i", d, bD[b, idx, s])
            + np.einsum("kj,ikl,ijm,lm->i", g, Gxx[b, idx], PVV[idx, s], g)
            + 2 * np.einsum("kj,ikl,ijc,lc->i", g, Gxa[b, idx], PVU[idx, s], d)
            + np.einsum("kc,ikl,ice,le->i", d, Gaa[b, idx], PUU[idx, s], d))


ZG, ZD = np.zeros((K, 2)), np.zeros((K, 3))


def sse_scale(b, s, idx, g, beta):
    """per trial, with tilt g and the engine's own movement scaled by 1 + beta per head axis (no shift)"""
    return (sse(b, s, idx, g, ZD) - 2 * np.einsum("c,ic->i", beta, ER[b, idx, s])
            + 2 * np.einsum("kj,ikc,ijc,c->i", g, XE[b, idx, s], PVU[idx, s], beta)
            + np.einsum("c,ice,ice,e->i", beta, EE[b, idx, s], PUU[idx, s], beta))


def fit_scale(b, s, idx, g):
    A = np.einsum("ice,ice->ce", EE[b, idx, s], PUU[idx, s])
    v = ER[b, idx, s].sum(0) - np.einsum("kj,ikc,ijc->c", g, XE[b, idx, s], PVU[idx, s])
    on = np.diag(A) > 1e-6 * np.diag(A).max()   # an axis the engine does not move the site along keeps its 1
    beta = np.zeros(3)
    beta[on] = np.linalg.solve(A[np.ix_(on, on)], v[on])
    return beta


def fit_tilt(b, s, idx, rho):
    AGG, _, _, bg, _ = blocks(b, s, idx)
    return np.linalg.solve(AGG + rho * np.trace(AGG) / (2 * K) * np.eye(2 * K), bg).reshape(K, 2)


def fit_shift(b, s, idx, rho, g):
    _, AGD, ADD, _, bd = blocks(b, s, idx)
    return np.linalg.solve(ADD + rho * np.trace(ADD) / (3 * K) * np.eye(3 * K), bd - AGD.T @ g.reshape(-1)).reshape(K, 3)


def fit_joint(b, s, idx, rho):
    AGG, AGD, ADD, bg, bd = blocks(b, s, idx)
    A = np.block([[AGG + rho * np.trace(AGG) / (2 * K) * np.eye(2 * K), AGD],
                  [AGD.T, ADD + rho * np.trace(ADD) / (3 * K) * np.eye(3 * K)]])
    th = np.linalg.solve(A, np.r_[bg, bd])
    return th[:2 * K].reshape(K, 2), th[2 * K:].reshape(K, 3)


RHOS = [0.0, 1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0]
tr15 = sess <= 5


def choose(b, s, base, fitter, score):
    """the ridge with the least error over sessions 1-5 of `base`, each left out in turn"""
    err = []
    for rho in RHOS:
        e = 0.0
        for k in range(1, 6):
            fi, te = np.flatnonzero(base & tr15 & (sess != k)), np.flatnonzero(base & (sess == k))
            e += score(te, fitter(fi, rho)).sum()
        err.append(e)
    return RHOS[int(np.argmin(err))]


rows, info = [], []
scale_tab, own_tab, own_ridge = {}, {p: {} for p in people}, {p: {} for p in people}
for fb in FIT_BANDS:
    fbn = "%g-%g" % BANDS[fb]
    for s, sn in enumerate(SENS):
        g_sh = TILT_SHARED[s]
        rho = choose(fb, s, tr15, lambda fi, r: fit_shift(fb, s, fi, r, g_sh), lambda te, d: sse(fb, s, te, g_sh, d))
        d_sh = fit_shift(fb, s, np.flatnonzero(tr15), rho, g_sh)
        rho_t = choose(0, s, tr15, lambda fi, r: fit_tilt(0, s, fi, r), lambda te, g: sse(0, s, te, g, ZD))
        new = {}
        for p in people:
            fi = np.flatnonzero(tr15 & (subj != p))
            g_n = fit_tilt(0, s, fi, rho_t)
            new[p] = (g_n, fit_shift(fb, s, fi, rho, g_n))
        for p in people:
            me = subj == p
            g_o = TILT_OWN[p][s]
            rho_p = choose(fb, s, me, lambda fi, r: fit_shift(fb, s, fi, r, g_o), lambda te, d: sse(fb, s, te, g_o, d))
            d_o = fit_shift(fb, s, np.flatnonzero(tr15 & me), rho_p, g_o)
            rho_j = choose(fb, s, me, lambda fi, r: fit_joint(fb, s, fi, r), lambda te, gd: sse(fb, s, te, *gd))
            gj, dj = fit_joint(fb, s, np.flatnonzero(tr15 & me), rho_j)
            fit_idx = np.flatnonzero(tr15 & me)
            bt_sh, bt_o = fit_scale(fb, s, np.flatnonzero(tr15), g_sh), fit_scale(fb, s, fit_idx, g_o)
            if fb == TABLE_BAND:
                scale_tab[sn] = 1 + bt_sh
                own_tab[p][sn], own_ridge[p][sn] = d_o, rho_p
            nsamp = (trial[fit_idx, 1] - trial[fit_idx, 0]).sum()
            disp = lambda d: 1000 * np.sqrt(np.einsum("kc,ikl,lc->", d, Gxx[2, fit_idx], d) / nsamp)
            info.append(dict(fit_band=fbn, sensor=sn, subject=p, ridge_shared=rho, ridge_own=rho_p, ridge_joint=rho_j,
                             # the shift's own displacement next to the engine's (3-D RMS over the person's fit trials, 0.3-20 Hz, mm)
                             shared_disp_mm=disp(d_sh), own_disp_mm=disp(d_o),
                             engine_disp_mm=1000 * np.sqrt(engine_ms[2, fit_idx, s].sum() / nsamp),
                             **{f"scale_shared_{c}": 1 + bt_sh[j] for j, c in enumerate("xyz")},
                             **{f"scale_own_{c}": 1 + bt_o[j] for j, c in enumerate("xyz")}))
            for ts in (6, 7):
                te = np.flatnonzero(me & (sess == ts))
                for b, band in enumerate(BANDS):
                    Y = yy[b, te, s].sum()
                    r2 = lambda g, d: 1 - sse(b, s, te, g, d).sum() / Y
                    rows.append(dict(fit_band=fbn, score_band="%g-%g" % band, sensor=sn, subject=p, session=ts,
                                     model=r2(ZG, ZD), tilt=r2(g_sh, ZD), tilt_shift=r2(g_sh, d_sh),
                                     new_tilt=r2(new[p][0], ZD), new_tilt_shift=r2(*new[p]),
                                     own_tilt=r2(g_o, ZD), own_tilt_shift=r2(g_o, d_o), own_joint=r2(gj, dj),
                                     tilt_still=1 - sse_scale(b, s, te, g_sh, -np.ones(3)).sum() / Y,
                                     tilt_scale=1 - sse_scale(b, s, te, g_sh, bt_sh).sum() / Y,
                                     own_tilt_scale=1 - sse_scale(b, s, te, g_o, bt_o).sum() / Y,
                                     own_tilt_shared_scale=1 - sse_scale(b, s, te, g_o, bt_sh).sum() / Y,
                                     own_tilt_shared_shift=r2(g_o, d_sh)))
        print(f"fit {fbn} {sn}: shared ridge {rho}", flush=True)

D = pd.DataFrame(rows)
D.to_csv(os.path.join(CACHE, "fit_shift12.csv"), index=False)
I = pd.DataFrame(info)
I.to_csv(os.path.join(CACHE, "fit_shift12_info.csv"), index=False)
pd.set_option("display.width", 220)
cols = ["model", "tilt", "tilt_still", "tilt_scale", "tilt_shift", "new_tilt_shift", "own_tilt", "own_tilt_shared_scale",
        "own_tilt_scale", "own_tilt_shared_shift", "own_tilt_shift", "own_joint"]
for fbn in D.fit_band.unique():
    for ts in (6, 7):
        for sb in D.score_band.unique():
            d = D[(D.fit_band == fbn) & (D.session == ts) & (D.score_band == sb)]
            t = d.groupby("sensor")[cols].mean() * 100
            t.loc["mean"] = t.mean()
            print(f"\nshift fitted {fbn} Hz; R^2 (%) in {sb} Hz, session {ts} (mean over people)")
            print(t.round(1).to_string())
print("\n", I.groupby(["fit_band", "sensor"])[["ridge_shared", "ridge_own", "ridge_joint", "shared_disp_mm", "own_disp_mm", "engine_disp_mm"]].median().round(3).to_string())
print("\nthe engine's movement scaled per head axis (scale model), shared and the median of the five own:\n",
      I.groupby(["fit_band", "sensor"])[[f"scale_{w}_{c}" for w in ("shared", "own") for c in "xyz"]].median().round(3).to_string())

# ---------------------------------------------------------------- the tables (the 0.3-20 Hz fit)
g5 = lambda v: float(f"{v:.5g}")
OUT_SCALE, OUT_PEOPLE = os.path.join(SRC, "shiftScale.generated.json"), os.path.join(SRC, "articShiftPeople.generated.json")
json.dump({
    "note": "accel/tools/gyrofit/fit_shift12.py: how much of the engine's own movement of each site to keep along the head's "
            "x (forward), y (up) and z (lateral) axes, shared by the five people of data/hybrid_accel_5ch_emg_6ch, fitted to "
            "the accelerometers' 0.3-20 Hz band on top of ARTIC_TILT (1: as the engine moves it; an axis the engine does not "
            "move the site along keeps 1). docs/accel.md 14.8. Regenerate, never edit.",
    "sensors": {sn: {c: g5(scale_tab[sn][j]) for j, c in enumerate("xyz")} for sn in SENS},
}, open(OUT_SCALE, "w", encoding="utf-8"), indent=1)
print("\nwrote", OUT_SCALE)
mm = {p: {sn: {c: {a: g5(1000 * own_tab[p][sn][k, j]) for k, a in enumerate(CAND)} for j, c in enumerate("xyz")} for sn in SENS}
      for p in people}
for p in people:
    out_p = os.path.join(CACHE, f"articShift_{p}.json")
    json.dump({
        "note": f"accel/tools/gyrofit/fit_shift12.py: {p}'s own extra movement of each site beyond the engine's, in mm per "
                f"unit change of each articulator from the engine's NEUTRAL along the head's x (forward), y (up), z (lateral), "
                f"fitted to {p}'s word trials of sessions 1-5 (0.3-20 Hz) on top of {p}'s own tilt (articTilt_{p}.json; ridge "
                f"per sensor in ridge). For synth-batch.ts --shift-table, with --tilt-table articTilt_{p}.json.",
        "subject": p,
        "ridge": own_ridge[p],
        "articulators": CAND,
        "sensors": mm[p],
    }, open(out_p, "w", encoding="utf-8"), indent=1)
    print("wrote", out_p)
json.dump({
    "note": "accel/tools/gyrofit/fit_shift12.py: each participant's own extra movement of each site (results/gyrofit/"
            "articShift_<person>.json's sensors: mm per unit articulator from NEUTRAL along the head's x, y, z), fitted on "
            "top of that person's own tilt (ARTIC_TILT_PEOPLE) to their word trials of sessions 1-5, 0.3-20 Hz. "
            "docs/accel.md 14.8. Regenerate, never edit.",
    "articulators": CAND,
    "people": mm,
}, open(OUT_PEOPLE, "w", encoding="utf-8"), indent=1)
print("wrote", OUT_PEOPLE)
