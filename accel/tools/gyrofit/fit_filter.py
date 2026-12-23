"""The tilt's filter in the synthesis's time, for the synthesizer (docs/accel.md 14.8, after fit_kernel.py): each
person's tilt as the curves of the articulators (the one-layer KAN) plus a straight filter per articulator,
  sum_k phi_k(a_k(t)) + sum_k sum_L w_kL a_k(t + L),   L = +-12, 24, 40, 60, 80 (, 100, 120, 160) ms in synth time,
the lags stretched by the trial's k as its paths are, the shift straight, fitted as fit_shift_spline.py's joint fit
(tilt and shift together on 0.3-20 Hz, one ridge scaled to each block, chosen by leaving one of the person's sessions
1-5 out), scored on sessions 6 and 7 in three bands with the null alike. Two sets of articulators:
  12  fit_shift_spline.py's (jaw, lips, tongue, root, larynx)
  13  the engine's 17 but velum, epilarynx and ventricular (all 12 and lateral; dorsum is left out too: it is 0 in
      every word here)
each with no filter (the base, fit_shift_spline.py's for 12), +-80 and +-160 ms.
The curves and the lags are taken of the raw articulators and then smoothed (12 Hz in synth time).
Reads fit_shift_spline.py's cache of the model readings. Writes the tables of one variant (WRITE, default 13 synth80):
  <CACHE>/fit_filter.csv                     R^2 per variant, cell, session, band, null
  <results>/gyrofit/articFilter_<person>.json  that person's curves, filter and shift: synth-batch.ts --curve-table
  accel/src/articFilterPeople.generated.json  the five together, and values to check sensors.ts against
    python fit_filter.py   (WRITE="12 synth160" python fit_filter.py: another variant's tables)"""
import json
import os
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from paths import CACHE, TRIALS  # noqa: E402  (puts accel/tools on the path)
import compare as C  # noqa: E402
import spline_basis as SB  # noqa: E402

FS = 111.0
SMOOTH = 12.0
CAND12 = ["jaw", "lipAp", "lipProt", "lipWidth", "labiodental", "tbX", "tbY", "ttX", "ttY", "ttCurl", "root", "larynx"]
CAND = CAND12 + ["lateral"]
SETS = {"12": CAND12, "13": CAND}
SENS = ["S1", "S2", "S3", "S4", "S5"]
K = len(CAND)
BANDS = [(0.3, 2.0), (2.0, 20.0), (0.3, 20.0)]
FIT_BAND = 2
QS = np.linspace(0.05, 0.95, 7)
RHOS = [0.0, 1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0]
TAPS = (12, 24, 40, 60, 80, 100, 120, 160)        # ms each side, synth time
NT = len(TAPS)
FILTERS = {"base": 0, "synth80": 5, "synth160": 8}
WRITE = os.environ.get("WRITE", "13 synth80").split()

z = np.load(os.path.join(CACHE, "prep_artic.npz"), allow_pickle=True)
acc, reg, trial, subj, sess, content, lens = (z[k] for k in ("acc", "reg", "trial", "subj", "sess", "content", "lens"))
keys = list(z["keys"])
ix = [keys.index(k) for k in CAND]
N = len(lens)
offs = np.r_[0, np.cumsum(lens)]
people = sorted(set(subj))

MR = os.path.join(CACHE, "model_readings.npz")
if not os.path.exists(MR):
    raise SystemExit(f"no {MR}: run fit_shift_spline.py first (it caches the model readings)")
zm = np.load(MR)
Y_cat, Rall, kall, axes0 = zm["y"], zm["R"], zm["k"], zm["axes0"]
assert len(Y_cat) == offs[-1]
UP = np.array([0.0, 1.0, 0.0])
Msens = np.stack([np.cross(axes0[:, c], UP) for c in range(3)], 1)[:, :, [0, 2]]
V = np.einsum("isdc,scj->isdj", Rall, Msens) * 1000.0                  # [N, 5, 3, 2] mg per rad
U = np.einsum("isdj,sjc->isdc", Rall, axes0) * 1000.0 / C.G             # [N, 5, 3, 3] mg per m/s^2
PVV, PVU, PUU = (np.einsum("isdj,isdm->isjm", V, V), np.einsum("isdj,isdc->isjc", V, U), np.einsum("isdc,isde->isce", U, U))

train = sess <= 5
win = np.concatenate([np.arange(trial[i, 0], trial[i, 1]) + offs[i] for i in np.flatnonzero(train)])
spec = SB.make_basis(reg[win][:, ix].astype(float), QS)
NS = SB.features(np.zeros((1, K)), spec).shape[1]
STRAIGHT = SB.straight_columns(spec)
nterm = [max(0, len(xi) - 2) for xi, _ in spec]
print("knots per articulator:", {CAND[c]: len(xi) for c, (xi, _) in enumerate(spec)}, flush=True)
# the tilt's columns: the curves (per articulator, in CAND's order) | per tap (each side: -L then +L), the 13 articulators
LAGS = [(m, sg) for m in range(NT) for sg in (-1, 1)]
Ft, Fd = NS + len(LAGS) * K, K


def curve_cols(arts):
    return np.concatenate([STRAIGHT[CAND.index(a)] + np.arange(1 + nterm[CAND.index(a)]) for a in arts])


def tap_cols(m, sg, arts):
    return NS + LAGS.index((m, sg)) * K + np.array([CAND.index(a) for a in arts])


def filt(n, arts):
    return np.concatenate([tap_cols(m, sg, arts) for m in range(n) for sg in (-1, 1)]) if n else np.zeros(0, int)


VARIANTS = {f"{s} {f}": (np.r_[curve_cols(arts), filt(n, arts)], np.array([CAND.index(a) for a in arts]), n)
            for s, arts in SETS.items() for f, n in FILTERS.items()}   # name: (tilt columns, shift columns, taps each side)
print(f"tilt columns {Ft} (curves {NS}, taps {TAPS} ms each side x {K} articulators); shift columns {Fd}; "
      f"{len(VARIANTS)} variants", flush=True)

rng = np.random.default_rng(7)                    # fit_shift_spline.py's null partners
partner = np.empty(N, int)
for i in range(N):
    while True:
        j = int(rng.integers(N))
        if content[j] != content[i]:
            break
    partner[i] = j


def lowpass(x, hi):
    if hi >= 0.45 * FS:
        return x
    sos = butter(2, hi, btype="low", fs=FS, output="sos")
    n = int(2 * FS)
    flat = x.reshape(len(x), -1)
    padded = np.concatenate([np.repeat(flat[:1], n, 0), flat, np.repeat(flat[-1:], n, 0)])
    return sosfiltfilt(sos, padded, axis=0)[n:-n].reshape(x.shape)


def d2(x):
    return np.gradient(np.gradient(x, 1 / FS, axis=0), 1 / FS, axis=0)


def artics(i, null):
    """trial i's articulators on its clock; null: another word's speech window stretched onto this one's"""
    A = reg[offs[i]:offs[i + 1]][:, ix].astype(float)
    if not null:
        return A
    j = partner[i]
    l0, l1 = trial[i]
    Aj = reg[offs[j]:offs[j + 1]][:, ix][trial[j, 0]:trial[j, 1]].astype(float)
    w = np.stack([np.interp(np.linspace(0, 1, l1 - l0), np.linspace(0, 1, len(Aj)), Aj[:, c]) for c in range(K)], 1)
    return np.concatenate([np.repeat(w[:1], l0, 0), w, np.repeat(w[-1:], len(A) - l1, 0)])


def shifted(A, L):
    """A's value L samples later (L > 0) or earlier (L < 0), the ends held"""
    if L == 0:
        return A
    if L > 0:
        return np.concatenate([A[L:], np.repeat(A[-1:], L, 0)])
    return np.concatenate([np.repeat(A[:1], -L, 0), A[:L]])


def tilt_feats(A, i):
    cols = [SB.features(A, spec)]
    for m, sg in LAGS:
        cols.append(shifted(A, sg * int(round(TAPS[m] / 1000 * FS * kall[i]))))
    return np.concatenate(cols, 1)


def tix(cols):
    return (cols[:, None] * 2 + np.arange(2)).ravel()


def dix(cols):
    return (cols[:, None] * 3 + np.arange(3)).ravel()


def fit_joint(T, it, id_, rho):
    Att, Atd, Add = T["GG"][np.ix_(it, it)], T["GD"][np.ix_(it, id_)], T["DD"][np.ix_(id_, id_)]
    A = np.block([[Att + rho * np.trace(Att) / len(it) * np.eye(len(it)), Atd],
                  [Atd.T, Add + rho * np.trace(Add) / len(id_) * np.eye(len(id_))]])
    b = np.r_[T["bG"][it], T["bD"][id_]]
    th = np.linalg.lstsq(A, b, rcond=None)[0] if rho == 0 else np.linalg.solve(A, b)
    return th[:len(it)], th[len(it):]


def sse(T, it, g, id_, d):
    return (T["rr"] - 2 * g @ T["bG"][it] + g @ T["GG"][np.ix_(it, it)] @ g
            - 2 * d @ T["bD"][id_] + 2 * g @ T["GD"][np.ix_(it, id_)] @ d + d @ T["DD"][np.ix_(id_, id_)] @ d)


def add(a, b):
    return {k: a[k] + b[k] for k in a}


rows, coefs = [], {}
for p in people:
    S = {}                                        # (null, band, sensor, session): the normal equations
    for se in range(1, 8):
        idx = np.flatnonzero((subj == p) & (sess == se))
        bands = [FIT_BAND] if se <= 5 else list(range(len(BANDS)))
        for null in (False, True):
            n = len(idx)
            Gtt, Gtd, Gdd = (np.zeros((len(BANDS), n, Ft, Ft)), np.zeros((len(BANDS), n, Ft, Fd)),
                             np.zeros((len(BANDS), n, Fd, Fd)))
            bG, bD = np.zeros((len(BANDS), n, 5, Ft, 2)), np.zeros((len(BANDS), n, 5, Fd, 3))
            rr, yy = np.zeros((len(BANDS), n, 5)), np.zeros((len(BANDS), n, 5))
            for n_, i in enumerate(idx):
                l0, l1 = trial[i]
                A = artics(i, null)
                ft = lowpass(tilt_feats(A, i), SMOOTH / kall[i])
                fd = lowpass(A, SMOOTH / kall[i])
                a_raw = acc[offs[i]:offs[i + 1]].astype(float)
                y = Y_cat[offs[i]:offs[i + 1]].astype(float)
                for b in bands:
                    lo, hi = BANDS[b]
                    f = C.bandpass(ft, FS, lo, hi)[l0:l1]
                    fa = d2(C.bandpass(fd, FS, lo, hi))[l0:l1]
                    mb = C.bandpass(a_raw, FS, lo, hi)[l0:l1] * 1000.0
                    r = mb - C.bandpass(y, FS, lo, hi)[l0:l1] * 1000.0
                    Gtt[b, n_], Gtd[b, n_], Gdd[b, n_] = f.T @ f, f.T @ fa, fa.T @ fa
                    bG[b, n_] = np.einsum("tk,tsd,sdj->skj", f, r, V[i])
                    bD[b, n_] = np.einsum("tk,tsd,sdc->skc", fa, r, U[i])
                    rr[b, n_], yy[b, n_] = (r ** 2).sum((0, 2)), (mb ** 2).sum((0, 2))
            for b in bands:
                for s in range(5):
                    S[null, b, s, se] = dict(
                        GG=np.einsum("ikl,ijm->kjlm", Gtt[b], PVV[idx, s]).reshape(2 * Ft, 2 * Ft),
                        GD=np.einsum("ikl,ijc->kjlc", Gtd[b], PVU[idx, s]).reshape(2 * Ft, 3 * Fd),
                        DD=np.einsum("ikl,ice->kcle", Gdd[b], PUU[idx, s]).reshape(3 * Fd, 3 * Fd),
                        bG=bG[b, :, s].sum(0).reshape(-1), bD=bD[b, :, s].sum(0).reshape(-1),
                        rr=rr[b, :, s].sum(), yy=yy[b, :, s].sum())
    print("sums", p, flush=True)

    def total(null, b, s, ses):
        out = None
        for se in ses:
            e = S[null, b, s, se]
            out = dict(e) if out is None else add(out, e)
        return out

    for s, sn in enumerate(SENS):
        tr = {k: total(False, FIT_BAND, s, [j for j in range(1, 6) if j != k]) for k in range(1, 6)}
        T5 = {null: total(null, FIT_BAND, s, range(1, 6)) for null in (False, True)}
        for name, (tc, dc, n) in VARIANTS.items():
            it, id_ = tix(tc), dix(dc)
            err = []
            for rho in RHOS:
                e = 0.0
                for k in range(1, 6):
                    g, d = fit_joint(tr[k], it, id_, rho)
                    e += sse(S[False, FIT_BAND, s, k], it, g, id_, d)
                err.append(e)
            rho = RHOS[int(np.argmin(err))]
            for null in (False, True):
                g, d = fit_joint(T5[null], it, id_, rho)
                if not null:
                    coefs[p, sn, name] = (g, d, rho)
                for ts in (6, 7):
                    for b, band in enumerate(BANDS):
                        T = S[null, b, s, ts]
                        rows.append(dict(variant=name, artics=name.split()[0], filter=name.split()[1], taps=n, sensor=sn,
                                         subject=p, session=ts, band="%g-%g" % band, null=null, rho=rho, loso=min(err),
                                         model=1 - T["rr"] / T["yy"], r2=1 - sse(T, it, g, id_, d) / T["yy"]))
    del S
    print("fitted", p, flush=True)

D = pd.DataFrame(rows)
D.to_csv(os.path.join(CACHE, "fit_filter.csv"), index=False)

pd.set_option("display.width", 220)
order = list(VARIANTS)
for ts, nm in ((6, "session 6: new words"), (7, "session 7: the words of 1-5 again")):
    d = D[D.session == ts]
    tab = d.pivot_table(index="variant", columns=["band", "null"], values="r2", sort=False).loc[order] * 100
    w = d[d.band == "0.3-20"].pivot_table(index="variant", columns="null", values="r2").loc[order] * 100
    tab[("0.3-20", "R2-null")] = w[False] - w[True]
    cell = lambda v: d[(d.variant == v) & ~d.null & (d.band == "0.3-20")].set_index(["sensor", "subject"]).r2
    tab[("0.3-20", "cells>12 base")] = [int((cell(v) > cell("12 base")).sum()) for v in order]
    tab[("0.3-20", "cells>12 same")] = [int((cell(v) > cell("12 " + v.split()[1])).sum()) for v in order]
    print(f"\nR^2 (%), {nm}, mean of 25 person x sensor cells (null = another word's articulators); the shift straight")
    print(tab.round(2).to_string())
d = D[(D.session == 6) & ~D.null & (D.band == "0.3-20")]
lo = d.groupby("variant").loso.mean()
print("\nmean leave-one-session-out error relative to 12 base (%, lower is better):",
      ((lo / lo["12 base"] - 1) * 100).loc[order].round(2).to_dict())
print("ridge chosen (cells):", {v: d[d.variant == v].rho.value_counts().to_dict() for v in order})

# ---------------------------------------------------------------- the tables of WRITE's variant
wa, wf = WRITE
name = f"{wa} {wf}"
arts, n = SETS[wa], FILTERS[wf]
tc, dc, _ = VARIANTS[name]
lags_ms = [sg * TAPS[m] for m in range(n) for sg in (-1, 1)]
KNOTS = {a: [float(v) for v in spec[CAND.index(a)][0]] if nterm[CAND.index(a)] else [] for a in arts}
SCALES = {a: [float(v) for v in spec[CAND.index(a)][1]] if nterm[CAND.index(a)] else [] for a in arts}
ridge, tilt_tab, filt_tab, shift_tab = {}, {}, {}, {}
for p in people:
    ridge[p], tilt_tab[p], filt_tab[p], shift_tab[p] = {}, {}, {}, {}
    for sn in SENS:
        g, d, rho = coefs[p, sn, name]
        ridge[p][sn] = float(rho)
        full = np.zeros((Ft, 2))
        full[tc] = g.reshape(-1, 2)
        dd = d.reshape(-1, 3)
        tilt_tab[p][sn] = {ax: {a: [float(np.degrees(v)) for v in full[STRAIGHT[CAND.index(a)]:STRAIGHT[CAND.index(a)] + 1 +
                                                                      nterm[CAND.index(a)], j]] for a in arts}
                           for j, ax in enumerate("xz")}
        filt_tab[p][sn] = {ax: {a: [float(np.degrees(full[tap_cols(m, sg, [a])[0], j])) for m in range(n) for sg in (-1, 1)]
                                for a in arts} for j, ax in enumerate("xz")}
        shift_tab[p][sn] = {ax: {a: float(1000 * dd[c, j]) for c, a in enumerate(arts)} for j, ax in enumerate("xyz")}


def curve_deg(coef_ax, A):
    """the tilt (degrees) about one axis at articulations A [n, len(arts)], as sensors.ts curveTilt computes it"""
    v = np.zeros(len(A))
    for c, a in enumerate(arts):
        co = np.array(coef_ax[a])
        v += co[0] * A[:, c]
        if nterm[CAND.index(a)]:
            v += SB.ns_terms(A[:, c], np.array(KNOTS[a])) @ (co[1:] * np.array(SCALES[a]))
    return v


sel = [CAND.index(a) for a in arts]
pts = reg[win][:, ix][:, sel].astype(float)[[0, 9000, 33000, 77000, 150000]]
check = {"subject": people[0], "articulations": [{a: float(v) for a, v in zip(arts, r)} for r in pts[1:]],
         "reference": {a: float(v) for a, v in zip(arts, pts[0])},
         "sensors": {sn: {ax: [float(v) for v in curve_deg(tilt_tab[people[0]][sn][ax], pts[1:]) -
                               curve_deg(tilt_tab[people[0]][sn][ax], pts[:1])] for ax in "xz"} for sn in ("S1", "S4")}}
filt_note = (f"filter: per sensor, about x and z, per articulator, degrees per unit articulator from NEUTRAL at each lag of "
             f"lagsMs (synth time: the articulator's value that many ms later; the fitted lags were stretched by each trial's "
             f"measured/synth length), added to the curves' tilt before the paths are smoothed")
SRC = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "src"))
for p in people:
    out_p = os.path.join(CACHE, f"articFilter_{p}.json")
    json.dump({
        "note": f"accel/tools/gyrofit/fit_filter.py ({name}): {p}'s own board tilt as a curve of each articulator (a one-layer "
                f"KAN) plus a straight filter in the synthesis's time, and the extra movement of the sites fitted with them, "
                f"jointly on {p}'s word trials of sessions 1-5 at 0.3-20 Hz (ridge per sensor in ridge). tilt: per sensor, "
                f"about the head's forward axis x and lateral axis z, per articulator [degrees per unit, then degrees per "
                f"scaled curved term]: phi(a) = c0 a + sum_m c_m scale_m N_m(a), N_m the natural cubic spline's curved terms "
                f"on knots (none: straight), taken from NEUTRAL. {filt_note}. shift: mm per unit articulator from NEUTRAL "
                f"along the head's x, y, z. For synth-batch.ts --curve-table. docs/accel.md 14.8.",
        "subject": p,
        "variant": name,
        "ridge": ridge[p],
        "articulators": arts,
        "knots": KNOTS,
        "scales": SCALES,
        "tilt": tilt_tab[p],
        "filter": {"lagsMs": lags_ms, "tilt": filt_tab[p]},
        "shift": shift_tab[p],
    }, open(out_p, "w", encoding="utf-8"), indent=1)
    print("wrote", out_p)
out = os.path.join(SRC, "articFilterPeople.generated.json")
json.dump({
    "note": f"accel/tools/gyrofit/fit_filter.py ({name}): each participant's curved board tilt, its filter in the synthesis's "
            f"time and the movement of the sites fitted with them (results/gyrofit/articFilter_<person>.json's tilt, filter "
            f"and shift; the knots, scales and lags are everyone's), and check: one person's curves' tilt (degrees) at a "
            f"few articulations from a reference, as fitted, for accel.test.ts. docs/accel.md 14.8. Regenerate, never edit.",
    "variant": name,
    "articulators": arts,
    "knots": KNOTS,
    "scales": SCALES,
    "lagsMs": lags_ms,
    "people": {p: {"tilt": tilt_tab[p], "filter": filt_tab[p], "shift": shift_tab[p]} for p in people},
    "check": check,
}, open(out, "w", encoding="utf-8"), indent=1)
print("wrote", out)
