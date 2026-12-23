"""Two checks before stacking layers on the tilt and the shift (docs/accel.md 14.8): does fit_shift_spline.py's
joint fit (each person's tilt as a one-layer KAN of the 12 articulators, the shift straight, both on 0.3-20 Hz,
what the synthesis uses: articCurve_<person>.json) gain from
  pairs  the articulators' pairwise products in the tilt (66 terms): the interactions a second KAN layer could
         make, to second order;
  lags   time context: each articulator's value 60 and 150 ms before and after (straight, 48 terms) in the tilt,
         the shift or both: a short filter per articulator, what a timing or shape mismatch would need?
Fitted as fit_shift_spline.py's joint fit (one ridge scaled to each block, chosen by leaving one of the person's
sessions 1-5 out), with the curves, products and lags taken of the raw articulators and then smoothed (12 Hz in
synth time), and scored the same way: sessions 6 (new words) and 7, three bands, R^2 against the measured energy,
with the null (another word's articulators, stretched to the trial's speech window) fitted and scored alike.
"linear" (both straight) and "base" (the shipped fit) reproduce fit_shift_spline.csv's joint rows.
Reads fit_shift_spline.py's cache of the model readings (run that first).
-> <CACHE>/fit_context.csv
    python fit_context.py"""
import os
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from paths import CACHE  # noqa: E402  (puts accel/tools on the path)
import compare as C  # noqa: E402
import spline_basis as SB  # noqa: E402

FS = 111.0
SMOOTH = 12.0
CAND = ["jaw", "lipAp", "lipProt", "lipWidth", "labiodental", "tbX", "tbY", "ttX", "ttY", "ttCurl", "root", "larynx"]
SENS = ["S1", "S2", "S3", "S4", "S5"]
K = len(CAND)
BANDS = [(0.3, 2.0), (2.0, 20.0), (0.3, 20.0)]
FIT_BAND = 2
QS = np.linspace(0.05, 0.95, 7)
RHOS = [0.0, 1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0]
LAGS_MS = (-150, -60, 60, 150)
LAGS = [int(round(ms / 1000 * FS)) for ms in LAGS_MS]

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
A_train = reg[win][:, ix].astype(float)
spec = SB.make_basis(A_train, QS)
NS = SB.features(np.zeros((1, K)), spec).shape[1]
STRAIGHT = SB.straight_columns(spec)
MU, SD = A_train.mean(0), np.maximum(A_train.std(0), 1e-9)
PAIRS = [(j, k) for j in range(K) for k in range(j + 1, K)]
NP_, NL = len(PAIRS), K * len(LAGS)
Ft, Fd = NS + NP_ + NL, K + NL                    # the tilt's columns: curves | pairs | lags; the shift's: straight | lags

T_LIN, T_SPL = STRAIGHT, np.arange(NS)
T_PAIRS, T_LAGS = NS + np.arange(NP_), NS + NP_ + np.arange(NL)
D_LIN, D_LAGS = np.arange(K), K + np.arange(NL)
VARIANTS = {                                      # name: (tilt columns, shift columns)
    "linear": (T_LIN, D_LIN),
    "base": (T_SPL, D_LIN),
    "pairs": (np.r_[T_SPL, T_PAIRS], D_LIN),
    "lags_tilt": (np.r_[T_SPL, T_LAGS], D_LIN),
    "lags_shift": (T_SPL, np.r_[D_LIN, D_LAGS]),
    "lags_both": (np.r_[T_SPL, T_LAGS], np.r_[D_LIN, D_LAGS]),
    "pairs_lags": (np.r_[T_SPL, T_PAIRS, T_LAGS], np.r_[D_LIN, D_LAGS]),
}
print(f"tilt columns {Ft} (curves {NS}, pairs {NP_}, lags {NL}: {LAGS_MS} ms = {LAGS} samples); shift columns {Fd}",
      flush=True)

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
    if L > 0:
        return np.concatenate([A[L:], np.repeat(A[-1:], L, 0)])
    return np.concatenate([np.repeat(A[:1], -L, 0), A[:L]])


def lags(A):
    return np.concatenate([shifted(A, L) for L in LAGS], 1)


def tilt_feats(A):
    Z = (A - MU) / np.sqrt(SD)                    # a pair's column spreads as sqrt(sd_j sd_k), like its articulators
    return np.concatenate([SB.features(A, spec), np.stack([Z[:, j] * Z[:, k] for j, k in PAIRS], 1), lags(A)], 1)


def shift_feats(A):
    return np.concatenate([A, lags(A)], 1)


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


rows = []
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
                ft = lowpass(tilt_feats(A), SMOOTH / kall[i])
                fd = lowpass(shift_feats(A), SMOOTH / kall[i])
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
            out = dict(e) if out is None else {k: out[k] + e[k] for k in out}
        return out

    for s, sn in enumerate(SENS):
        for name, (tc, dc) in VARIANTS.items():
            it, id_ = tix(tc), dix(dc)
            err = []
            for rho in RHOS:
                e = 0.0
                for k in range(1, 6):
                    g, d = fit_joint(total(False, FIT_BAND, s, [j for j in range(1, 6) if j != k]), it, id_, rho)
                    e += sse(total(False, FIT_BAND, s, [k]), it, g, id_, d)
                err.append(e)
            rho = RHOS[int(np.argmin(err))]
            for null in (False, True):
                g, d = fit_joint(total(null, FIT_BAND, s, range(1, 6)), it, id_, rho)
                for ts in (6, 7):
                    for b, band in enumerate(BANDS):
                        T = total(null, b, s, [ts])
                        rows.append(dict(variant=name, sensor=sn, subject=p, session=ts, band="%g-%g" % band, null=null,
                                         rho=rho, model=1 - T["rr"] / T["yy"], r2=1 - sse(T, it, g, id_, d) / T["yy"]))
    print("fitted", p, flush=True)

D = pd.DataFrame(rows)
D.to_csv(os.path.join(CACHE, "fit_context.csv"), index=False)
pd.set_option("display.width", 220)
order = list(VARIANTS)
for ts, nm in ((6, "session 6: new words"), (7, "session 7: the words of 1-5 again")):
    d = D[D.session == ts]
    tab = d.pivot_table(index="variant", columns=["band", "null"], values="r2", sort=False).loc[order] * 100
    print(f"\nR^2 (%), {nm}, mean of 25 person x sensor cells (null = another word's articulators)")
    print(tab.round(2).to_string())
    w = d[d.band == "0.3-20"].pivot_table(index="variant", columns="null", values="r2").loc[order] * 100
    print("0.3-20 Hz, R^2 - null:", (w[False] - w[True]).round(2).to_dict())
    pick = lambda v, band: d[(d.variant == v) & ~d.null & (d.band == band)].set_index(["sensor", "subject"]).r2  # noqa: E731
    for band in ("0.3-20", "2-20"):
        print(f"  {band} Hz, cells above base:",
              {v: int((pick(v, band) > pick("base", band)).sum()) for v in order if v != "base"})
d = D[(D.session == 6) & ~D.null]
print("\nsession 6, by sensor, 0.3-20 Hz")
print((d[d.band == "0.3-20"].pivot_table(index="sensor", columns="variant", values="r2")[order] * 100).round(1).to_string())
print("session 6, by sensor, 2-20 Hz")
print((d[d.band == "2-20"].pivot_table(index="sensor", columns="variant", values="r2")[order] * 100).round(1).to_string())
print("ridge chosen (cells):", {v: d[(d.variant == v) & (d.band == "0.3-20")].rho.value_counts().to_dict() for v in order})
