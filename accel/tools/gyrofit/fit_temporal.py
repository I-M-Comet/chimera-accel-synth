"""The tilt through a filter in time (docs/accel.md 14.8, after fit_context.py): each person's tilt from the
articulators' sequence rather than each frame's values, with the shift straight (its time context overfits).
Fitted as fit_shift_spline.py's joint fit (tilt and shift together on 0.3-20 Hz, one ridge scaled to each block,
chosen by leaving one of the person's sessions 1-5 out), scored on sessions 6 and 7 in three bands as R^2 against
the measured energy, with the null (another word's articulators) fitted and scored alike. The tilt is
  base        sum_k phi_k(a_k(t)): the one-layer KAN the synthesis uses (articCurve_<person>.json)
  lags        + a straight filter per articulator: sum_k sum_L w_kL a_k(t + L), L = +-60, +-150 ms (fit_context.py's
              lags_tilt; a depthwise 1-D convolution without activation)
  lags_wide   the same filter to +-400 ms (L = +-60, +-150, +-250, +-400)
  pairs_lags  lags + the articulators' pairwise products (66)
  kan_lags    the curves filtered instead: sum_k sum_L w_kL phi_k(a_k(t + L)), L = 0, +-60, +-150 (a temporal KAN)
  kan_lags_pairs  kan_lags + the pairwise products
and, to see which way the time runs, the whole curved tilt moved: phi(a(t + tau)), tau = -300 ... +300 ms (tau > 0:
the tilt follows the articulators' later values, i.e. the measured tilt moves before the engine's articulators),
tau chosen per cell by the same leave-one-session-out error. For the filters, the share of the fitted tilt's
energy (0.3-20 Hz, the fitting sessions) carried by each lag.
The curves, products and lags are taken of the raw articulators and then smoothed (12 Hz in synth time), as the
synthesis smooths. Reads fit_shift_spline.py's cache of the model readings.
-> <CACHE>/fit_temporal.csv (R^2), fit_temporal_tau.csv (the time scan), fit_temporal_lag.csv (energy by lag)
    python fit_temporal.py"""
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
smp = lambda ms: int(round(ms / 1000 * FS))  # noqa: E731
RAW_MS = (-400, -250, -150, -60, 60, 150, 250, 400)       # the straight filter's lags
CURVE_MS = (-150, -60, 60, 150)                           # the curves' lags (and 0: the base)
TAU_MS = (-300, -200, -150, -100, -60, -30, 0, 30, 60, 100, 150, 200, 300)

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
NP_ = len(PAIRS)
# the tilt's columns: curves | pairs | straight lags (per lag, the 12 articulators) | the curves' lags (per lag, NS)
O_PAIRS, O_RAW = NS, NS + NP_
O_CUR = O_RAW + K * len(RAW_MS)
Ft, Fd = O_CUR + NS * len(CURVE_MS), K


def raw_cols(ms_list):
    return np.concatenate([O_RAW + RAW_MS.index(ms) * K + np.arange(K) for ms in ms_list])


def cur_cols(ms_list):
    return np.concatenate([O_CUR + CURVE_MS.index(ms) * NS + np.arange(NS) for ms in ms_list])


T_SPL, T_PAIRS = np.arange(NS), O_PAIRS + np.arange(NP_)
VARIANTS = {                                      # name: the tilt's columns (the shift: the 12 straight)
    "linear": STRAIGHT,
    "base": T_SPL,
    "lags": np.r_[T_SPL, raw_cols((-150, -60, 60, 150))],
    "lags_wide": np.r_[T_SPL, raw_cols(RAW_MS)],
    "pairs_lags": np.r_[T_SPL, T_PAIRS, raw_cols((-150, -60, 60, 150))],
    "kan_lags": np.r_[T_SPL, cur_cols(CURVE_MS)],
    "kan_lags_pairs": np.r_[T_SPL, T_PAIRS, cur_cols(CURVE_MS)],
}
PAIRS_ROW = 9999                                 # fit_temporal_lag.csv's lag for the pairwise products
LAG_OF = np.full(Ft, np.nan)                      # each tilt column's lag (ms): the curves 0, the pairs nan
LAG_OF[:NS] = 0
for m, ms in enumerate(RAW_MS):
    LAG_OF[O_RAW + m * K:O_RAW + (m + 1) * K] = ms
for m, ms in enumerate(CURVE_MS):
    LAG_OF[O_CUR + m * NS:O_CUR + (m + 1) * NS] = ms
print(f"tilt columns {Ft} (curves {NS}, pairs {NP_}, straight lags {RAW_MS} ms, curve lags {CURVE_MS} ms); "
      f"shift columns {Fd}; time scan {TAU_MS} ms", flush=True)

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


def tilt_feats(A):
    cur = SB.features(A, spec)
    Z = (A - MU) / np.sqrt(SD)                    # a pair's column spreads as sqrt(sd_j sd_k), like its articulators
    return np.concatenate([cur, np.stack([Z[:, j] * Z[:, k] for j, k in PAIRS], 1)]
                          + [shifted(A, smp(ms)) for ms in RAW_MS] + [shifted(cur, smp(ms)) for ms in CURVE_MS], 1)


def tix(cols):
    return (cols[:, None] * 2 + np.arange(2)).ravel()


def dix(cols):
    return (cols[:, None] * 3 + np.arange(3)).ravel()


def fit_joint(T, it, rho):
    Att, Atd, Add = T["GG"][np.ix_(it, it)], T["GD"][it], T["DD"]
    A = np.block([[Att + rho * np.trace(Att) / len(it) * np.eye(len(it)), Atd],
                  [Atd.T, Add + rho * np.trace(Add) / len(Add) * np.eye(len(Add))]])
    b = np.r_[T["bG"][it], T["bD"]]
    th = np.linalg.lstsq(A, b, rcond=None)[0] if rho == 0 else np.linalg.solve(A, b)
    return th[:len(it)], th[len(it):]


def sse(T, it, g, d):
    return (T["rr"] - 2 * g @ T["bG"][it] + g @ T["GG"][np.ix_(it, it)] @ g
            - 2 * d @ T["bD"] + 2 * g @ T["GD"][it] @ d + d @ T["DD"] @ d)


def add(a, b):
    return {k: a[k] + b[k] for k in a}


rows, tau_rows, lag_rows = [], [], []
for p in people:
    S, ST = {}, {}                                # (null, band, sensor, session): the normal equations; ST: per tau
    for se in range(1, 8):
        idx = np.flatnonzero((subj == p) & (sess == se))
        bands = [FIT_BAND] if se <= 5 else list(range(len(BANDS)))
        for null in (False, True):
            n = len(idx)
            Gtt, Gtd, Gdd = (np.zeros((len(BANDS), n, Ft, Ft)), np.zeros((len(BANDS), n, Ft, Fd)),
                             np.zeros((len(BANDS), n, Fd, Fd)))
            bG, bD = np.zeros((len(BANDS), n, 5, Ft, 2)), np.zeros((len(BANDS), n, 5, Fd, 3))
            rr, yy = np.zeros((len(BANDS), n, 5)), np.zeros((len(BANDS), n, 5))
            Htt = np.zeros((len(TAU_MS), len(BANDS), n, NS, NS))
            Htd = np.zeros((len(TAU_MS), len(BANDS), n, NS, Fd))
            hG = np.zeros((len(TAU_MS), len(BANDS), n, 5, NS, 2))
            for n_, i in enumerate(idx):
                l0, l1 = trial[i]
                A = artics(i, null)
                ft = lowpass(tilt_feats(A), SMOOTH / kall[i])
                fd = lowpass(A, SMOOTH / kall[i])
                a_raw = acc[offs[i]:offs[i + 1]].astype(float)
                y = Y_cat[offs[i]:offs[i + 1]].astype(float)
                for b in bands:
                    lo, hi = BANDS[b]
                    fbt = C.bandpass(ft, FS, lo, hi)
                    f = fbt[l0:l1]
                    fa = d2(C.bandpass(fd, FS, lo, hi))[l0:l1]
                    mb = C.bandpass(a_raw, FS, lo, hi)[l0:l1] * 1000.0
                    r = mb - C.bandpass(y, FS, lo, hi)[l0:l1] * 1000.0
                    Gtt[b, n_], Gtd[b, n_], Gdd[b, n_] = f.T @ f, f.T @ fa, fa.T @ fa
                    bG[b, n_] = np.einsum("tk,tsd,sdj->skj", f, r, V[i])
                    bD[b, n_] = np.einsum("tk,tsd,sdc->skc", fa, r, U[i])
                    rr[b, n_], yy[b, n_] = (r ** 2).sum((0, 2)), (mb ** 2).sum((0, 2))
                    for q, ms in enumerate(TAU_MS):       # the curves moved in time (after the filters: they commute)
                        h = shifted(fbt[:, :NS], smp(ms))[l0:l1]
                        Htt[q, b, n_], Htd[q, b, n_] = h.T @ h, h.T @ fa
                        hG[q, b, n_] = np.einsum("tk,tsd,sdj->skj", h, r, V[i])
            for b in bands:
                for s in range(5):
                    S[null, b, s, se] = dict(
                        GG=np.einsum("ikl,ijm->kjlm", Gtt[b], PVV[idx, s]).reshape(2 * Ft, 2 * Ft),
                        GD=np.einsum("ikl,ijc->kjlc", Gtd[b], PVU[idx, s]).reshape(2 * Ft, 3 * Fd),
                        DD=np.einsum("ikl,ice->kcle", Gdd[b], PUU[idx, s]).reshape(3 * Fd, 3 * Fd),
                        bG=bG[b, :, s].sum(0).reshape(-1), bD=bD[b, :, s].sum(0).reshape(-1),
                        rr=rr[b, :, s].sum(), yy=yy[b, :, s].sum())
                    for q in range(len(TAU_MS)):
                        ST[null, b, s, se, q] = dict(
                            GG=np.einsum("ikl,ijm->kjlm", Htt[q, b], PVV[idx, s]).reshape(2 * NS, 2 * NS),
                            GD=np.einsum("ikl,ijc->kjlc", Htd[q, b], PVU[idx, s]).reshape(2 * NS, 3 * Fd),
                            DD=S[null, b, s, se]["DD"], bG=hG[q, b, :, s].sum(0).reshape(-1), bD=S[null, b, s, se]["bD"],
                            rr=S[null, b, s, se]["rr"], yy=S[null, b, s, se]["yy"])
    print("sums", p, flush=True)

    def total(D_, key, ses):
        out = None
        for se in ses:
            e = D_[key(se)]
            out = dict(e) if out is None else add(out, e)
        return out

    def run(D_, key, it, tags, out):
        """choose the ridge by leaving one fitting session out, fit sessions 1-5 (and the null alike), score 6, 7"""
        tr = {k: total(D_, lambda se: key(False, FIT_BAND, se), [j for j in range(1, 6) if j != k]) for k in range(1, 6)}
        err = []
        for rho in RHOS:
            e = 0.0
            for k in range(1, 6):
                g, d = fit_joint(tr[k], it, rho)
                e += sse(D_[key(False, FIT_BAND, k)], it, g, d)
            err.append(e)
        rho = RHOS[int(np.argmin(err))]
        fits = {}
        for null in (False, True):
            T5 = total(D_, lambda se: key(null, FIT_BAND, se), range(1, 6))
            g, d = fit_joint(T5, it, rho)
            fits[null] = (g, T5)
            for ts in (6, 7):
                for b, band in enumerate(BANDS):
                    T = D_[key(null, b, ts)]
                    out.append(dict(**tags, session=ts, band="%g-%g" % band, null=null, rho=rho, loso=min(err),
                                    model=1 - T["rr"] / T["yy"], r2=1 - sse(T, it, g, d) / T["yy"]))
        return fits

    for s, sn in enumerate(SENS):
        for name, tc in VARIANTS.items():
            it = tix(tc)
            fits = run(S, lambda null, b, se: (null, b, s, se), it, dict(variant=name, sensor=sn, subject=p), rows)
            g, T5 = fits[False]
            lag = LAG_OF[tc]
            for ms in sorted({x for x in lag if not np.isnan(x)}):
                c = tix(tc[lag == ms])
                pos = np.flatnonzero(np.isin(it, c))
                lag_rows.append(dict(variant=name, sensor=sn, subject=p, lag_ms=ms,
                                     energy=g[pos] @ T5["GG"][np.ix_(c, c)] @ g[pos]))
            if "pairs" in name:
                c = tix(tc[np.isnan(lag)])
                pos = np.flatnonzero(np.isin(it, c))
                lag_rows.append(dict(variant=name, sensor=sn, subject=p, lag_ms=PAIRS_ROW,
                                     energy=g[pos] @ T5["GG"][np.ix_(c, c)] @ g[pos]))
        for q, ms in enumerate(TAU_MS):
            run(ST, lambda null, b, se: (null, b, s, se, q), np.arange(2 * NS),
                dict(variant="tau", tau_ms=ms, sensor=sn, subject=p), tau_rows)
    del S, ST
    print("fitted", p, flush=True)

D = pd.DataFrame(rows)
D.to_csv(os.path.join(CACHE, "fit_temporal.csv"), index=False)
DT = pd.DataFrame(tau_rows)
DT.to_csv(os.path.join(CACHE, "fit_temporal_tau.csv"), index=False)
DL = pd.DataFrame(lag_rows)
DL.to_csv(os.path.join(CACHE, "fit_temporal_lag.csv"), index=False)

pd.set_option("display.width", 220)
order = list(VARIANTS)
for ts, nm in ((6, "session 6: new words"), (7, "session 7: the words of 1-5 again")):
    d = D[D.session == ts]
    tab = d.pivot_table(index="variant", columns=["band", "null"], values="r2", sort=False).loc[order] * 100
    print(f"\nR^2 (%), {nm}, mean of 25 person x sensor cells (null = another word's articulators); the shift straight")
    print(tab.round(2).to_string())
    w = d[d.band == "0.3-20"].pivot_table(index="variant", columns="null", values="r2").loc[order] * 100
    print("0.3-20 Hz, R^2 - null:", (w[False] - w[True]).round(2).to_dict())
    pick = lambda v, band: d[(d.variant == v) & ~d.null & (d.band == band)].set_index(["sensor", "subject"]).r2  # noqa: E731
    for band in ("0.3-20", "2-20"):
        print(f"  {band} Hz, cells above base:", {v: int((pick(v, band) > pick("base", band)).sum()) for v in order if v != "base"})
d = D[(D.session == 6) & ~D.null & (D.band == "0.3-20")]
print("\nsession 6, 0.3-20 Hz, by sensor")
print((d.pivot_table(index="sensor", columns="variant", values="r2")[order] * 100).round(1).to_string())
print("by person")
print((d.pivot_table(index="subject", columns="variant", values="r2")[order] * 100).round(1).to_string())
print("ridge chosen (cells):", {v: d[d.variant == v].rho.value_counts().to_dict() for v in order})

print("\nthe curved tilt moved by tau (ms; > 0: from the articulators' later values), mean of 25 cells")
for ts in (6, 7):
    t = DT[(DT.session == ts) & ~DT.null].pivot_table(index="tau_ms", columns="band", values="r2") * 100
    print(f"session {ts}:")
    print(t.round(2).to_string())
best = DT[(DT.session == 6) & ~DT.null & (DT.band == "0.3-20")]
best = best.loc[best.groupby(["sensor", "subject"]).loso.idxmin()]
print("tau chosen by leaving a fitting session out (cells):", best.tau_ms.value_counts().sort_index().to_dict())
print("by sensor:", best.groupby("sensor").tau_ms.apply(list).to_dict())
print("by person:", best.groupby("subject").tau_ms.apply(list).to_dict())
for ts in (6, 7):
    b = DT[(DT.session == ts) & ~DT.null & (DT.band == "0.3-20")].merge(best[["sensor", "subject", "tau_ms"]],
                                                                        on=["sensor", "subject", "tau_ms"])
    print(f"session {ts}, 0.3-20 Hz with each cell's tau: {b.r2.mean() * 100:.2f} %")

print(f"\nshare of the fitted tilt's energy by lag (ms; {PAIRS_ROW}: the pairwise products; median over 25 cells, %; "
      "each lag's own part, the cross terms between lags left out)")
DL["share"] = DL.energy / DL.groupby(["variant", "sensor", "subject"]).energy.transform("sum")
print((DL.pivot_table(index="lag_ms", columns="variant", values="share", aggfunc="median", dropna=False) * 100)
      .round(1).to_string())
