"""How long the tilt's filter in time should be (docs/accel.md 14.8, after fit_temporal.py): each person's tilt as
the curves of the articulators (the one-layer KAN the synthesis uses) plus a straight filter per articulator,
  sum_k phi_k(a_k(t)) + sum_k sum_L w_kL a_k(t + L),   |L| <= M,
with the taps' longest lag M swept from 0 (the base) out, the shift straight, fitted as fit_shift_spline.py's joint
fit (tilt and shift together on 0.3-20 Hz, one ridge scaled to each block, chosen by leaving one of the person's
sessions 1-5 out), scored on sessions 6 and 7 in three bands with the null alike. The taps on two clocks:
  real   lags in the measured time: +-30, 60, 100, 150, 200, 250, 300, 400 ms
  synth  lags in the synthesis's time, stretched by the trial's k as its paths are (k: compare.py's stretch, median
         2.6): +-12, 24, 40, 60, 80, 100, 120, 160 ms, about the real ones / 2.6. A filter the synthesizer could run
         (it knows its own clock, not the speaker's)
each with and without env (one column more: 1 over the measured speech span, 0 outside: the posture held while
speaking, the same for every word), M chosen per cell by the same leave-one-session-out error, and each fitted
filter split into its even part (the same weight before and after: the movement spread in time) and its odd part
(opposite weights: the tilt following the articulators' speed), as the energy each gives the tilt (0.3-20 Hz, the
fitting sessions). fit_temporal.py's filters (+-60, 150 ms; +-60, 150, 250, 400 ms) are reproduced as checks.
The curves and the lags are taken of the raw articulators and then smoothed (12 Hz in synth time).
Reads fit_shift_spline.py's cache of the model readings.
-> <CACHE>/fit_kernel.csv (R^2), fit_kernel_parity.csv (the even and odd parts' energy)
    python fit_kernel.py"""
import os
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt

from paths import CACHE, TRIALS  # noqa: E402  (puts accel/tools on the path)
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
TAPS = {"real": (30, 60, 100, 150, 200, 250, 300, 400), "synth": (12, 24, 40, 60, 80, 100, 120, 160)}   # ms, each side
CLOCKS = list(TAPS)
NT = len(TAPS["real"])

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


_tri = pd.read_csv(TRIALS)
_tri = _tri[_tri.kind == "word"].drop_duplicates(["subject", "session", "number"]).set_index(["subject", "session", "number"])
_meta = np.load(os.path.join(CACHE, "meas.npz"), allow_pickle=True)["meta"]
span = np.array([[int(round(_tri.loc[(m[0], int(m[1]), int(m[2]))].meas_start_s * FS)),
                  int(round(_tri.loc[(m[0], int(m[1]), int(m[2]))].meas_end_s * FS))] for m in _meta[:N]])

train = sess <= 5
win = np.concatenate([np.arange(trial[i, 0], trial[i, 1]) + offs[i] for i in np.flatnonzero(train)])
spec = SB.make_basis(reg[win][:, ix].astype(float), QS)
NS = SB.features(np.zeros((1, K)), spec).shape[1]
STRAIGHT = SB.straight_columns(spec)
# the tilt's columns: curves | per clock, per tap (each side: -L then +L), the 12 articulators | env
LAGS = [(c, m, sg) for c in CLOCKS for m in range(NT) for sg in (-1, 1)]
O_ENV = NS + len(LAGS) * K
Ft, Fd = O_ENV + 1, K


def tap_cols(clock, m, sg):
    return NS + LAGS.index((clock, m, sg)) * K + np.arange(K)


def filt(clock, taps):
    return np.concatenate([tap_cols(clock, m, sg) for m in taps for sg in (-1, 1)]) if len(taps) else np.zeros(0, int)


T_SPL, T_ENV = np.arange(NS), np.array([O_ENV])
VARIANTS = {"linear": (STRAIGHT, None, 0), "base": (T_SPL, None, 0), "base+env": (np.r_[T_SPL, T_ENV], None, 0)}
for c in CLOCKS:                                  # name: (tilt columns, clock, taps each side)
    for n in range(1, NT + 1):
        VARIANTS[f"{c}{TAPS[c][n - 1]}"] = (np.r_[T_SPL, filt(c, range(n))], c, n)
        VARIANTS[f"{c}{TAPS[c][n - 1]}+env"] = (np.r_[T_SPL, filt(c, range(n)), T_ENV], c, n)
CHECKS = {"check_60_150": (np.r_[T_SPL, filt("real", [1, 3])], "real", None),            # fit_temporal.py: 27.96 %
          "check_60_150_250_400": (np.r_[T_SPL, filt("real", [1, 3, 5, 7])], "real", None)}  # 28.84 %
VARIANTS.update(CHECKS)
print(f"tilt columns {Ft} (curves {NS}, taps {TAPS} ms each side x 12 articulators, env); shift columns {Fd}; "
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
    cur = SB.features(A, spec)
    e = np.zeros((len(A), 1))
    e[span[i, 0]:span[i, 1]] = 1.0
    cols = [cur]
    for c, m, sg in LAGS:
        L = TAPS[c][m] / 1000 * FS * (kall[i] if c == "synth" else 1.0)
        cols.append(shifted(A, sg * int(round(L))))
    return np.concatenate(cols + [e], 1)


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


rows, par_rows = [], []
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
        for name, (tc, clock, n) in VARIANTS.items():
            it = tix(tc)
            err = []
            for rho in RHOS:
                e = 0.0
                for k in range(1, 6):
                    g, d = fit_joint(tr[k], it, rho)
                    e += sse(S[False, FIT_BAND, s, k], it, g, d)
                err.append(e)
            rho = RHOS[int(np.argmin(err))]
            for null in (False, True):
                g, d = fit_joint(T5[null], it, rho)
                for ts in (6, 7):
                    for b, band in enumerate(BANDS):
                        T = S[null, b, s, ts]
                        rows.append(dict(variant=name, clock=clock, taps=n, env=name.endswith("+env"), sensor=sn,
                                         subject=p, session=ts, band="%g-%g" % band, null=null, rho=rho, loso=min(err),
                                         model=1 - T["rr"] / T["yy"], r2=1 - sse(T, it, g, d) / T["yy"]))
                if null or not n:
                    continue
                # the filter's even and odd parts, as the tilt energy each gives (the curves' at lag 0 for scale)
                full = np.zeros(2 * Ft)
                full[it] = g
                ev, od, ce = np.zeros(2 * Ft), np.zeros(2 * Ft), np.zeros(2 * Ft)
                for m in range(n):
                    a_, b_ = tix(tap_cols(clock, m, -1)), tix(tap_cols(clock, m, 1))
                    w_e, w_o = (full[b_] + full[a_]) / 2, (full[b_] - full[a_]) / 2
                    ev[a_], ev[b_], od[a_], od[b_] = w_e, w_e, -w_o, w_o
                ce[tix(T_SPL)] = full[tix(T_SPL)]
                G5 = T5[False]["GG"]
                par_rows.append(dict(variant=name, clock=clock, taps=n, sensor=sn, subject=p,
                                     curve=ce @ G5 @ ce, even=ev @ G5 @ ev, odd=od @ G5 @ od,
                                     even_with_curve=(ce + ev) @ G5 @ (ce + ev)))
    del S
    print("fitted", p, flush=True)

D = pd.DataFrame(rows)
D.to_csv(os.path.join(CACHE, "fit_kernel.csv"), index=False)
P = pd.DataFrame(par_rows)
P.to_csv(os.path.join(CACHE, "fit_kernel_parity.csv"), index=False)

pd.set_option("display.width", 220)
order = list(VARIANTS)
for ts, nm in ((6, "session 6: new words"), (7, "session 7: the words of 1-5 again")):
    d = D[D.session == ts]
    tab = d.pivot_table(index="variant", columns=["band", "null"], values="r2", sort=False).loc[order] * 100
    w = d[d.band == "0.3-20"].pivot_table(index="variant", columns="null", values="r2").loc[order] * 100
    tab[("0.3-20", "R2-null")] = w[False] - w[True]
    base = d[(d.variant == "base") & ~d.null & (d.band == "0.3-20")].set_index(["sensor", "subject"]).r2
    tab[("0.3-20", "cells>base")] = [int((d[(d.variant == v) & ~d.null & (d.band == "0.3-20")]
                                          .set_index(["sensor", "subject"]).r2 > base).sum()) for v in order]
    print(f"\nR^2 (%), {nm}, mean of 25 person x sensor cells (null = another word's articulators); the shift straight")
    print(tab.round(2).to_string())
d = D[(D.session == 6) & ~D.null & (D.band == "0.3-20")]
print("\nmean leave-one-session-out error relative to base (%, lower is better):")
lo = d.groupby("variant").loso.mean()
print(((lo / lo["base"] - 1) * 100).loc[order].round(2).to_dict())
for c in CLOCKS:
    for env in (False, True):
        sub = d[(d.clock == c) & (d.env == env) & ~d.variant.isin(list(CHECKS))]
        sub = pd.concat([d[(d.variant == ("base+env" if env else "base"))].assign(taps=0), sub])
        best = sub.loc[sub.groupby(["sensor", "subject"]).loso.idxmin()]
        chosen = {0 if t == 0 else TAPS[c][int(t) - 1]: int(v) for t, v in best.taps.value_counts().sort_index().items()}
        r6 = best.r2.mean() * 100
        r7 = D[(D.session == 7) & ~D.null & (D.band == "0.3-20")].merge(best[["sensor", "subject", "variant"]],
                                                                       on=["sensor", "subject", "variant"]).r2.mean() * 100
        print(f"{c} clock{' +env' if env else ''}: longest tap chosen per cell (ms: cells) {chosen}; "
              f"R^2 with each cell's choice: session 6 {r6:.2f}, session 7 {r7:.2f} %")
print("ridge chosen (cells):", {v: d[d.variant == v].rho.value_counts().to_dict() for v in order if v[0] in "rs"})

P["odd_share"] = P.odd / (P.even + P.odd)
P["filter_vs_curve"] = (P.even + P.odd) / P.curve
print("\nthe filters' parts (median over 25 cells): odd share = odd / (even + odd) of the filter's own energy; "
      "filter / curve = the filter's energy over the lag-0 curves'")
print(P.groupby("variant")[["odd_share", "filter_vs_curve"]].median().loc[[v for v in order if v in set(P.variant)]]
      .round(3).to_string())
