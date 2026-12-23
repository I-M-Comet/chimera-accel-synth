"""The tilt's filter in time as a high-pass with two numbers (docs/accel.md 14.8, after fit_kernel.py, whose fitted
filters are even and oppose their centre: the tilt follows the articulators' departure from their surroundings):
  tilt = phi(a) - alpha * LP_sigma(phi(a))
with phi the curves of the articulators (the one-layer KAN the synthesis uses: the same 46 coefficients per axis)
and LP_sigma a smoothing in the synthesis's time (sigma stretched by the trial's k, as its paths are), of two kinds:
  gauss   symmetric, a Gaussian of standard deviation sigma (the fitted filters' shape)
  causal  one-sided, an exponential of time constant sigma over the past only (a posture held fades back: what a
          synthesizer running in real time could do)
alpha in {0.25, 0.5, 0.75, 1} (1: a plain high-pass) and sigma in {20 ... 240} ms, chosen per person x sensor cell
or one pair for everyone, either way by the leave-one-session-out error of the fitting sessions; and "free", the
smoothed curves as columns of their own (92 per axis: each articulator's surround weighted alone), as the most such
a filter could give. The shift straight; fitted as fit_shift_spline.py's joint fit (tilt and shift together on
0.3-20 Hz, one ridge scaled to each block chosen the same way) and scored on sessions 6 and 7 in three bands, with
the null (another word's articulators) alike. Compare fit_kernel.py's filters (synth80: 28.34 %, synth160: 28.85 %).
Reads fit_shift_spline.py's cache of the model readings.
-> <CACHE>/fit_highpass.csv
    python fit_highpass.py"""
import os
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d
from scipy.signal import butter, lfilter, sosfiltfilt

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
SIGMAS = (20, 40, 60, 80, 120, 160, 240)          # ms, synthesis time
ALPHAS = (0.25, 0.5, 0.75, 1.0)
KINDS = ("gauss", "causal")
BLOCKS = [(kd, sg) for kd in KINDS for sg in SIGMAS]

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
Fd = K
print(f"curves {NS}; low-passes {KINDS} x sigma {SIGMAS} ms (synthesis time); alpha {ALPHAS}; shift columns {Fd}", flush=True)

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




def smooth(f, kind, sigma_ms, k):
    """f smoothed in the synthesis's time: sigma_ms stretched by the trial's k"""
    s = sigma_ms / 1000 * FS * k                  # samples
    if kind == "gauss":
        return gaussian_filter1d(f, s, axis=0, mode="nearest")
    a = np.exp(-1.0 / s)                          # one-sided exponential over the past, the start held
    return lfilter([1 - a], [1, -a], f - f[:1], axis=0) + f[:1]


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



def block(Tq, alpha):
    """the normal equations of phi - alpha LP(phi) (alpha None: phi and LP(phi) both, free) from a block's sums"""
    if alpha is None:
        return Tq
    f, L = tix(np.arange(NS)), tix(NS + np.arange(NS))
    G = Tq["GG"]
    return dict(GG=G[np.ix_(f, f)] - alpha * (G[np.ix_(f, L)] + G[np.ix_(L, f)]) + alpha ** 2 * G[np.ix_(L, L)],
                GD=Tq["GD"][f] - alpha * Tq["GD"][L], bG=Tq["bG"][f] - alpha * Tq["bG"][L],
                DD=Tq["DD"], bD=Tq["bD"], rr=Tq["rr"], yy=Tq["yy"])


rows = []
for p in people:
    S = {}                                        # (null, band, sensor, session, block): the normal equations
    for se in range(1, 8):
        idx = np.flatnonzero((subj == p) & (sess == se))
        bands = [FIT_BAND] if se <= 5 else list(range(len(BANDS)))
        for null in (False, True):
            n, nb = len(idx), len(BLOCKS)
            Gtt = np.zeros((nb, len(BANDS), n, 2 * NS, 2 * NS))
            Gtd = np.zeros((nb, len(BANDS), n, 2 * NS, Fd))
            bG = np.zeros((nb, len(BANDS), n, 5, 2 * NS, 2))
            Gdd, bD = np.zeros((len(BANDS), n, Fd, Fd)), np.zeros((len(BANDS), n, 5, Fd, 3))
            rr, yy = np.zeros((len(BANDS), n, 5)), np.zeros((len(BANDS), n, 5))
            for n_, i in enumerate(idx):
                l0, l1 = trial[i]
                A = artics(i, null)
                cur = SB.features(A, spec)
                fs = [np.concatenate([cur, smooth(cur, kd, sg, kall[i])], 1) for kd, sg in BLOCKS]
                fd = lowpass(A, SMOOTH / kall[i])
                a_raw = acc[offs[i]:offs[i + 1]].astype(float)
                y = Y_cat[offs[i]:offs[i + 1]].astype(float)
                for b in bands:
                    lo, hi = BANDS[b]
                    fa = d2(C.bandpass(fd, FS, lo, hi))[l0:l1]
                    mb = C.bandpass(a_raw, FS, lo, hi)[l0:l1] * 1000.0
                    r = mb - C.bandpass(y, FS, lo, hi)[l0:l1] * 1000.0
                    Gdd[b, n_] = fa.T @ fa
                    bD[b, n_] = np.einsum("tk,tsd,sdc->skc", fa, r, U[i])
                    rr[b, n_], yy[b, n_] = (r ** 2).sum((0, 2)), (mb ** 2).sum((0, 2))
                    for q, f2 in enumerate(fs):
                        f = C.bandpass(lowpass(f2, SMOOTH / kall[i]), FS, lo, hi)[l0:l1]
                        Gtt[q, b, n_], Gtd[q, b, n_] = f.T @ f, f.T @ fa
                        bG[q, b, n_] = np.einsum("tk,tsd,sdj->skj", f, r, V[i])
            for b in bands:
                for s in range(5):
                    common = dict(DD=np.einsum("ikl,ice->kcle", Gdd[b], PUU[idx, s]).reshape(3 * Fd, 3 * Fd),
                                  bD=bD[b, :, s].sum(0).reshape(-1), rr=rr[b, :, s].sum(), yy=yy[b, :, s].sum())
                    for q in range(len(BLOCKS)):
                        S[null, b, s, se, q] = dict(
                            GG=np.einsum("ikl,ijm->kjlm", Gtt[q, b], PVV[idx, s]).reshape(4 * NS, 4 * NS),
                            GD=np.einsum("ikl,ijc->kjlc", Gtd[q, b], PVU[idx, s]).reshape(4 * NS, 3 * Fd),
                            bG=bG[q, b, :, s].sum(0).reshape(-1), **common)
    print("sums", p, flush=True)

    def total(null, b, s, q, ses):
        out = None
        for se in ses:
            e = S[null, b, s, se, q]
            out = dict(e) if out is None else add(out, e)
        return out

    for s, sn in enumerate(SENS):
        for q, (kd, sg) in enumerate(BLOCKS):
            tr = {k: total(False, FIT_BAND, s, q, [j for j in range(1, 6) if j != k]) for k in range(1, 6)}
            T5 = {null: total(null, FIT_BAND, s, q, range(1, 6)) for null in (False, True)}
            for alpha in (0.0,) + ALPHAS + (None,):
                if alpha == 0.0 and q:                # the base: once
                    continue
                trb = {k: block(v, alpha) for k, v in tr.items()}
                teb = {k: block(S[False, FIT_BAND, s, k, q], alpha) for k in range(1, 6)}
                it = np.arange(2 * NS if alpha is not None else 4 * NS)
                err = []
                for rho in RHOS:
                    e = 0.0
                    for k in range(1, 6):
                        g, d = fit_joint(trb[k], it, rho)
                        e += sse(teb[k], it, g, d)
                    err.append(e)
                rho = RHOS[int(np.argmin(err))]
                for null in (False, True):
                    g, d = fit_joint(block(T5[null], alpha), it, rho)
                    for ts in (6, 7):
                        for b, band in enumerate(BANDS):
                            T = block(S[null, b, s, ts, q], alpha)
                            rows.append(dict(kind="base" if alpha == 0.0 else kd, sigma_ms=0 if alpha == 0.0 else sg,
                                             alpha="free" if alpha is None else alpha, sensor=sn, subject=p,
                                             session=ts, band="%g-%g" % band, null=null, rho=rho, loso=min(err),
                                             r2=1 - sse(T, it, g, d) / T["yy"]))
    del S
    print("fitted", p, flush=True)

D = pd.DataFrame(rows)
D["alpha"] = D.alpha.astype(str)
D.to_csv(os.path.join(CACHE, "fit_highpass.csv"), index=False)
pd.set_option("display.width", 220)
key = ["kind", "sigma_ms", "alpha"]
cell = ["sensor", "subject"]


def scored(sel, label):
    """sel: one row per cell (its kind, sigma, alpha) -> the mean R^2 in each session and band, and the null's"""
    m = D.merge(sel[cell + key], on=cell + key)
    t = m.pivot_table(index=["session"], columns=["band", "null"], values="r2") * 100
    out = {f"s{ts} {bd}{' null' if nu else ''}": t.loc[ts, (bd, nu)] for ts in (6, 7) for bd in ("0.3-2", "2-20", "0.3-20")
           for nu in (False, True) if not (nu and bd != "0.3-20")}
    out["s6 R2-null"] = out["s6 0.3-20"] - out["s6 0.3-20 null"]
    base = D[(D.kind == "base") & (D.session == 6) & ~D.null & (D.band == "0.3-20")].set_index(cell).r2
    mine = m[(m.session == 6) & ~m.null & (m.band == "0.3-20")].set_index(cell).r2
    out["cells>base"] = int((mine > base.loc[mine.index]).sum())
    return pd.Series(out, name=label)


fit6 = D[(D.session == 6) & ~D.null & (D.band == "0.3-20")]
res = [scored(fit6[fit6.kind == "base"], "base")]
print("\nsession 6, 0.3-20 Hz, R^2 (%) over the grid, mean of 25 cells (rows sigma ms, columns alpha)")
for kd in KINDS:
    g = fit6[fit6.kind == kd].pivot_table(index="sigma_ms", columns="alpha", values="r2") * 100
    print(kd)
    print(g.round(2).to_string())
    for free in (False, True):
        sub = fit6[(fit6.kind == kd) & ((fit6.alpha == "free") == free)]
        per = sub.loc[sub.groupby(cell).loso.idxmin()]                    # each cell's own pair
        lo = sub.groupby(["sigma_ms", "alpha"]).loso.sum()                # one pair for everyone
        sg, al = lo.idxmin()
        one = sub[(sub.sigma_ms == sg) & (sub.alpha == al)]
        tag = f"{kd} free" if free else kd
        res += [scored(per, f"{tag}, per cell"), scored(one, f"{tag}, sigma {sg} alpha {al}")]
        print(f"  {tag}: pairs chosen per cell (sigma, alpha: cells)",
              per.groupby(["sigma_ms", "alpha"]).size().to_dict(), f"; for everyone: sigma {sg} ms, alpha {al}")
print("\nR^2 (%), mean of 25 person x sensor cells (s6: session 6, new words; s7: session 7)")
print(pd.DataFrame(res).round(2).to_string())
