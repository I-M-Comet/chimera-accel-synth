"""Per word trial (meas.npz's order, = prep.npz's), what fitting each board's rotation about gravity
(alpha) needs, as small sums so any alpha can be scored without the time series:

- acc: the current model (results/synth/male_lip) re-timed as compare.py does (span on span; its
  fitted scale and shift from results/compare_lip/trials.csv; a null: another word, span on span),
  gravity-aligned (R: smallest rotation, synthetic rest onto measured rest), band-passed 0.3-20 Hz,
  over the span +- 0.15 s. Per sensor: N, the centred cross sums M = sum (m - mbar)(y - ybar)^T and
  Syy, Smm (3 x 3). Turning y by alpha about the measured gravity n gives M R^T, R Syy R^T.
- gyro: the integrated gyro (X, Y; deg) against the model's turn and twist (kin, same re-timing),
  both band-passed 0.3-2 Hz over the span +- 0.4 s: sums over meas (2) x [turn, twist], [turn,
  twist] Gram, meas^2; with the 3D turn axis (R cz) and twist axis (R X) in the measured board frame.
- n: each sensor's measured rest gravity direction; proj3/projx3: prep.py's projections in 3D
  (male synth's R) for the regression fit.
"""
import os, sys
import numpy as np
import pandas as pd

from paths import DATA, RESULTS, CACHE, ARTIC  # noqa: E402,F401  (puts accel/tools on the path)
import compare as C  # noqa: E402

RES = f"{RESULTS}"
FS = 111.0
z = np.load(f"{CACHE}/meas.npz", allow_pickle=True)
meta, acc, gyro, lens = z["meta"], z["acc"], z["gyro"], z["lens"]
offs = np.r_[0, np.cumsum(lens)]
old = np.load(f"{CACHE}/prep.npz", allow_pickle=True)


def table(path):
    t = pd.read_csv(path)
    return t[t.kind == "word"].drop_duplicates(["subject", "session", "number"]).set_index(["subject", "session", "number"])


tri0, tri = table(f"{RES}/compare/trials.csv"), table(f"{RES}/compare_lip/trials.csv")
syn0 = C.Rates([f"{RES}/synth/male"], FS, (0.3, 20.0), 0.3, 0.3)
syn = C.Rates([f"{RES}/synth/male_lip"], FS, (0.3, 20.0), 0.3, 0.3)
cz = syn.syns[0].axes0[:, :, 2]
words = sorted({r[3] for r in meta})
rng = np.random.default_rng(7)


def sums(m, y):
    mc, yc = m - m.mean(0), y - y.mean(0)
    return np.einsum("tsi,tsj->sij", mc, yc), np.einsum("tsi,tsj->sij", yc, yc), np.einsum("tsi,tsj->sij", mc, mc)


out = {k: [] for k in ("key", "n", "proj3", "projx3", "N", "M", "Syy", "Smm", "Mf", "Syyf", "Mn", "Syyn", "vt", "vw", "gG", "gK", "gm2", "gN")}
for i, row in enumerate(meta):
    subj, sess, num, content = row[0], int(row[1]), int(row[2]), row[3]
    a_raw = acc[offs[i]:offs[i + 1]].astype(float)
    n = len(a_raw)
    t = np.arange(n) / FS
    gm = C.gravity_dirs(a_raw)
    # prep.py's projections, in 3D (male synth, compare/trials.csv timing): checked against prep.npz
    tr0 = tri0.loc[(subj, sess, num)]
    m0, m1 = int(round(tr0.meas_start_s * FS)), int(round(tr0.meas_end_s * FS))
    _, nat0, _, _ = syn0.pick(content, m1 - m0)
    R0 = np.array([C.rot_between(g, h) for g, h in zip(C.gravity_dirs(nat0), gm)])
    p3, px3 = np.einsum("sdc,sc->sd", R0, cz), R0[:, :, 0]
    assert np.allclose(p3[:, :2], old["proj"][i], atol=1e-5) and np.allclose(px3[:, :2], old["projx"][i], atol=1e-5)

    # the current model, compare_lip's timing
    tr = tri.loc[(subj, sess, num)]
    m0, m1 = int(round(tr.meas_start_s * FS)), int(round(tr.meas_end_s * FS))
    one, nat, s0, s1 = syn.pick(content, m1 - m0)
    R = np.array([C.rot_between(g, h) for g, h in zip(C.gravity_dirs(nat), gm)])
    k0 = (m1 - m0) / max(1, s1 - s0)
    cs, cb = (s0 + s1) / 2 / FS, (m0 + m1) / 2 / FS

    def at(sy, item, scale, shift):
        k = k0 * scale
        x = sy.readings(item, cs + (t - cb - shift) / k, k)
        return np.einsum("tsc,sdc->tsd", x, R)

    pad = int(round(0.15 * FS))
    l0, l1 = max(0, m0 - pad), min(n, m1 + pad)
    mbp = C.bandpass(a_raw, FS, 0.3, 20.0)[l0:l1]
    ys = C.bandpass(at(one, content, 1.0, 0.0), FS, 0.3, 20.0)[l0:l1]
    yf = C.bandpass(at(one, content, tr.fit_scale, tr.fit_shift_s), FS, 0.3, 20.0)[l0:l1]
    other = words[rng.integers(len(words))]
    while other == content:
        other = words[rng.integers(len(words))]
    o, onat, os0, os1 = syn.pick(other, m1 - m0)
    ko = (m1 - m0) / max(1, os1 - os0)
    Ro = np.array([C.rot_between(g, h) for g, h in zip(C.gravity_dirs(onat), gm)])
    xo = o.readings(other, (os0 + os1) / 2 / FS + (t - cb) / ko, ko)
    yn = C.bandpass(np.einsum("tsc,sdc->tsd", xo, Ro), FS, 0.3, 20.0)[l0:l1]
    M, Syy, Smm = sums(mbp, ys)
    Mf, Syyf, _ = sums(mbp, yf)
    Mn, Syyn, _ = sums(mbp, yn)

    # gyro: measured angle against the model's turn and twist at the fitted timing
    k = k0 * tr.fit_scale
    tau = cs + (t - cb - tr.fit_shift_s) / k
    T, _, turn, twist = one.paths(content)
    tc = np.clip(tau, 0, T)
    ang = np.stack([turn(tc), twist(tc)], -1) * 180 / np.pi            # [n, 5, 2] deg
    g = gyro[offs[i]:offs[i + 1]].astype(float)
    ga = np.cumsum(g - np.median(g, axis=0), axis=0) / FS              # [n, 5, 2] deg
    gp = int(round(0.4 * FS))
    q0, q1 = max(0, m0 - gp), min(n, m1 + gp)
    gb = C.bandpass(ga, FS, 0.3, 2.0)[q0:q1]
    ab = C.bandpass(ang, FS, 0.3, 2.0)[q0:q1]
    gb, ab = gb - gb.mean(0), ab - ab.mean(0)

    out["key"].append((subj, sess, num, content))
    out["n"].append(gm); out["proj3"].append(p3); out["projx3"].append(px3)
    out["N"].append(l1 - l0); out["M"].append(M); out["Syy"].append(Syy); out["Smm"].append(Smm)
    out["Mf"].append(Mf); out["Syyf"].append(Syyf); out["Mn"].append(Mn); out["Syyn"].append(Syyn)
    out["vt"].append(np.einsum("sdc,sc->sd", R, cz)); out["vw"].append(R[:, :, 0])
    out["gK"].append(np.einsum("tsd,tse->sde", gb, ab)); out["gG"].append(np.einsum("tsd,tse->sde", ab, ab))
    out["gm2"].append((gb ** 2).sum(0)); out["gN"].append(q1 - q0)
    if i % 500 == 0:
        print(i, flush=True)

np.savez_compressed(os.path.join(CACHE, "prep_orient.npz"), key=np.array(out["key"], dtype=object), ok=old["ok"],
                    **{k: np.array(v) for k, v in out.items() if k != "key"})
print("done", len(out["key"]))
