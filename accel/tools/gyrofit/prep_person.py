"""prep_orient.py's accelerometer sums again, with S1-S3's turn and twist rebuilt (lip_parts.py) from
other lip gains: each person's own and the refitted shared ones (gains_train.json: sessions 1-5,
alpha on). The rest as prep_orient.py: compare_lip's timing (span on span, fitted), the same null
words, gravity alignment from the variant's own rest. Scored by score_person.py.
Writes prep_person.npz: for each variant (person, shared) M, Syy, Mf, Syyf, Mn, Syyn."""
import json

import numpy as np
import pandas as pd
from paths import RESULTS, CACHE  # noqa: F401  (puts accel/tools on the path)
import compare as C  # noqa: E402
from lip_parts import parts, kin  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402

FS = 111.0
JAW_DEG = -6.38
z = np.load(f"{CACHE}/meas.npz", allow_pickle=True)
meta, acc, lens = z["meta"], z["acc"], z["lens"]
offs = np.r_[0, np.cumsum(lens)]
GT = json.load(open(f"{CACHE}/gains_train.json", encoding="utf-8"))
LIP = f"{RESULTS}/synth/male_lip"
tri = pd.read_csv(f"{RESULTS}/compare_lip/trials.csv")
tri = tri[tri.kind == "word"].drop_duplicates(["subject", "session", "number"]).set_index(["subject", "session", "number"])
syn = C.Rates([LIP], FS, (0.3, 20.0), 0.3, 0.3)
one = syn.syns[0]
words = sorted({r[3] for r in meta})
rng = np.random.default_rng(7)                 # prep_orient.py's: the same null words
VARIANTS = ("person", "shared")


def gains_of(variant, subj):
    return {s: dict(zip(g["labels"], np.array(g["shared"] if variant == "shared" else g["person"][subj]) - np.array(g["model"])))
            for s, g in GT.items()}


_built = {}


def paths_for(content, variant, subj):
    """(T, pos, turn, twist) splines: male_lip's, S1-S3's turn and twist moved by the gain changes"""
    key = (content, variant, subj if variant == "person" else "")
    if key not in _built:
        T, pos, _, _ = one.paths(content)
        turn, twist = kin(LIP, content)
        p = parts(content)
        nf = min(len(turn), len(p["jaw"]))
        turn, twist = turn.copy(), twist.copy()
        for s, dg in gains_of(variant, subj).items():
            col = int(s[1]) - 1
            for lab, d in dg.items():
                q, k = lab.split(".")
                add = (d / JAW_DEG if k == "jaw" else d) * p[k][:nf]
                (turn if q == "turn" else twist)[:nf, col] += add
        ix = one.index["items"][content]
        t = np.arange(len(turn)) / ix["kinFs"]
        _built[key] = (T, pos, CubicSpline(t, turn, axis=0), CubicSpline(t, twist, axis=0))
    return _built[key]


def readings(content, tau, rate, variant, subj):
    keep = one.cache.get(content)
    one.cache[content] = paths_for(content, variant, subj)
    try:
        return one.readings(content, tau, rate)
    finally:
        if keep is None:
            one.cache.pop(content)
        else:
            one.cache[content] = keep


def natural(content, variant, subj):
    T = one.paths(content)[0]
    return readings(content, np.arange(int(T * FS) + 1) / FS, 1.0, variant, subj)


def sums(m, y):
    mc, yc = m - m.mean(0), y - y.mean(0)
    return np.einsum("tsi,tsj->sij", mc, yc), np.einsum("tsi,tsj->sij", yc, yc)


out = {f"{v}_{k}": [] for v in VARIANTS for k in ("M", "Syy", "Mf", "Syyf", "Mn", "Syyn")}
for i, row in enumerate(meta):
    subj, sess, num, content = row[0], int(row[1]), int(row[2]), row[3]
    a_raw = acc[offs[i]:offs[i + 1]].astype(float)
    n = len(a_raw)
    t = np.arange(n) / FS
    gm = C.gravity_dirs(a_raw)
    tr = tri.loc[(subj, sess, num)]
    m0, m1 = int(round(tr.meas_start_s * FS)), int(round(tr.meas_end_s * FS))
    _, _, s0, s1 = syn.pick(content, m1 - m0)
    k0 = (m1 - m0) / max(1, s1 - s0)
    cs, cb = (s0 + s1) / 2 / FS, (m0 + m1) / 2 / FS
    other = words[rng.integers(len(words))]
    while other == content:
        other = words[rng.integers(len(words))]
    _, _, os0, os1 = syn.pick(other, m1 - m0)
    ko = (m1 - m0) / max(1, os1 - os0)
    pad = int(round(0.15 * FS))
    l0, l1 = max(0, m0 - pad), min(n, m1 + pad)
    mbp = C.bandpass(a_raw, FS, 0.3, 20.0)[l0:l1]
    for v in VARIANTS:
        R = np.array([C.rot_between(g, h) for g, h in zip(C.gravity_dirs(natural(content, v, subj)), gm)])
        Ro = np.array([C.rot_between(g, h) for g, h in zip(C.gravity_dirs(natural(other, v, subj)), gm)])

        def at(scale, shift):
            k = k0 * scale
            return np.einsum("tsc,sdc->tsd", readings(content, cs + (t - cb - shift) / k, k, v, subj), R)

        ys = C.bandpass(at(1.0, 0.0), FS, 0.3, 20.0)[l0:l1]
        yf = C.bandpass(at(tr.fit_scale, tr.fit_shift_s), FS, 0.3, 20.0)[l0:l1]
        xo = readings(other, (os0 + os1) / 2 / FS + (t - cb) / ko, ko, v, subj)
        yn = C.bandpass(np.einsum("tsc,sdc->tsd", xo, Ro), FS, 0.3, 20.0)[l0:l1]
        for tag, y in (("", ys), ("f", yf), ("n", yn)):
            M, S = sums(mbp, y)
            out[f"{v}_M{tag}"].append(M)
            out[f"{v}_Syy{tag}"].append(S)
    if i % 500 == 0:
        print(i, flush=True)

np.savez_compressed(f"{CACHE}/prep_person.npz", **{k: np.array(v) for k, v in out.items()})
print("done", len(meta))
