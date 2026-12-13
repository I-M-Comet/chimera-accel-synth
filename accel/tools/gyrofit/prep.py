"""Per word trial: the measured board angles (gyro X, Y integrated, deg) and the synthetic
regressors on the measured clock (compare.py's re-timing: span on span, then its fitted scale and
shift from results/compare/trials.csv), each with the trial's gravity-aligned projection vector.
Caches prep.npz."""
import json, os, sys
import numpy as np
import pandas as pd

from paths import DATA, RESULTS, CACHE, ARTIC  # noqa: E402,F401  (puts accel/tools on the path)
import compare as C  # noqa: E402

FS = 111.0
PAD = 0.4
z = np.load(os.path.join(CACHE, "meas.npz"), allow_pickle=True)
meta, acc, gyro, lens = z["meta"], z["acc"], z["gyro"], z["lens"]
offs = np.r_[0, np.cumsum(lens)]
tri = pd.read_csv(f"{RESULTS}/compare/trials.csv")
tri = tri[tri.kind == "word"].drop_duplicates(["subject", "session", "number"]).set_index(["subject", "session", "number"])
syn = C.Rates([f"{RESULTS}/synth/male"], FS, (0.3, 20.0), 0.3, 0.3)
axes0 = syn.syns[0].axes0                      # [5, 3 axes, 3 head comps]
cz = axes0[:, :, 2]                            # [5, 3]: each axis's head-z component

D = ARTIC
gi = json.load(open(os.path.join(D, "geom.json"), encoding="utf-8"))
ai = json.load(open(os.path.join(D, "index.json"), encoding="utf-8"))
keys = ai["keys"]
AK = [keys.index(k) for k in ("jaw", "lipAp", "lipProt", "lipWidth")]
cols = gi["cols"] + ["jaw", "lipAp", "lipProt", "lipWidth"]


def regressors(content):
    g = gi["items"][content]
    G = np.fromfile(os.path.join(D, g["file"]), "<f4").reshape(g["frames"], -1).astype(float)
    a = ai["items"][content]
    Aa = np.fromfile(os.path.join(D, a["file"]), "<f4").reshape(a["frames"], -1)[:, AK].astype(float)
    ta = np.arange(len(Aa)) / a["fs"]
    tg = np.arange(len(G)) / g["fs"]
    Ar = np.stack([np.interp(tg, ta, Aa[:, i]) for i in range(Aa.shape[1])], 1)
    return tg, np.hstack([G, Ar])


cache = {}
out = dict(meas=[], reg=[], proj=[], projx=[], trial=[], sensor_ok=[], subj=[], lens=[])
skipped = 0
for i, row in enumerate(meta):
    subj, sess, num, content = row[0], int(row[1]), int(row[2]), row[3]
    key = (subj, sess, num)
    if key not in tri.index or content not in syn or content not in gi["items"]:
        skipped += 1
        continue
    tr = tri.loc[key]
    a_raw = acc[offs[i]:offs[i + 1]].astype(float)
    n = len(a_raw)
    m0, m1 = int(round(tr.meas_start_s * FS)), int(round(tr.meas_end_s * FS))
    _, nat, s0, s1 = syn.pick(content, m1 - m0)
    k = (m1 - m0) / max(1, s1 - s0) * tr.fit_scale
    cs, cb = (s0 + s1) / 2 / FS, (m0 + m1) / 2 / FS
    t = np.arange(n) / FS
    tau = cs + (t - cb - tr.fit_shift_s) / k
    if content not in cache:
        cache[content] = regressors(content)
    tg, Rg = cache[content]
    reg = np.stack([np.interp(tau, tg, Rg[:, c]) for c in range(Rg.shape[1])], 1)
    gm, gs = C.gravity_dirs(a_raw), C.gravity_dirs(nat)
    R = np.array([C.rot_between(gs[s], gm[s]) for s in range(5)])
    proj = np.einsum("sdc,sc->sd", R, cz)[:, :2]   # [5, 2]: gyro X, Y per unit turn about head z
    projx = R[:, :2, 0]                            # [5, 2]: gyro X, Y per unit twist about the board's own X
    g = gyro[offs[i]:offs[i + 1]].astype(float)
    ang = np.cumsum(g - np.median(g, axis=0), axis=0) / FS   # deg
    l0, l1 = max(0, m0 - int(PAD * FS)), min(n, m1 + int(PAD * FS))
    out["meas"].append(ang)
    out["reg"].append(reg)
    out["proj"].append(proj)
    out["projx"].append(projx)
    out["trial"].append((l0, l1, k))
    out["sensor_ok"].append(~row[7:12].astype(bool))
    out["subj"].append(subj)
    out["lens"].append(n)

np.savez_compressed(os.path.join(CACHE, "prep.npz"), meas=np.concatenate(out["meas"]).astype(np.float32),
                    reg=np.concatenate(out["reg"]).astype(np.float32), proj=np.array(out["proj"]), projx=np.array(out["projx"]),
                    trial=np.array(out["trial"]), ok=np.array(out["sensor_ok"]), subj=np.array(out["subj"]),
                    lens=np.array(out["lens"]), cols=np.array(cols))
print(len(out["lens"]), "trials;", skipped, "skipped;", "proj mean |X|,|Y| per sensor:", np.round(np.abs(np.array(out["proj"])).mean(0), 2).tolist())
