"""Per word trial: the measured accelerometer (g; one-sample read glitches replaced by the 5-sample
median) and all 17 engine articulators on the measured clock (compare.py's re-timing: span on span,
then the fitted scale and shift of the current model's comparison, paths.TRIALS, at paths.FRAC),
with the speech window +- 0.4 s. Caches prep_artic.npz for artic_accel.py (docs/accel.md 14.7).
RATES=0.8,...: each word's articulators from the rate it took (paths.py) -> prep_artic_rates.npz."""
import json, os
import numpy as np
import pandas as pd
from scipy.signal import medfilt

from paths import RESULTS, CACHE, ARTICS, SYNTHS, TRIALS, TAG, FRAC  # noqa: E402  (puts accel/tools on the path)
import compare as C  # noqa: E402

FS = 111.0
PAD = 0.4
SPIKE_G = 0.15   # a sample this far (any axis) from its 5-sample median is a read glitch

z = np.load(os.path.join(CACHE, "meas.npz"), allow_pickle=True)
meta, acc, lens = z["meta"], z["acc"], z["lens"]
offs = np.r_[0, np.cumsum(lens)]
tri = pd.read_csv(TRIALS)
tri = tri[tri.kind == "word"].drop_duplicates(["subject", "session", "number"]).set_index(["subject", "session", "number"])
syn = C.Rates([f"{RESULTS}/synth/{s}" for s in SYNTHS], FS, (0.3, 20.0), FRAC, 0.3)
ais = {r: json.load(open(os.path.join(d, "index.json"), encoding="utf-8")) for r, d in ARTICS.items()}
keys = ais[1.0]["keys"]
assert all(a["keys"] == keys for a in ais.values())


def artic(content, rate):
    a = ais[rate]["items"][content]
    A = np.fromfile(os.path.join(ARTICS[rate], a["file"]), "<f4").reshape(a["frames"], -1).astype(float)
    return np.arange(len(A)) / a["fs"], A    # time from the synthetic's first sample, as its readings


def despike(a):
    m = medfilt(a, (5, 1, 1))
    bad = (np.abs(a - m) > SPIKE_G).any(axis=2)          # [T, 5]
    a = a.copy()
    a[bad] = m[bad]
    return a, int(bad.sum())


cache = {}
out = dict(acc=[], reg=[], trial=[], subj=[], sess=[], content=[], lens=[])
skipped = spikes = samples = 0
for i, row in enumerate(meta):
    subj, sess, num, content = row[0], int(row[1]), int(row[2]), row[3]
    key = (subj, sess, num)
    if key not in tri.index or content not in syn or any(content not in a["items"] for a in ais.values()):
        skipped += 1
        continue
    tr = tri.loc[key]
    a, nb = despike(acc[offs[i]:offs[i + 1]].astype(float))
    spikes += nb
    samples += a.shape[0] * a.shape[1]
    n = len(a)
    m0, m1 = int(round(tr.meas_start_s * FS)), int(round(tr.meas_end_s * FS))
    one, _, s0, s1 = syn.pick(content, m1 - m0)
    assert one.rate == tr.synth_rate, (key, one.rate, tr.synth_rate)
    k = (m1 - m0) / max(1, s1 - s0) * tr.fit_scale
    cs, cb = (s0 + s1) / 2 / FS, (m0 + m1) / 2 / FS
    tau = cs + (np.arange(n) / FS - cb - tr.fit_shift_s) / k
    if (content, one.rate) not in cache:
        cache[content, one.rate] = artic(content, one.rate)
    ta, A = cache[content, one.rate]
    reg = np.stack([np.interp(tau, ta, A[:, c]) for c in range(A.shape[1])], 1)
    l0, l1 = max(0, m0 - int(PAD * FS)), min(n, m1 + int(PAD * FS))
    out["acc"].append(a.astype(np.float32))
    out["reg"].append(reg.astype(np.float32))
    out["trial"].append((l0, l1))
    out["subj"].append(subj)
    out["sess"].append(sess)
    out["content"].append(content)
    out["lens"].append(n)

np.savez_compressed(os.path.join(CACHE, f"prep_artic{TAG}.npz"),acc=np.concatenate(out["acc"]), reg=np.concatenate(out["reg"]),
                    trial=np.array(out["trial"]), subj=np.array(out["subj"]), sess=np.array(out["sess"]),
                    content=np.array(out["content"]), lens=np.array(out["lens"]), keys=np.array(keys))
print(f"{len(out['lens'])} trials; {skipped} skipped; read glitches replaced: {spikes} of {samples} sensor samples ({100 * spikes / samples:.3f}%)")
