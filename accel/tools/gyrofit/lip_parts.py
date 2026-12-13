"""Each LIP_TILT term's part of S1-S3's turn and twist, per item, on the .kin.f32 clock (250 Hz): the
articulator's change from rest (jaw: the jaw's angle phi), low-passed as synth-batch's paths are
(2nd-order Butterworth at 12 Hz, forward and back, started at rest on the first value). The model
is linear in these, so any gains give a turn and twist without running the engine again:

    turn  = turn(male_lip)  + sum_k (g_k - LIP_TILT_k) part_k
    twist = twist(male_lip) + sum_k (g_k - LIP_TILT_k) part_k

Checked here against the engine's own runs: male_lip - male (LIP_TILT on and off) against the sum of
LIP_TILT's parts. Imported by prep_person.py: parts(content) -> {name: [frames] rad per unit gain}."""
import json
import os

import numpy as np
from paths import RESULTS, ARTIC  # noqa: F401
from scipy.signal import lfilter, lfilter_zi

REST = None  # set below from the engine's rest posture
KEYS = ["jaw", "lipAp", "lipProt", "lipWidth"]
JAW_RAD = np.radians(-6.38)          # phi per unit jaw (profile.ts jawAngle: linear in [-0.2, 3])
# LIP_TILT (sensors.ts): turn and twist gains; jaw in multiples of phi, the rest in deg per unit
LIP_TILT = {
    "S1": {"turn": {"jaw": -0.7, "lipProt": 12.7}, "twist": {"jaw": 0.48, "lipAp": 0.48, "lipWidth": 3.4}},
    "S2": {"twist": {"jaw": 0.45, "lipProt": 2.0, "lipWidth": 14.6}},
    "S3": {"turn": {"jaw": 0.37, "lipAp": 2.8, "lipWidth": 3.8}, "twist": {"lipAp": 1.4, "lipProt": 5.7, "lipWidth": 6.0}},
}
_ix = json.load(open(f"{ARTIC}/index.json", encoding="utf-8"))
_K = [_ix["keys"].index(k) for k in KEYS]


def _lowpass(fc, fs):
    w0 = 2 * np.pi * fc / fs
    al, cw = np.sin(w0) / np.sqrt(2), np.cos(w0)
    a0 = 1 + al
    b = np.array([(1 - cw) / 2, 1 - cw, (1 - cw) / 2]) / a0
    return b, np.array([1.0, -2 * cw / a0, (1 - al) / a0])


_B, _A = _lowpass(12.0, 250.0)
_ZI = lfilter_zi(_B, _A)


def smooth(x):
    """synth-batch's zero-phase low-pass along axis 0 (each pass started at rest on its first value)"""
    y = lfilter(_B, _A, x, axis=0, zi=_ZI[:, None] * x[:1])[0]
    y = lfilter(_B, _A, y[::-1], axis=0, zi=_ZI[:, None] * y[-1:])[0]
    return y[::-1]


def rest():
    """REST_ARTIC (anatomy3d.ts) for the four: NEUTRAL with jaw and lipAp 0. NEUTRAL's lipProt and
    lipWidth are read off the items' first frame (said from the neutral posture); lipAp's is not:
    the items start at 0.7, but REST_ARTIC, which sensors.ts measures the lips from, has 0"""
    first = []
    for it in _ix["items"].values():
        a = np.fromfile(f"{ARTIC}/{it['file']}", "<f4").reshape(it["frames"], -1)
        first.append(a[0, _K])
    r = np.median(first, axis=0)
    r[0] = r[1] = 0.0
    return r


REST = rest()


def parts(content):
    """{jaw, lipAp, lipProt, lipWidth}: [frames] in rad per unit gain (jaw: per multiple of phi)"""
    it = _ix["items"][content]
    a = np.fromfile(f"{ARTIC}/{it['file']}", "<f4").reshape(it["frames"], -1)[:, _K].astype(float)
    x = np.empty_like(a)
    x[:, 0] = np.clip(a[:, 0], -0.2, 3.0) * JAW_RAD
    x[:, 1:] = np.radians(a[:, 1:] - REST[1:])
    return dict(zip(KEYS, smooth(x).T))


def kin(folder, content):
    ix = json.load(open(f"{folder}/index.json", encoding="utf-8"))
    it = ix["items"][content]
    nf = int(ix["settings"].get("kinFields", 4))
    k = np.fromfile(f"{folder}/{it['kinFile']}", "<f4").astype(float).reshape(it["kinFrames"], -1, nf)
    return k[:, :5, 3], (k[:, :5, 4] if nf > 4 else np.zeros_like(k[:, :5, 3]))


if __name__ == "__main__":
    lip, base = f"{RESULTS}/synth/male_lip", f"{RESULTS}/synth/male"
    words = sorted(json.load(open(f"{lip}/index.json", encoding="utf-8"))["items"])
    words = [w for w in words if w in _ix["items"]]
    print("rest (jaw, lipAp, lipProt, lipWidth):", np.round(REST, 4))
    err = {f"S{s}.{q}": [] for s in (1, 2, 3) for q in ("turn", "twist")}
    for w in words:
        t1, w1 = kin(lip, w)
        t0, w0 = kin(base, w)
        p = parts(w)
        n = min(len(t1), len(p["jaw"]))
        for s in (1, 2, 3):
            for q, (new, old) in (("turn", (t1, t0)), ("twist", (w1, w0))):
                g = LIP_TILT[f"S{s}"].get(q, {})
                pred = sum(v * p[k][:n] for k, v in g.items()) if g else np.zeros(n)
                d = (new - old)[:n, s - 1]
                err[f"S{s}.{q}"].append((d, pred))
    print(f"{len(words)} words: engine's male_lip - male against the sum of LIP_TILT's parts")
    for k, v in err.items():
        d = np.concatenate([a for a, _ in v]); p = np.concatenate([b for _, b in v])
        rms = np.sqrt(np.mean(d ** 2))
        print(f"  {k:9s} rms {np.degrees(rms):6.3f} deg   residual rms {np.degrees(np.sqrt(np.mean((d - p) ** 2))):6.3f} deg"
              f"   max {np.degrees(np.abs(d - p).max()):6.3f} deg")
