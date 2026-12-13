"""compare.py with the lip rotation scaled by m (coupling.lipTilt = m), from the two existing
synth-batch outputs: positions don't depend on lipTilt, turn = before + m (after - before) and
twist = m twist(1) (pose is linear in lipTilt, and so is the zero-phase smoothing).

    python lipscale.py M OUT [compare.py options...]
"""
import os, sys
import numpy as np
from scipy.interpolate import CubicSpline

from paths import DATA, RESULTS, CACHE, ARTIC  # noqa: E402,F401  (puts accel/tools on the path)
import compare as C  # noqa: E402

RES = f"{RESULTS}/synth"
m = float(sys.argv[1])
base = C.Synth(f"{RES}/male", 111.0)


def raw(syn, content):
    it = syn.index["items"][content]
    nf = int(syn.index["settings"].get("kinFields", 4))
    k = np.fromfile(os.path.join(syn.folder, it["kinFile"]), dtype="<f4").astype(float)
    return k.reshape(it["kinFrames"], -1, nf)[:, :5], it["kinFs"]


def paths(self, content):
    if content not in self.cache:
        kl, fs = raw(self, content)
        kb, fsb = raw(base, content)
        assert kl.shape[0] == kb.shape[0] and fs == fsb, content
        assert np.abs(kl[:, :, :3] - kb[:, :, :3]).max() < 1e-6, content   # same positions
        t = np.arange(len(kl)) / fs
        turn = kb[:, :, 3] + m * (kl[:, :, 3] - kb[:, :, 3])
        twist = m * kl[:, :, 4]
        self.cache[content] = (t[-1], CubicSpline(t, kl[:, :, :3].reshape(len(kl), -1), axis=0),
                               CubicSpline(t, turn, axis=0), CubicSpline(t, twist, axis=0))
    return self.cache[content]


C.Synth.paths = paths
sys.argv = ["compare.py", "--data", DATA,
            "--synth", f"{RES}/male_lip", "--out", sys.argv[2]] + sys.argv[3:]
C.main()
