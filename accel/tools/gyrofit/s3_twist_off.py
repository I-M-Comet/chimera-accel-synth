"""compare.py on male_lip with one site's turn or twist (lip part) zeroed, a subset of word trials."""
import sys
import numpy as np
from paths import DATA, RESULTS, CACHE, ARTIC  # noqa: E402,F401  (puts accel/tools on the path)
import compare as C
from scipy.interpolate import CubicSpline
mode = sys.argv[1]           # "none" | "s3twist0" | "s3turnjaw"
orig = C.Synth.paths
def paths(self, content):
    T, pos, turn, twist = orig(self, content)
    if mode == "none":
        return T, pos, turn, twist
    t = np.linspace(0, T, max(8, int(T * 250) + 1))
    tw, tu = twist(t), turn(t)
    if mode == "s3twist0":
        tw[:, 2] = 0
    return T, pos, CubicSpline(t, tu, axis=0), CubicSpline(t, tw, axis=0)
C.Synth.paths = paths
sys.argv = ["compare.py", "--data", DATA, "--synth", f"{RESULTS}/synth/male_lip",
            "--out", f"{CACHE}/diag_{mode}", "--kinds", "word", "--limit", "120", "--no-repeats", "--plots", "0"]
C.main()
