"""Channel 3 as the MPU-9250's temperature: TEMP_degC = TEMP_OUT / 333.87 + 21 (datasheet, room-
temperature offset 0). Levels per person x sensor in degC, the warm-up through the recording, and
the samples far from their trial's median (more than 2000 counts: 6 degC in 9 ms): how many, and
what the other channels read there (a misaligned read would move every channel)."""
import numpy as np
import pandas as pd
import scipy.io as sio
from paths import DATA, CACHE  # noqa: F401
import compare as C  # noqa: E402

D = pd.read_csv(f"{CACHE}/channels.csv")
D["degC"] = D.c3_med / 333.87 + 21
pd.set_option("display.width", 200)
print("trial medians in degC (median per person x sensor):")
print(D.pivot_table(index="subject", columns="sensor", values="degC", aggfunc="median").round(1).to_string())
D["order"] = (D.session - 1) * 100 + D.number
f = D[D.order <= 20].groupby(["subject"]).degC.median(); l = D[D.order > 680].groupby("subject").degC.median()
print("\nfirst 20 trials -> last 20 (median over sensors, degC):", {k: f"{f[k]:.1f} -> {l[k]:.1f}" for k in f.index})
print("within-trial SD of channel 3: median %.2f degC" % (D.c3_sd.median() / 333.87))
n_trials = n_samples = n_out = 0
jumps = []
for tr in C.trials(DATA, ["word"], None, None):
    d = sio.loadmat(tr["path"])["save_data"].astype(float)
    n_trials += 1
    for s in range(5):
        c3 = d[s, 3]
        bad = np.abs(c3 - np.median(c3)) > 2000
        n_samples += len(c3); n_out += bad.sum()
        for i in np.flatnonzero(bad)[:3]:
            nb = [j for j in (i - 1, i + 1) if 0 <= j < d.shape[2] and not bad[j]]
            if nb:
                j = nb[0]
                jumps.append([s] + list(d[s, :, i] - d[s, :, j]) + list(d[s, :, i]))
print(f"\nchannel 3 more than 2000 counts from its trial median: {n_out} of {n_samples} samples ({100 * n_out / n_samples:.3f}%)")
if jumps:
    J = np.array(jumps)
    print("at those samples, change from the neighbouring sample per channel (median |change|, counts):",
          np.round(np.median(np.abs(J[:, 1:7]), axis=0)).tolist())
    print("examples (sensor; ch0..ch5 values):")
    for r in J[:6]:
        print("  S%d " % (r[0] + 1) + " ".join(f"{v:7.0f}" for v in r[7:]))
