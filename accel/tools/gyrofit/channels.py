"""What channels 3-5 of save_data are: angles (roll, pitch, yaw) or angular rates (gyro), or
something else. Word trials, every sensor. Tests, each against the accelerometer (channels 0-2):

1. level and spread: per trial median and within-trial spread, per sensor; how often a channel sits
   at the int16 limit (a rate saturates there; an angle wraps instead);
2. the rest posture: per trial medians against the accelerometer's rest tilt (roll = atan2(uy, uz),
   pitch = atan2(-ux, |(uy, uz)|), u the unit reading), within person x sensor. An angle follows
   the head's posture changes between trials (14.1: a few degrees); a rate's median is its bias;
3. the motion (0.3-6 Hz): R2 of each channel on the accelerometer's tilt (the unit reading u, which
   any small roll or pitch change is linear in) and on its rate of turn (omega_perp = du/dt x u).
   An angle fits the first, a rate the second;
4. drift through the recording (sessions 1-7 in order): Spearman rho of the trial medians.

    python accel/tools/gyrofit/channels.py
"""
import numpy as np
import pandas as pd
import scipy.io as sio
from paths import DATA, CACHE  # noqa: F401  (puts accel/tools on the path)
import compare as C  # noqa: E402
from scipy.signal import butter, sosfiltfilt  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

FS = 111.0
lp = butter(4, 6.0, fs=FS, output="sos")
bp = butter(2, [0.3, 6.0], btype="band", fs=FS, output="sos")
rows = []
dyn = {(s, c): [] for s in range(5) for c in range(3)}
for k, tr in enumerate(C.trials(DATA, ["word"], None, None)):
    d = sio.loadmat(tr["path"])["save_data"].astype(float)          # [5, 6, T]
    a = np.transpose(d[:, :3], (2, 0, 1)) / C.LSB_PER_G              # [T, 5, 3] g
    ch = np.transpose(d[:, 3:6], (2, 0, 1))                          # [T, 5, 3] raw counts
    al = sosfiltfilt(lp, a, axis=0)
    u = al / np.linalg.norm(al, axis=-1, keepdims=True)
    um = np.median(u, axis=0)
    for s in range(5):
        x = ch[:, s]
        rows.append(dict(subject=tr["subject"], session=tr["session"], number=tr["number"], sensor=f"S{s + 1}",
                         roll=np.degrees(np.arctan2(um[s, 1], um[s, 2])), pitch=np.degrees(np.arctan2(-um[s, 0], np.hypot(um[s, 1], um[s, 2]))),
                         **{f"c{c + 3}_med": np.median(x[:, c]) for c in range(3)},
                         **{f"c{c + 3}_sd": np.std(x[:, c]) for c in range(3)},
                         **{f"c{c + 3}_lim": float(np.mean(np.abs(x[:, c]) >= 32767)) for c in range(3)},
                         **{f"c{c + 3}_min": x[:, c].min() for c in range(3)}, **{f"c{c + 3}_max": x[:, c].max() for c in range(3)}))
    if k % 2 == 0:                                                   # the motion test on half the trials
        w = np.cross(np.gradient(u, 1 / FS, axis=0), u)
        ub, wb, cb = sosfiltfilt(bp, u, axis=0), sosfiltfilt(bp, w, axis=0), sosfiltfilt(bp, ch, axis=0)
        for s in range(5):
            sat = (np.abs(ch[:, s]) >= 32767).any(axis=0)
            for c in range(3):
                if not sat[c]:
                    dyn[(s, c)].append((ub[:, s], wb[:, s], cb[:, s, c]))

D = pd.DataFrame(rows)
D.to_csv(f"{CACHE}/channels.csv", index=False)
pd.set_option("display.width", 250)
print("1. per sensor (word trials): median of trial medians, median within-trial SD, share of samples at the int16 limit, min / max (raw counts)")
for c in (3, 4, 5):
    g = D.groupby("sensor").agg(level=(f"c{c}_med", "median"), sd=(f"c{c}_sd", "median"), at_limit=(f"c{c}_lim", "mean"),
                                lo=(f"c{c}_min", "min"), hi=(f"c{c}_max", "max"))
    print(f"  channel {c}:\n" + g.round(4).to_string())
print("\n   channel 3 level per person x sensor (median of trial medians):")
print(D.pivot_table(index="subject", columns="sensor", values="c3_med", aggfunc="median").round(0).to_string())

print("\n2. rest posture: correlation of trial medians with the accelerometer's rest roll / pitch (within person x sensor), and the slope (counts per deg)")
Z = D.copy()
for col in ("roll", "pitch", "c3_med", "c4_med", "c5_med"):
    Z[col] = Z[col] - Z.groupby(["subject", "sensor"])[col].transform("median")
for c in (3, 4, 5):
    for ang in ("roll", "pitch"):
        r = Z.groupby("sensor").apply(lambda g: np.corrcoef(g[ang], g[f"c{c}_med"])[0, 1], include_groups=False)
        k = Z.groupby("sensor").apply(lambda g: (g[ang] @ g[f"c{c}_med"]) / (g[ang] @ g[ang]), include_groups=False)
        print(f"  channel {c} vs rest {ang:5s}: r " + "  ".join(f"{s} {v:+.2f}" for s, v in r.items()) + "   | slope " + "  ".join(f"{v:+.0f}" for v in k.values))
print("   rest roll / pitch spread within person x sensor (SD, deg): roll %.1f, pitch %.1f" % (Z.roll.std(), Z.pitch.std()))

print("\n3. motion, 0.3-6 Hz: R2 of each channel on the accelerometer's tilt (u) and on its rate of turn (omega_perp)")
for s in range(5):
    line = []
    for c in range(3):
        U = np.concatenate([p[0] for p in dyn[(s, c)]]); Wr = np.concatenate([p[1] for p in dyn[(s, c)]]); y = np.concatenate([p[2] for p in dyn[(s, c)]])
        r2 = []
        for X in (U, Wr):
            b, *_ = np.linalg.lstsq(X, y, rcond=None)
            r2.append(1 - ((y - X @ b) ** 2).sum() / (y ** 2).sum())
        line.append(f"ch{c + 3}: tilt {r2[0]:.2f}, rate {r2[1]:.2f}")
    print(f"  S{s + 1}  " + "   ".join(line))

print("\n4. drift through the recording: Spearman rho of trial medians with recording order, median over person x sensor (and range)")
D["order"] = (D.session - 1) * 100 + D.number
for c in (3, 4, 5):
    rho = D.groupby(["subject", "sensor"]).apply(lambda g: spearmanr(g.order, g[f"c{c}_med"])[0], include_groups=False)
    print(f"  channel {c}: rho median {rho.median():+.2f} (range {rho.min():+.2f} to {rho.max():+.2f})")
