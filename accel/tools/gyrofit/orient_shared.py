"""One alpha per sensor for everyone (joint objective pooled over people, sessions 1-5) against one
per person x sensor: scored on sessions 6-7 (acc r, r - null, per axis; gyro r)."""
import os
import numpy as np
from paths import DATA, RESULTS, CACHE, ARTIC  # noqa: F401
import pandas as pd
from orient_core import *  # noqa: F401,F403
P = pd.read_csv(os.path.join(CACHE, "orient_joint.csv")).set_index(["subject", "sensor"])
C = {}
for s in range(5):
    tot = 0
    for sj in np.unique(subj):
        idx = np.flatnonzero(subj == sj); R = rots(n[idx, s]); tr = sess[idx] <= 5; g_ok = ok[idx, s]
        rs = acc_r(R, z["M"][idx, s], z["Syy"][idx, s], z["Smm"][idx, s]); rn = acc_r(R, z["Mn"][idx, s], z["Syyn"][idx, s], z["Smm"][idx, s])
        rg = gyro_r(R, s, idx)
        tot = tot + np.nanmean(rs[:, tr], axis=(1, 2)) + np.nanmean(rg[:, tr & g_ok], axis=(1, 2))
        C[(sj, s)] = (rs, rn, rg, sess[idx] >= 6, g_ok)
    a_sh = int(np.argmax(tot))
    for sj in np.unique(subj):
        rs, rn, rg, te, g_ok = C[(sj, s)]
        a_pp = int(round(P.loc[(sj, SENS[s]), "alpha_joint"])) + 180
        for name, a in (("none", 180), ("shared", a_sh), ("person", a_pp)):
            C[(sj, s, name)] = dict(alpha=float(np.degrees(A[a])), **{f"r_{ax}": float(np.nanmean(rs[a, te, j])) for j, ax in enumerate("xyz")},
                                    **{f"rn_{ax}": float(np.nanmean(rs[a, te, j]) - np.nanmean(rn[a, te, j])) for j, ax in enumerate("xyz")},
                                    gyro=float(np.nanmean(rg[a][te & g_ok])))
rows = [dict(subject=k[0], sensor=SENS[k[1]], fit=k[2], **v) for k, v in C.items() if len(k) == 3]
T = pd.DataFrame(rows)
T["r"] = T[["r_x", "r_y", "r_z"]].mean(1); T["r_null"] = T[["rn_x", "rn_y", "rn_z"]].mean(1)
T.to_csv(os.path.join(CACHE, "orient_shared.csv"), index=False)
pd.set_option("display.width", 250)
print("shared alpha per sensor:", T[T.fit == "shared"].groupby("sensor").alpha.first().to_dict())
print("\nsessions 6-7, mean over people:")
print(T.pivot_table(index="sensor", columns="fit", values=["r", "r_null", "gyro"]).round(3).to_string())
print("\nall:", T.groupby("fit")[["r", "r_null", "gyro"]].mean().round(3).to_string())
print("\nper axis, r - null (sessions 6-7, mean over people):")
print(T.pivot_table(index="sensor", columns="fit", values=["rn_x", "rn_y", "rn_z"]).round(3).to_string())
print("\nper person, r - null over S1-S5 / gyro r:")
print(T.pivot_table(index="subject", columns="fit", values=["r_null", "gyro"]).round(3).to_string())
