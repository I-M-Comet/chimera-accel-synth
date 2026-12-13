"""How steady each board's resting gravity is, per person and sensor, across the 7 word sessions
(boards attached once). Each trial's median reading (compare.py: meas_g*) mapped into head
coordinates with the model's board axes, as pitch (nodding: the 'up' direction tipping towards the
face's front) and roll (the 'up' direction tipping towards the right side), in degrees."""
import json
import numpy as np
from paths import DATA, RESULTS, CACHE, ARTIC  # noqa: F401
import pandas as pd

R = f"{RESULTS}"
OUT = CACHE
d = pd.read_csv(f"{R}/compare/trials.csv")
d = d[d.axis == "x"][["subject", "kind", "session", "number", "sensor", "meas_gx", "meas_gy", "meas_gz"]].copy()
sites = {s["id"]: s for s in json.load(open(f"{R}/synth/male/index.json", encoding="utf-8"))["settings"]["sites"]}
A = {sid: np.array([sites[sid]["axisX"], sites[sid]["axisY"], sites[sid]["axisZ"]]) for sid in ["S1", "S2", "S3", "S4", "S5"]}

f = d[["meas_gx", "meas_gy", "meas_gz"]].to_numpy()
h = np.stack([A[s].T @ v for s, v in zip(d.sensor, f)])          # board reading -> head frame ('up')
d["pitch"] = np.degrees(np.arctan2(h[:, 0], h[:, 1]))
d["roll"] = np.degrees(np.arctan2(h[:, 2], h[:, 1]))
d.to_csv(f"{OUT}/rest_gravity.csv", index=False)

w = d[d.kind == "word"]
print("Per person x sensor, word trials (deg). within: trial-to-trial spread inside a session (1.4826 x MAD);")
print("drift: range of the 7 session medians; s7-s1: last session median minus first. pitch | roll\n")
rows = []
for (subj, s), g in w.groupby(["subject", "sensor"]):
    out = {"subject": subj, "sensor": s}
    for q in ("pitch", "roll"):
        med = g.groupby("session")[q].median()
        within = g.groupby("session")[q].apply(lambda x: 1.4826 * np.median(np.abs(x - x.median()))).median()
        out[f"{q}_within"], out[f"{q}_drift"], out[f"{q}_s7_s1"] = within, med.max() - med.min(), med[7] - med[1]
    rows.append(out)
T = pd.DataFrame(rows)
print(T.round(1).to_string(index=False))

print("\nSession medians minus session 1 (pitch, deg); a column moving together = the head, S3-S5 alone = the jaw, one sensor alone = that board")
for subj, g in w.groupby("subject"):
    m = g.pivot_table(index="session", columns="sensor", values="pitch", aggfunc="median")
    print(f"{subj}\n" + (m - m.loc[1]).round(1).T.to_string())

print("\nTrial-to-trial pitch, correlation between sensors (word trials, session median removed), mean over people:")
C = []
for subj, g in w.groupby("subject"):
    p = g.pivot_table(index=["session", "number"], columns="sensor", values="pitch")
    p = p - p.groupby(level=0).transform("median")
    C.append(p.corr().to_numpy())
print(pd.DataFrame(np.mean(C, 0), index=sorted(A), columns=sorted(A)).round(2).to_string())

print("\nSentences vs words (median pitch, roll difference, deg):")
for (subj, s), g in d.groupby(["subject", "sensor"]):
    gw, gs = g[g.kind == "word"], g[g.kind == "sentence"]
    print(f"  {subj} {s}: pitch {gs.pitch.median() - gw.pitch.median():+.1f}  roll {gs.roll.median() - gw.roll.median():+.1f}", end="" if s != "S5" else "\n")

# the figure: each board's pitch and roll in recording order, against session 1
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

w = d[d.kind == "word"].copy()
w["i"] = (w.session - 1) * 100 + w.number
COL = {"S1": "#d62728", "S2": "#ff7f0e", "S3": "#9467bd", "S4": "#2ca02c", "S5": "#1f77b4"}
subs = sorted(w.subject.unique())
fig, axs = plt.subplots(len(subs), 2, figsize=(15, 2.5 * len(subs)), sharex=True, gridspec_kw=dict(hspace=0.35, wspace=0.12))
for r, subj in enumerate(subs):
    for c, q in enumerate(("pitch", "roll")):
        ax = axs[r, c]
        for b in range(1, 7):
            ax.axvline(b * 100 + 0.5, color="0.85", lw=0.8, zorder=0)
        for s, g in w[w.subject == subj].groupby("sensor"):
            g = g.sort_values("i")
            v = g[q] - g[g.session == 1][q].median()
            ax.scatter(g.i, v, s=2, color=COL[s], alpha=0.25, lw=0)
            ax.plot(g.i, v.rolling(15, center=True, min_periods=5).median(), color=COL[s], lw=1.6, label=s)
        ax.axhline(0, color="0.6", lw=0.6)
        ax.set_ylim(-11, 9)
        ax.set_title(f"{subj}  {q} (deg, vs session 1 median)", fontsize=9.5, loc="left")
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.tick_params(labelsize=8)
for c in range(2):
    axs[-1, c].set_xticks([50 + 100 * k for k in range(7)], [f"session {k + 1}" for k in range(7)])
axs[0, 1].legend(ncol=5, fontsize=8.5, frameon=False, loc="lower right", bbox_to_anchor=(1, 1.08))
fig.suptitle("Resting gravity of each board in head coordinates, word trials in session and number order (line: 15-trial running median)", fontsize=11, y=0.995)
fig.savefig(f"{OUT}/rest_gravity_by_session.png", dpi=110, bbox_inches="tight")
