"""The explainer deck's figures for the per-person movement of the sites (fit_shift12.py's own tables,
docs/accel.md 14.8), from one word trial of session 6 (new words), in the deck's figure style
(accel/docs/accel_explainer.pptx, part 6; tilt_figures.py's look).

    python accel/tools/gyrofit/shift_figures.py [--person SMC] [--sensor S4] [--word <content>] [--out <dir>]

The trial: the person's session-6 word whose gain in 0.3-20 Hz R^2 (the sensor's 3 axes pooled, own tilt ->
+ own movement) is nearest the median gain of their trials whose measured energy is above the median, unless
--word names one. Both syntheses go through the current model's timing and gravity alignment (score_shift.py).
Writes to <results>/gyrofit/figs_shift/:
  paths.png    the site's movement along the head's x (forward) and y (up), mm from rest: the engine's, with
               the fitted extra, and the extra alone
  example.png  per axis, 0.3-20 Hz: measured, own tilt, own tilt + own movement (mg)
  example.json the numbers on the slides
Each is drawn at the size it has on its slide (12.1 x 3.75 in), so the type is at its printed size."""
import argparse, json, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from paths import RESULTS, CACHE, TRIALS, FRAC  # noqa: E402  (puts accel/tools on the path)
import compare as C  # noqa: E402

INK, INK2, GRID = "#1B2430", "#5A6472", "#E6E8EB"
SHADE = ("#F2F3F5", "#E8EAED")
MEAS, MODEL, OLD, EXTRA = "#257DE0", "#F47230", "#9AA3AE", "#7A4FBF"
plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#C8CDD3",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 12.5,
                     "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
                     "legend.frameon": False})
FS, LO, HI = 111.0, 0.3, 20.0
SENS = ["S1", "S2", "S3", "S4", "S5"]

ap = argparse.ArgumentParser()
ap.add_argument("--person", default="SMC")
ap.add_argument("--sensor", default="S4")
ap.add_argument("--word")
ap.add_argument("--out", default=os.path.join(CACHE, "figs_shift"))
a = ap.parse_args()
si = SENS.index(a.sensor)
os.makedirs(a.out, exist_ok=True)

z = np.load(os.path.join(CACHE, "prep_artic.npz"), allow_pickle=True)
acc, trial, subj, sess, content, lens = (z[k] for k in ("acc", "trial", "subj", "sess", "content", "lens"))
offs = np.r_[0, np.cumsum(lens)]
meta = np.load(os.path.join(CACHE, "meas.npz"), allow_pickle=True)["meta"]
tri = pd.read_csv(TRIALS)
tri = tri[tri.kind == "word"].drop_duplicates(["subject", "session", "number"]).set_index(["subject", "session", "number"])
base = C.Rates([f"{RESULTS}/synth/male_lip"], FS, (0.3, 20.0), FRAC, 0.3)
own = C.Synth(f"{RESULTS}/synth/male_tilt_{a.person}", FS)
shift = C.Synth(f"{RESULTS}/synth/male_tilt_{a.person}_shift", FS)


def aligned(i):
    """the trial's recording, its clock, both syntheses on it (g, gravity-aligned), the re-timing"""
    s_, se, num, cont = meta[i][0], int(meta[i][1]), int(meta[i][2]), meta[i][3]
    assert (s_, se, cont) == (subj[i], sess[i], content[i])
    a_raw = acc[offs[i]:offs[i + 1]].astype(float)
    n = len(a_raw)
    tr = tri.loc[(s_, se, num)]
    m0, m1 = int(round(tr.meas_start_s * FS)), int(round(tr.meas_end_s * FS))
    _, nat, s0, s1 = base.pick(cont, m1 - m0)
    R = np.array([C.rot_between(g, h) for g, h in zip(C.gravity_dirs(nat), C.gravity_dirs(a_raw))])
    k = (m1 - m0) / max(1, s1 - s0) * tr.fit_scale
    cs, cb = (s0 + s1) / 2 / FS, (m0 + m1) / 2 / FS
    tau = cs + (np.arange(n) / FS - cb - tr.fit_shift_s) / k
    ys = [np.einsum("tsc,sdc->tsd", y.readings(cont, tau, k), R) for y in (own, shift)]
    return a_raw, tau, ys, (cs, cb, tr.fit_shift_s, k), cont, num


def pct(v):
    return f"{100 * v:.0f}".replace("-", "−")


def r2(m, y):
    return 1 - ((m - y) ** 2).sum() / (m ** 2).sum()


cand = np.flatnonzero((subj == a.person) & (sess == 6))
rows = []
for i in cand:
    a_raw, _, ys, _, cont, num = aligned(i)
    l0, l1 = trial[i]
    mb = C.bandpass(a_raw, FS, LO, HI)[l0:l1, si] * 1000
    b0, b1 = (C.bandpass(y, FS, LO, HI)[l0:l1, si] * 1000 for y in ys)
    rows.append(dict(i=i, word=cont, number=num, energy=(mb ** 2).sum(), before=r2(mb, b0), after=r2(mb, b1)))
T = pd.DataFrame(rows)
T["gain"] = T.after - T.before
big = T[T.energy >= T.energy.median()]
pick = T[T.word == a.word].iloc[0] if a.word else big.iloc[(big.gain - big.gain.median()).abs().argmin()]
i = int(pick.i)
a_raw, tau, ys, (cs, cb, sh, k), cont, num = aligned(i)
l0, l1 = trial[i]
t = np.arange(len(a_raw)) / FS
w = slice(l0, l1)

# the synthetic's planned phones on the recording's clock (its CSV's time is the paths' clock + kinT0)
it = own.index["items"][cont]
d = pd.read_csv(os.path.join(own.folder, it["file"]))
ph = d["phone"].fillna("").astype(str).to_numpy()
spans, j = [], 0
while j < len(ph):
    e = j
    while e + 1 < len(ph) and ph[e + 1] == ph[j]:
        e += 1
    if ph[j]:
        to = lambda T: cb + sh + (T - float(it.get("kinT0", 0.0)) - cs) * k
        spans.append((ph[j], to(d.time_s.iloc[j]), to(d.time_s.iloc[min(e + 1, len(ph) - 1)])))
    j = e + 1


def phones(ax, label):
    for n_, (p, x0, x1) in enumerate(spans):
        ax.axvspan(x0, x1, color=SHADE[n_ % 2], lw=0, zorder=0)
        if label:
            ax.text((x0 + x1) / 2, 1.0, p, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=12.5, color=INK)


# ------------------------------------------------------------------ paths.png: the site's movement, mm from rest
P = []
for y in (own, shift):
    Tn, pos = y.paths(cont)[:2]
    p = pos(np.clip(tau, 0, Tn)).reshape(len(t), 5, 3)[:, si] * 1000.0
    P.append(p - pos(np.array([0.0])).reshape(5, 3)[si] * 1000.0)
fig, axs = plt.subplots(1, 2, figsize=(12.1, 3.75), sharex=True)
for ax, c, name in zip(axs, (0, 1), ("앞뒤 x (앞 +)", "위아래 y (위 +)")):
    phones(ax, True)
    ax.plot(t[w], P[0][w, c], color=OLD, lw=2.2, label="엔진이 옮기는 대로")
    ax.plot(t[w], P[1][w, c], color=MODEL, lw=2.2, label="+ 개인 병진")
    ax.plot(t[w], P[1][w, c] - P[0][w, c], color=EXTRA, lw=1.6, ls="--", label="추가 이동만")
    ax.axhline(0, color="#C8CDD3", lw=0.8, zorder=1)
    ax.set_title(f"{a.sensor} 자리, 머리 {name}", pad=22, loc="left")
    ax.set_ylabel("쉴 때에서 (mm)")
    ax.set_xlabel("실측 시간 (s)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=12)
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig(os.path.join(a.out, "paths.png"), dpi=200)
plt.close(fig)

# ------------------------------------------------------------------ example.png: per axis, 0.3-20 Hz
mb = C.bandpass(a_raw, FS, LO, HI)[:, si] * 1000
yb = [C.bandpass(y, FS, LO, HI)[:, si] * 1000 for y in ys]
fig, axs = plt.subplots(1, 3, figsize=(12.1, 3.75), sharex=True)
per = {}
for c, (ax, an) in enumerate(zip(axs, "XYZ")):
    phones(ax, True)
    ax.plot(t[w], mb[w, c], color=MEAS, lw=1.8, label="실측")
    ax.plot(t[w], yb[0][w, c], color=OLD, lw=1.8, label="본인 기울기")
    ax.plot(t[w], yb[1][w, c], color=MODEL, lw=2.0, label="+ 개인 병진")
    per[an] = (r2(mb[w, c], yb[0][w, c]), r2(mb[w, c], yb[1][w, c]))
    ax.set_title(f"{an}축  R² {pct(per[an][0])} → {pct(per[an][1])} %", pad=22, loc="left")
    ax.set_xlabel("실측 시간 (s)")
axs[0].set_ylabel("0.3–20 Hz (mg)")
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", ncol=3, fontsize=12)
fig.tight_layout(rect=(0, 0.09, 1, 1))
fig.savefig(os.path.join(a.out, "example.png"), dpi=200)
plt.close(fig)

ex = P[1] - P[0]
rms3 = lambda x: float(np.sqrt(((x[w] - x[w].mean(0)) ** 2).sum(1).mean()))   # 3-D RMS about the mean, mm
out = dict(person=a.person, sensor=a.sensor, word=cont, number=int(num), stretch=float(k),
           r2_before=float(pick.before), r2_after=float(pick.after), per_axis={an: [float(x), float(y)] for an, (x, y) in per.items()},
           gain_rank=float((T.gain <= pick.gain).mean()), improved=float((T.gain > 0).mean()), trials=int(len(T)),
           gain_median_big=float(big.gain.median()),
           rms_mm=dict(engine=rms3(P[0]), extra=rms3(ex), both=rms3(P[1])),
           corr_extra_engine_xy=[float(np.corrcoef(ex[w, c], P[0][w, c])[0, 1]) for c in (0, 1)],
           rms_mg=dict(meas=float(np.sqrt((mb[w] ** 2).sum(1).mean())), own_tilt=float(np.sqrt((yb[0][w] ** 2).sum(1).mean())),
                       own_shift=float(np.sqrt((yb[1][w] ** 2).sum(1).mean()))))
json.dump(out, open(os.path.join(a.out, "example.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print(json.dumps(out, ensure_ascii=False, indent=1))
print("wrote", a.out)
