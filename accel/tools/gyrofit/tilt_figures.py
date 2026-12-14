"""The explainer deck's figures for the fitted board tilt (docs/accel.md 14.8), from one word's numbers
(tilt_example.py's JSON), in the deck's figure style (accel/docs/accel_explainer.pptx, part 5).

    python accel/tools/gyrofit/tilt_figures.py [<tilt_example_*.json>] [--out <dir>]

Writes to <results>/gyrofit/figs_tilt/ by default:
  principle.png  a board at rest, after 10 deg of nod, of side tilt and of head shake: the gravity it reads
  measured.png   the recording: its raw reading (g, gravity in) and its 0.3-2 Hz band (mg), 1 deg marked
  angles.png     the articulators -> the board's nod (before, the fit's share, both) and side tilt
  residual.png   per axis: what the model before left (measured - before) and the change the fit predicts
  after.png      per axis: measured, the model before, the model with the tilt
Each is drawn at the size it has on its slide, so the type is at its printed size."""
import argparse, json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle  # noqa: E402

from paths import CACHE  # noqa: E402

INK, INK2, GRID = "#1B2430", "#5A6472", "#E6E8EB"
SHADE = ("#F2F3F5", "#E8EAED")
AX = {"X": "#D1495B", "Y": "#2E9E5B", "Z": "#2F6FD0"}
MEAS, MODEL, OLD = "#257DE0", "#F47230", "#9AA3AE"
AXNAME = {"X": "X축 (피부를 따라 아래)", "Y": "Y축 (커넥터 쪽)", "Z": "Z축 (피부 법선)"}
MG_PER_DEG = 1000 * np.sin(np.radians(1))

plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 12,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#C8CDD3",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2, "axes.titlesize": 12.5,
                     "axes.titlecolor": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7,
                     "legend.frameon": False})


def phones(ax, spans, label=True):
    for i, (p, a, b) in enumerate(spans):
        ax.axvspan(a, b, color=SHADE[i % 2], lw=0, zorder=0)
        if label:
            ax.text((a + b) / 2, 1.0, p, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=12.5, color=INK)


def timeaxis(ax, t):
    ax.set_xlim(t[0], t[-1])
    ax.set_xlabel("시간 (s)")


# ---------------------------------------------------------------- principle
def board(ax, ang, view, title, reads, changed):
    """a board seen in `view` ('side': the face to the right; 'front': facing it; 'top': from above, the face
    to the right), turned by ang degrees in the picture plane; its axes, gravity, and what each axis reads"""
    ax.set_aspect("equal")
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.45, 1.35)
    ax.axis("off")
    ax.set_title(title, fontsize=13, color=INK, pad=2)
    r = np.radians(ang)
    R = np.array([[np.cos(r), -np.sin(r)], [np.sin(r), np.cos(r)]])
    c = np.array([-0.35, 0.05])
    w = {"side": 0.09, "front": 0.32, "top": 0.09}[view]
    half = np.array([[w, 0.7], [-w, 0.7], [-w, -0.7], [w, -0.7]])
    if ang:   # where it was at rest
        ax.add_patch(Polygon(c + half, closed=True, fc="none", ec="#B9BFC6", lw=1.1, ls=(0, (3, 2)), zorder=1))
    ax.add_patch(Polygon(c + half @ R.T, closed=True, fc="#DDE1E6", ec="#8A929C", lw=1.2, zorder=2))

    def arrow(vec, col, lab, k=1.22):
        v = R @ np.array(vec)
        ax.add_patch(FancyArrowPatch(tuple(c), tuple(c + v), arrowstyle="-|>", mutation_scale=16, color=col, lw=2.4, zorder=4))
        ax.text(*(c + v * k), lab, color=col, fontsize=13, fontweight="bold", ha="center", va="center", zorder=5)

    def dot(p, col, lab, into, left=False):
        ax.add_patch(plt.Circle(tuple(p), 0.11, fc="white", ec=col, lw=2.0, zorder=5))
        if into:
            for s_ in (1, -1):
                ax.plot([p[0] - 0.07, p[0] + 0.07], [p[1] - 0.07 * s_, p[1] + 0.07 * s_], color=col, lw=1.8, zorder=6)
        else:
            ax.add_patch(plt.Circle(tuple(p), 0.035, color=col, zorder=6))
        ax.text(p[0] + (-0.2 if left else 0.2), p[1], lab, color=col, fontsize=13 if len(lab) < 3 else 10.5,
                fontweight="bold" if len(lab) < 3 else "normal", ha="right" if left else "left", va="center", zorder=6)

    if view == "side":
        arrow((0, -0.85), AX["X"], "X")
        arrow((0.85, 0), AX["Z"], "Z")
        dot(c + R @ np.array([0.33, 0.42]), AX["Y"], "Y", True)
    elif view == "front":
        arrow((0, -0.85), AX["X"], "X")
        arrow((0.85, 0), AX["Y"], "Y")
        dot(c + R @ np.array([-0.62, 0.42]), AX["Z"], "Z", False, left=True)
    else:
        arrow((0.85, 0), AX["Z"], "Z")
        arrow((0, 0.85), AX["Y"], "Y")
        dot(c + R @ np.array([-0.45, -0.42]), AX["X"], "X", True, left=True)
    if view == "top":
        dot(np.array([0.62, -0.85]), INK2, "중력\n(아래로)", True)
    else:
        ax.add_patch(FancyArrowPatch((1.3, 0.8), (1.3, -0.55), arrowstyle="-|>", mutation_scale=16, color=INK2, lw=2.2, zorder=3))
        ax.text(1.3, -0.68, "중력", color=INK2, fontsize=11, ha="center", va="top")
    if ang:
        top = c + R @ np.array([0, 0.7])
        if view == "top":   # a turn about the vertical: the dashed outline is where it was
            ax.text(*(c + np.array([0.42, 0.95])), f"{ang:.0f}°", color=INK2, fontsize=12, ha="center", va="center")
        else:               # the tilt from the vertical, marked at the board's top
            ax.plot([c[0], c[0]], [c[1] + 0.45, c[1] + 1.15], color="#B9BFC6", lw=1.0, ls=(0, (3, 3)))
            th = np.linspace(np.pi / 2, np.pi / 2 + r, 20)
            ax.plot(c[0] + 1.0 * np.cos(th), c[1] + 1.0 * np.sin(th), color=INK2, lw=1.3)
            ax.text(c[0] - 0.42, c[1] + 1.12, f"{ang:.0f}°", color=INK2, fontsize=12, ha="center", va="center")
    for i, (k, v) in enumerate(reads):
        ax.text([0.02, 0.37, 0.73][i], 0.0, f"{k} {v}", transform=ax.transAxes, color=AX[k], fontsize=12.5, ha="left", va="bottom",
                fontweight="bold" if k in changed else "normal",
                bbox=dict(boxstyle="round,pad=0.25", fc="#FDE9DF" if k in changed else "white", ec="none"))


def principle(out):
    fig, axs = plt.subplots(1, 4, figsize=(12.1, 2.95))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.90, bottom=0.02, wspace=0.1)
    s10, c10 = np.sin(np.radians(10)), np.cos(np.radians(10))
    board(axs[0], 0, "side", "쉴 때 (옆에서, 얼굴은 오른쪽)", [("X", "−1.000"), ("Y", "0"), ("Z", "0")], "")
    board(axs[1], 10, "side", "끄덕 10° (턱끝이 올라감)", [("X", f"−{c10:.3f}"), ("Y", "0"), ("Z", f"+{s10:.3f}")], "XZ")
    board(axs[2], 10, "front", "갸우뚱 10° (앞에서 봄)", [("X", f"−{c10:.3f}"), ("Y", f"+{s10:.3f}"), ("Z", "0")], "XY")
    board(axs[3], 10, "top", "도리도리 10° (위에서 봄)", [("X", "−1.000"), ("Y", "0"), ("Z", "0")], "")
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- the recording
def measured(d, out):
    t, raw, mb = np.array(d["t"]), np.array(d["raw_g"]), np.array(d["measured"])
    fig, axs = plt.subplots(1, 2, figsize=(12.1, 3.65), gridspec_kw=dict(width_ratios=[1, 1.25]))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.80, bottom=0.17, wspace=0.2)
    for j, k in enumerate("XYZ"):
        axs[0].plot(t, raw[:, j], color=AX[k], lw=1.5, label=f"{k}축")
        axs[1].plot(t, mb[:, j], color=AX[k], lw=1.8)
    for ax in axs:
        phones(ax, d["phones"])
        timeaxis(ax, t)
    axs[0].set_ylim(-1.25, 0.45)
    axs[0].set_ylabel("읽기 (g)")
    axs[0].set_title("원래 읽기: 중력 1 g가 대부분 X축에", loc="left", pad=22)
    axs[1].set_ylabel("0.3–2 Hz (mg)")
    axs[1].set_title("0.3–2 Hz만 남기면: 기울기 변화", loc="left", pad=22)
    # a 1 deg scale bar
    x = t[-1] - 0.1
    y0 = -100
    axs[1].plot([x, x], [y0, y0 + MG_PER_DEG], color=INK, lw=4, solid_capstyle="butt")
    axs[1].text(x - 0.05, y0 + MG_PER_DEG / 2, f"1° 기울면 {MG_PER_DEG:.1f} mg", ha="right", va="center", fontsize=11.5, color=INK)
    j = int(np.argmin(mb[:, 2]))
    axs[1].annotate(f"Z {mb[j, 2]:.0f} mg ≈ {np.degrees(np.arcsin(-mb[j, 2] / 1000)):.1f}°", (t[j], mb[j, 2]), xytext=(t[j] + 0.22, mb[j, 2] + 8),
                    fontsize=11.5, color=AX["Z"], va="center", arrowprops=dict(arrowstyle="-", color=AX["Z"], lw=1))
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper right", ncol=3, bbox_to_anchor=(0.99, 1.0), fontsize=12)
    fig.savefig(out, dpi=200)
    plt.close(fig)


# ---------------------------------------------------------------- articulators -> angles
def angles(d, out):
    t = np.array(d["t"])
    art = {k: np.array(v) for k, v in d["artic"].items()}
    kd = {k: np.array(v) for k, v in d["kin_deg"].items()}
    before = kd["turn_before"] - kd["turn_before"][0]
    total = kd["turn_after"] - kd["turn_after"][0]
    fitted = total - before
    roll = kd["roll_after"] - kd["roll_after"][0]
    fig, axs = plt.subplots(1, 3, figsize=(12.1, 3.7), gridspec_kw=dict(width_ratios=[1.15, 1, 1]))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.70, bottom=0.17, wspace=0.27)
    for k, lab, col in (("jaw", "턱 jaw", "#8E5BD9"), ("lipAp", "입 벌림 lipAp", "#D1495B"),
                        ("lipProt", "입술 내밈 lipProt", "#2E9E5B"), ("tbX", "혀 몸통 앞뒤 tbX", "#2F6FD0")):
        axs[0].plot(t, art[k] - art[k][0], color=col, lw=2, label=lab)
    axs[0].set_ylabel("말 시작 전 대비 (cm)")
    axs[0].set_title("① 조음값", loc="left", pad=22)
    axs[0].legend(loc="upper left", bbox_to_anchor=(0.0, 1.55), ncol=2, fontsize=10.5, handlelength=1.4, columnspacing=0.8)
    axs[1].plot(t, before, color=OLD, lw=2, label="기존 (턱·입술)")
    axs[1].plot(t, fitted, color=MEAS, lw=2, ls=(0, (4, 2)), label="보정")
    axs[1].plot(t, total, color=MODEL, lw=2.6, label="합")
    axs[1].set_title("② 끄덕 각도 (+ = 턱끝이 올라감)", loc="left", pad=22)
    axs[1].legend(loc="upper left", bbox_to_anchor=(0.0, 1.55), ncol=3, fontsize=10.5, handlelength=1.4, columnspacing=0.8)
    axs[2].plot(t, roll, color=MODEL, lw=2.6, label="보정 (= 합, 기존은 0)")
    axs[2].set_title("③ 갸우뚱 각도 (+ = 오른쪽으로)", loc="left", pad=22)
    axs[2].legend(loc="upper left", bbox_to_anchor=(0.0, 1.55), ncol=1, fontsize=10.5, handlelength=1.4)
    lo = min(before.min(), fitted.min(), total.min(), roll.min()) - 0.4
    hi = max(before.max(), fitted.max(), total.max(), roll.max()) + 0.4
    for ax in axs[1:]:
        ax.set_ylim(lo, hi)
        ax.set_ylabel("말 시작 전 대비 (°)")
        ax.axhline(0, color="#B9BFC6", lw=1)
    for ax in axs:
        phones(ax, d["phones"])
        timeaxis(ax, t)
    fig.savefig(out, dpi=200)
    plt.close(fig)
    return dict(before=(before.min(), before.max()), fitted=(fitted.min(), fitted.max()), total=(total.min(), total.max()),
                roll=(roll.min(), roll.max()))


# ---------------------------------------------------------------- per axis
def per_axis(d, out, lines, titles):
    t = np.array(d["t"])
    data = {k: np.array(d[k]) for k, *_ in lines}
    lo = min(v.min() for v in data.values()) - 8
    hi = max(v.max() for v in data.values()) + 8
    fig, axs = plt.subplots(1, 3, figsize=(12.1, 3.75), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.74, bottom=0.17, wspace=0.08)
    for j, (ax, k) in enumerate(zip(axs, "XYZ")):
        phones(ax, d["phones"])
        for key, lab, col, lw, ls in lines:
            ax.plot(t, data[key][:, j], color=col, lw=lw, ls=ls, label=lab)
        ax.set_title(f"{d['sensor']} {AXNAME[k]}\n{titles[j]}", loc="left", pad=20, fontsize=12)
        timeaxis(ax, t)
        ax.set_ylim(lo, hi)
    axs[0].set_ylabel("0.3–2 Hz (mg)")
    fig.legend(*axs[0].get_legend_handles_labels(), loc="upper right", ncol=len(lines), bbox_to_anchor=(0.99, 1.0), fontsize=12)
    fig.savefig(out, dpi=200)
    plt.close(fig)


def r2(a, b):
    return 1 - ((a - b) ** 2).sum() / (a ** 2).sum()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("json", nargs="?", default=os.path.join(CACHE, "tilt_example_LTG_s6_1_S1.json"))
    p.add_argument("--out", default=os.path.join(CACHE, "figs_tilt"))
    a = p.parse_args()
    d = json.load(open(a.json, encoding="utf-8"))
    os.makedirs(a.out, exist_ok=True)
    principle(os.path.join(a.out, "principle.png"))
    measured(d, os.path.join(a.out, "measured.png"))
    rng = angles(d, os.path.join(a.out, "angles.png"))
    m, b, af, res, pr = (np.array(d[k]) for k in ("measured", "before", "after", "residual", "predicted"))
    rms = lambda x: np.sqrt((x ** 2).mean(0))  # noqa: E731
    per_axis(d, os.path.join(a.out, "residual.png"),
             [("residual", "남은 몫 = 실측 − 이전 모델", INK, 1.6, "-"), ("predicted", "보정이 예측한 변화", MODEL, 2.4, "-")],
             [f"남은 몫 {rms(res)[j]:.0f} mg · 예측 {rms(pr)[j]:.0f} mg (RMS)" for j in range(3)])
    per_axis(d, os.path.join(a.out, "after.png"),
             [("measured", "실측", MEAS, 1.8, "-"), ("before", "이전 모델", OLD, 1.8, "-"), ("after", "기울기 보정 후", MODEL, 2.4, "-")],
             [f"R² {100 * r2(m[:, j], b[:, j]):.0f} → {100 * r2(m[:, j], af[:, j]):.0f} %" for j in range(3)])
    print("angles (deg, from rest):", {k: tuple(round(float(x), 2) for x in v) for k, v in rng.items()})
    print("RMS mg  measured", rms(m).round(1), "before", rms(b).round(1), "after", rms(af).round(1),
          "residual", rms(res).round(1), "predicted", rms(pr).round(1))
    print("R2 % per axis before", [round(100 * r2(m[:, j], b[:, j]), 1) for j in range(3)],
          "after", [round(100 * r2(m[:, j], af[:, j]), 1) for j in range(3)])
    print("wrote", a.out)


if __name__ == "__main__":
    main()
