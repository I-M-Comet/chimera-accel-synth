"""
The speaking-rate sweep: compare.py's results with the synthetic said at different engine rates, side
by side. Each run is a compare.py output folder (its trials.csv); label them "<label>=<folder>".

    python accel/tools/rate_sweep.py --run "1=<results>/compare_rate1" --run "0.8=<results>/compare_rate0.8" …
        --run "picked=<results>/compare_rates" --base 1 --out <results>/compare_rates/rate_sweep.png

A label that is a number is a run with that one engine rate (its x in the figure); any other label is a
run that picked the rate per span (a dashed line).

Per run and kind: the trial's mean r over the 15 axes (span on span, fitted) and its null, the linear
re-timing left after the rate (median), the RMS ratio synthetic / measured (median over trials and
axes). Against the --base run, trial by trial: the fitted r's change (mean, share of trials up, and a
Wilcoxon signed-rank p).
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

KEY = ["subject", "kind", "session", "number"]
BLUE, ORANGE, GRAY, INK, INK2 = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666"


def load(folder: str) -> pd.DataFrame:
    d = pd.read_csv(os.path.join(folder, "trials.csv"))
    return d[d.axis != "mag"].copy()


def per_trial(d: pd.DataFrame) -> pd.DataFrame:
    d = d.assign(rms_ratio=d.rms_synth_g / d.rms_meas_g)
    g = d.groupby(KEY)
    out = g[["r", "r_null", "r_fit", "r_null_fit"]].mean()
    out["rms_ratio"] = g.rms_ratio.median()
    out["stretch"] = g.speed_ratio.first()
    out["rate"] = g.synth_rate.first() if "synth_rate" in d else 1.0
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run", action="append", required=True, metavar="LABEL=FOLDER")
    p.add_argument("--base", required=True, help="the label the others are compared against, trial by trial")
    p.add_argument("--out", required=True, help="the figure (png)")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    runs = dict(x.split("=", 1) for x in a.run)
    T = {k: per_trial(load(v)) for k, v in runs.items()}
    base = T[a.base]
    rows = []
    for label, t in T.items():
        for kind in ("word", "sentence"):
            tk = t.xs(kind, level="kind")
            bk = base.xs(kind, level="kind")
            j = tk.join(bk, rsuffix="_b", how="inner")
            diff = j.r_fit - j.r_fit_b
            p_ = wilcoxon(diff).pvalue if label != a.base and len(diff) > 10 and (diff != 0).any() else np.nan
            rows.append(dict(run=label, kind=kind, trials=len(tk), r=tk.r.mean(), r_null=tk.r_null.mean(),
                             r_fit=tk.r_fit.mean(), r_null_fit=tk.r_null_fit.mean(),
                             fit_minus_null=(tk.r_fit - tk.r_null_fit).mean(),
                             stretch_left=tk.stretch.median(), rms_ratio=tk.rms_ratio.median(),
                             vs_base=diff.mean(), vs_base_up=(diff > 0).mean(), vs_base_p=p_))
    S = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 20)
    for kind in ("word", "sentence"):
        print(f"\n== {kind}")
        print(S[S.kind == kind].drop(columns="kind").round({"r": 3, "r_null": 3, "r_fit": 3, "r_null_fit": 3, "fit_minus_null": 3,
                                                            "stretch_left": 2, "rms_ratio": 2, "vs_base": 3, "vs_base_up": 2}).to_string(index=False))
    for label, t in T.items():
        if t.rate.nunique() > 1:
            for kind in ("word", "sentence"):
                rt = t.xs(kind, level="kind").rate.value_counts(normalize=True).sort_index(ascending=False)
                print(f"\n{label}, {kind}: rate picked " + ", ".join(f"{k:g} {v:.0%}" for k, v in rt.items()))
    S.to_csv(os.path.splitext(a.out)[0] + ".csv", index=False)

    # the figure: the fixed rates along x (1 = the stretch run), the picked run as its own marker
    # a label that is a number is that fixed engine rate; any other label is a rate-picked run
    fixed = sorted(((l, float(l)) for l in T if l.replace(".", "", 1).isdigit()), key=lambda x: -x[1])
    picked = [l for l in T if l not in dict(fixed)]
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": "#eeeeee",
                         "axes.edgecolor": "#cccccc", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "legend.frameon": False})
    fig, axs = plt.subplots(2, 3, figsize=(15, 8.5))
    for row, kind in enumerate(("word", "sentence")):
        s = S[S.kind == kind].set_index("run")
        xs = [1 / r for _, r in fixed]
        labs = [l for l, _ in fixed]
        ax = axs[row, 0]
        ax.plot(xs, s.loc[labs, "r_fit"], "-o", color=BLUE, lw=2, ms=6, label="일치 (미세조정)")
        ax.plot(xs, s.loc[labs, "r_null_fit"], "-o", color=GRAY, lw=2, ms=6, label="null (다른 단어)")
        ax.plot(xs, s.loc[labs, "r"], "--o", color=BLUE, lw=1.2, ms=5, alpha=0.6, label="일치 (구간 맞춤만)")
        for l in picked:
            ax.axhline(s.loc[l, "r_fit"], color=ORANGE, lw=1.5, ls=(0, (4, 3)))
            ax.text(xs[-1], s.loc[l, "r_fit"], f"  구간별 속도 선택 {s.loc[l, 'r_fit']:+.3f}", color=INK, va="bottom", ha="right", fontsize=9)
        ax.set_ylabel("시행 평균 r (15축)")
        ax.set_title(f"({'ab'[row]}) {'단어' if kind == 'word' else '문장'}: 상관", loc="left", color=INK, fontsize=11)
        ax.legend(loc="center left", fontsize=9)
        ax = axs[row, 1]
        ax.plot(xs, s.loc[labs, "fit_minus_null"], "-o", color=BLUE, lw=2, ms=6)
        for l in picked:
            ax.axhline(s.loc[l, "fit_minus_null"], color=ORANGE, lw=1.5, ls=(0, (4, 3)))
            ax.text(xs[-1], s.loc[l, "fit_minus_null"], f"  구간별 속도 선택 {s.loc[l, 'fit_minus_null']:+.3f}", color=INK, va="bottom", ha="right", fontsize=9)
        ax.set_ylabel("일치 - null (미세조정)")
        ax.set_ylim(0, max(0.03, 1.25 * float(s["fit_minus_null"].max())))
        ax.set_title("일치가 null보다 높은 만큼", loc="left", color=INK, fontsize=11)
        ax = axs[row, 2]
        ax.plot(xs, s.loc[labs, "rms_ratio"], "-o", color=BLUE, lw=2, ms=6, label="RMS 합성/실측")
        ax.plot(xs, s.loc[labs, "stretch_left"], "-o", color=GRAY, lw=2, ms=6, label="남은 선형 늘임 배율")
        ax.axhline(1, color=GRAY, lw=0.8, ls=":")
        for l in picked:
            ax.axhline(s.loc[l, "rms_ratio"], color=ORANGE, lw=1.5, ls=(0, (4, 3)))
            ax.text(xs[0], s.loc[l, "rms_ratio"], f"구간별 속도 선택: RMS 비 {s.loc[l, 'rms_ratio']:.2f}", color=INK, va="bottom", ha="left", fontsize=9)
        ax.set_title("크기와 남은 늘임 (중앙값)", loc="left", color=INK, fontsize=11)
        ax.legend(loc="upper right", fontsize=9)
    for ax in axs.flat:
        ax.set_xscale("log")
        ax.minorticks_off()
        ax.set_xticks([1 / r for _, r in fixed], [f"{1 / r:.3g}" for _, r in fixed])
    for ax in axs[-1]:
        ax.set_xlabel("엔진에서 늦춘 배율 (1/rate)")
    fig.suptitle("합성 말 속도를 엔진에서 늦춰서 비교. 점: 한 속도로 합성 후 남은 차이는 선형 늘임, 주황 점선: 구간마다 가장 가까운 속도 선택",
                 x=0.01, ha="left", color=INK, fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(a.out, dpi=130)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
