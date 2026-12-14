"""Each person's own board tilt against the shared one, on the recordings (docs/accel.md 14.8).

    python accel/tools/gyrofit/tilt_person.py                       # score every word trial, per-person figures
    python accel/tools/gyrofit/tilt_person.py --view [--subject LTG] [--session 6] [--number 1] [--band LO HI] [--save PNG]

Three syntheses of every word, each on the recording's clock (compare_lip's timing) and turned onto the
recording's boards by the trial's gravity alignment R, as fit_tilt12.py does:
  before  results/synth/male_lip            the model without the fitted tilt
  shared  results/synth/male_tilt           + the tilt shared by the five people (articTilt.generated.json)
  own     results/synth/male_tilt_<person>  + that person's own tilt (fit_tilt12.py's articTilt_<person>.json,
                                            synth-batch.ts --tilt-table; fitted on their sessions 1-5)

Scoring (default): per word trial and sensor, R^2 of the measured 0.3-2 Hz band (the three axes together)
for each -> <results>/gyrofit/tilt_person.csv, a summary printed (energy-weighted, as fit_tilt12), and per
person in <results>/gyrofit/figs_person/: <person>_r2.png (R^2 per sensor: sessions 1-5 fitted on,
6 new words, 7 the words of 1-5 again), <person>_gains.png (the person's gains against the shared ones,
as degrees over each articulator's usual span) and <person>_s<session>_<number>.png for --examples.

--view: one person's trial, 5 sensors x 3 axes: measured, before, shared, own (0.3-2 Hz, or --band),
each row's R^2 in its title. A window to step through that person's trials (arrows, the person
buttons, session and trial boxes); --save draws to a file instead."""
import argparse, json, os, sys
import numpy as np
import pandas as pd

from paths import RESULTS, CACHE  # noqa: E402  (puts accel/tools on the path)
import compare as C  # noqa: E402

import matplotlib.pyplot as plt  # noqa: E402  (compare.py set the Agg backend; --view switches back)
from matplotlib.lines import Line2D  # noqa: E402

FS = 111.0
LO, HI = 0.3, 2.0
SENS = ["S1", "S2", "S3", "S4", "S5"]
SNAME = {"S1": "S1 윗입술 위", "S2": "S2 입꼬리 옆", "S3": "S3 아랫입술-턱끝", "S4": "S4 아래턱 하연", "S5": "S5 턱끝-설골"}
AXN = ["X축 (피부를 따라 아래)", "Y축 (커넥터 쪽)", "Z축 (피부 법선)"]
MODELS = ["before", "shared", "own"]
LABEL = {"meas": "실측", "before": "이전 모델", "shared": "공용 보정", "own": "본인 보정"}
COLOR = {"meas": "#2F6FD0", "before": "#A3A9B1", "shared": "#F47230", "own": "#8E5BD9"}
STYLE = {"meas": dict(lw=1.8), "before": dict(lw=1.1), "shared": dict(lw=1.4, ls=(0, (4, 2))), "own": dict(lw=1.7)}
INK, INK2, SHADE = "#1B2430", "#5A6472", "#E9ECEF"
SHARED = json.load(open(os.path.join(os.path.dirname(__file__), "..", "..", "src", "articTilt.generated.json"), encoding="utf-8"))
CAND = SHARED["articulators"]
FIGS = f"{CACHE}/figs_person"


def style():
    plt.rcParams.update({"font.family": ["Malgun Gothic", "DejaVu Sans"], "axes.unicode_minus": False, "font.size": 9,
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#C8CDD3",
                         "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                         "axes.grid": True, "grid.color": "#EEF0F2", "grid.linewidth": 0.6})


def r2(meas, model):
    return 1.0 - float(((meas - model) ** 2).sum() / (meas ** 2).sum())


def pooled(d, col):
    """energy-weighted R^2 of a group of trials (the R^2 of their measured energy together)"""
    return 1.0 - float(((1.0 - d[col]) * d.energy).sum() / d.energy.sum())


class Trials:
    """the word trials (prep_artic.npz: the measured acceleration with glitches replaced, the fit's
    window) and the three syntheses on each trial's clock"""

    def __init__(self):
        z = np.load(os.path.join(CACHE, "prep_artic.npz"), allow_pickle=True)
        self.acc, self.reg, self.trial, self.subj, self.sess, self.content, lens = (
            z[k] for k in ("acc", "reg", "trial", "subj", "sess", "content", "lens"))
        self.keys = list(z["keys"])
        self.offs = np.r_[0, np.cumsum(lens)]
        self.meta = np.load(os.path.join(CACHE, "meas.npz"), allow_pickle=True)["meta"]
        tri = pd.read_csv(f"{RESULTS}/compare_lip/trials.csv")
        self.tri = tri[tri.kind == "word"].drop_duplicates(["subject", "session", "number"]).set_index(["subject", "session", "number"])
        self.people = sorted(set(self.subj))
        self.rates = {}
        self.where = {(self.meta[i][0], int(self.meta[i][1]), int(self.meta[i][2])): i for i in range(len(lens))}

    def synth(self, name):
        if name not in self.rates:
            folder = f"{RESULTS}/synth/{name}"
            if not os.path.exists(f"{folder}/index.json"):
                sys.exit(f"no {folder}: synth-batch.ts --tilt-table <results>/gyrofit/articTilt_<person>.json --out {folder} (docs/accel.md 14.8)")
            self.rates[name] = C.Rates([folder], FS, (0.3, 20.0), 0.3, 0.3)
        return self.rates[name]

    def folder(self, model, person):
        return {"before": "male_lip", "shared": "male_tilt", "own": f"male_tilt_{person}"}[model]

    def get(self, i, band=(LO, HI), phones=False):
        """(t [n] s, measured [n, 5, 3] mg, {model: [n, 5, 3] mg}, phones [(label, t0, t1)], meta) in the fit's window"""
        s_, se, num, cont = self.meta[i][0], int(self.meta[i][1]), int(self.meta[i][2]), self.meta[i][3]
        assert (s_, se, cont) == (self.subj[i], self.sess[i], self.content[i])
        a_raw = self.acc[self.offs[i]:self.offs[i + 1]].astype(float)
        n = len(a_raw)
        gm = C.gravity_dirs(a_raw)
        tr = self.tri.loc[(s_, se, num)]
        m0, m1 = int(round(tr.meas_start_s * FS)), int(round(tr.meas_end_s * FS))
        l0, l1 = self.trial[i]
        out, tau, one = {}, None, None
        for m in MODELS:
            rates = self.synth(self.folder(m, s_))
            o, nat, s0, s1 = rates.pick(cont, m1 - m0)
            R = np.array([C.rot_between(g, h) for g, h in zip(C.gravity_dirs(nat), gm)])
            k = (m1 - m0) / max(1, s1 - s0) * tr.fit_scale
            cs, cb = (s0 + s1) / 2 / FS, (m0 + m1) / 2 / FS
            tau = cs + (np.arange(n) / FS - cb - tr.fit_shift_s) / k
            y = np.einsum("tsc,sdc->tsd", o.readings(cont, tau, k), R)
            out[m] = C.bandpass(y, FS, *band)[l0:l1] * 1000.0
            one = o
        meas = C.bandpass(a_raw, FS, *band)[l0:l1] * 1000.0
        t = np.arange(l0, l1) / FS
        spans = []
        if phones:
            ph = pd.read_csv(os.path.join(one.folder, one.index["items"][cont]["file"]), keep_default_na=False)
            T = one.paths(cont)[0]
            pt, pl = ph.time_s.to_numpy(), ph.phone.astype(str).to_numpy()
            lab = np.array([pl[int(np.argmin(np.abs(pt - x)))] if 0 <= x <= T else "" for x in tau[l0:l1]])
            j = 0
            while j < len(lab):
                k2 = j
                while k2 + 1 < len(lab) and lab[k2 + 1] == lab[j]:
                    k2 += 1
                if lab[j]:
                    spans.append((lab[j], float(t[j]), float(t[k2])))
                j = k2 + 1
        info = dict(subject=s_, session=se, number=num, content=cont, transcription=one.transcription(cont))
        return t, meas, out, spans, info


# ---------------------------------------------------------------- scoring and the per-person figures

def score(T):
    rows = []
    for i in range(len(T.meta)):
        _, meas, mod, _, info = T.get(i)
        for s, sn in enumerate(SENS):
            m = meas[:, s]
            rows.append(dict(subject=info["subject"], session=info["session"], number=info["number"], content=info["content"],
                             sensor=sn, energy=float((m ** 2).sum()), **{k: r2(m, mod[k][:, s]) for k in MODELS}))
        if i % 500 == 0:
            print(f"{i} / {len(T.meta)} trials", flush=True)
    return pd.DataFrame(rows)


GROUPS = [("1–5", "세션 1–5 (맞춤에 씀)", lambda s: s <= 5), ("6", "세션 6 (새 단어)", lambda s: s == 6), ("7", "세션 7 (세션 1–5의 단어 다시)", lambda s: s == 7)]


def summary(D):
    rows = []
    for (p, sn), d in D.groupby(["subject", "sensor"]):
        for g, _, sel in GROUPS:
            e = d[sel(d.session)]
            rows.append(dict(subject=p, sensor=sn, sessions=g, trials=len(e), **{k: pooled(e, k) for k in MODELS},
                             own_over_shared=float((e.own > e.shared).mean())))
    return pd.DataFrame(rows)


def plot_r2(S, person, path):
    fig, axs = plt.subplots(1, 3, figsize=(13.5, 4.1), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.80, bottom=0.12, wspace=0.08)
    s = S[S.subject == person]
    lo = min(-0.05, float(s[MODELS].min().min()) - 0.05)
    w = 0.26
    for ax, (g, name, _) in zip(axs, GROUPS):
        e = s[s.sessions == g].set_index("sensor").loc[SENS]
        x = np.arange(len(SENS))
        for j, m in enumerate(MODELS):
            v = e[m].to_numpy() * 100
            ax.bar(x + (j - 1) * w, v, w * 0.92, color=COLOR[m], label=LABEL[m], zorder=2)
            for xi, vi in zip(x + (j - 1) * w, v):
                ax.text(xi, vi + (1.2 if vi >= 0 else -1.2), f"{vi:.0f}", ha="center", va="bottom" if vi >= 0 else "top",
                        fontsize=7.5, color=INK2)
        ax.axhline(0, color="#8A929C", lw=0.8, zorder=3)
        ax.set_xticks(x, SENS)
        ax.set_title(f"{name}: {int(e.trials.iloc[0])}시행", fontsize=10.5, color=INK, loc="left")
        ax.grid(axis="x", visible=False)
        ax.set_ylim(lo * 100, 100 * max(0.75, float(s[MODELS].max().max()) + 0.12))
    axs[0].set_ylabel("R² (%) — 기울기 대역 0.3–2 Hz")
    fig.suptitle(f"{person}: 다시 합성한 신호가 실측 기울기를 설명하는 몫 (세 축 합, 에너지 가중)", x=0.06, ha="left", fontsize=12.5,
                 color=INK, fontweight="bold", y=0.985)
    fig.legend(handles=[Line2D([], [], color=COLOR[m], lw=7) for m in MODELS], labels=[LABEL[m] for m in MODELS],
               loc="upper right", bbox_to_anchor=(0.99, 0.985), ncol=3, frameon=False, fontsize=10)
    fig.text(0.06, 0.885, "이전 모델 = 맞춘 기울기 없음 · 공용 보정 = 다섯 명이 함께 쓰는 계수 · 본인 보정 = 이 사람의 세션 1–5만으로 맞춘 계수",
             fontsize=9, color=INK2)
    fig.savefig(path, dpi=110)
    plt.close(fig)


def spans_of(T):
    ix = [T.keys.index(k) for k in CAND]
    allw = np.concatenate([T.reg[T.offs[q]:T.offs[q + 1]][T.trial[q][0]:T.trial[q][1]][:, ix] for q in range(len(T.meta))])
    return dict(zip(CAND, np.percentile(allw, 95, axis=0) - np.percentile(allw, 5, axis=0)))


def plot_gains(person, span, path):
    own = json.load(open(f"{CACHE}/articTilt_{person}.json", encoding="utf-8"))
    fig, axs = plt.subplots(2, 5, figsize=(14.5, 7.2), sharey=True)
    fig.subplots_adjust(left=0.095, right=0.995, top=0.86, bottom=0.07, wspace=0.12, hspace=0.32)
    y = np.arange(len(CAND))
    for r, (ax_key, ax_name) in enumerate((("z", "끄덕 (머리 좌우축 z)"), ("x", "갸우뚱 (머리 앞뒤축 x)"))):
        for c, sn in enumerate(SENS):
            ax = axs[r, c]
            sh = np.array([SHARED["sensors"][sn][ax_key][k] * span[k] for k in CAND])
            ow = np.array([own["sensors"][sn][ax_key][k] * span[k] for k in CAND])
            ax.barh(y - 0.2, sh, 0.38, color=COLOR["shared"], zorder=2)
            ax.barh(y + 0.2, ow, 0.38, color=COLOR["own"], zorder=2)
            ax.axvline(0, color="#8A929C", lw=0.8, zorder=3)
            m = max(3.0, float(np.abs(np.r_[sh, ow]).max()) * 1.1)
            ax.set_xlim(-m, m)
            ax.grid(axis="y", visible=False)
            ax.set_title(f"{SNAME[sn]}" if r == 0 else "", fontsize=10, color=INK, loc="left")
            if r == 1:
                ax.set_xlabel("° (계수 × 움직임 폭)")
        axs[r, 0].set_yticks(y, CAND)
        axs[r, 0].invert_yaxis()
        box = axs[r, 0].get_position()
        fig.text(0.012, (box.y0 + box.y1) / 2, ax_name, rotation=90, ha="left", va="center", fontsize=11, color=INK, fontweight="bold")
    fig.suptitle(f"{person}: 본인 계수 vs 공용 계수 (조음값이 보통 폭만큼 움직일 때 기우는 각도)", x=0.012, ha="left", fontsize=12.5,
                 color=INK, fontweight="bold", y=0.985)
    fig.legend(handles=[Line2D([], [], color=COLOR[m], lw=7) for m in ("shared", "own")], labels=[LABEL["shared"], LABEL["own"]],
               loc="upper right", bbox_to_anchor=(0.995, 0.985), ncol=2, frameon=False, fontsize=10)
    fig.text(0.012, 0.925, "막대 = 계수(°/단위) × 그 조음값의 5–95 % 폭. 끄덕 + = 턱끝이 올라가는 쪽, 갸우뚱 + = 오른쪽으로 기우는 쪽",
             fontsize=9, color=INK2)
    fig.savefig(path, dpi=110)
    plt.close(fig)


# ---------------------------------------------------------------- one trial

def draw_trial(fig, axes, T, i, band):
    t, meas, mod, spans, info = T.get(i, band, phones=True)
    for ax in axes.ravel():
        ax.clear()
    lim = 1.08 * max(5.0, float(np.abs(meas).max()), *(float(np.abs(v).max()) for v in mod.values()))
    for s, sn in enumerate(SENS):
        sc = {k: r2(meas[:, s], mod[k][:, s]) for k in MODELS}
        for c in range(3):
            ax = axes[s, c]
            for lab, t0, t1 in spans:
                ax.axvspan(t0, t1, color=SHADE, lw=0, zorder=0)
                if s == 0:
                    ax.text((t0 + t1) / 2, 1.0, lab, transform=ax.get_xaxis_transform(), ha="center", va="bottom", fontsize=8.5, color=INK2)
            for m in MODELS:
                ax.plot(t, mod[m][:, s, c], color=COLOR[m], zorder=2, **STYLE[m])
            ax.plot(t, meas[:, s, c], color=COLOR["meas"], zorder=3, **STYLE["meas"])
            ax.axhline(0, color="#C8CDD3", lw=0.6, zorder=1)
            ax.set_ylim(-lim, lim)
            ax.set_xlim(t[0], t[-1])
            if s < 4:
                ax.tick_params(labelbottom=False)
            if c == 0:
                ax.set_ylabel("mg")
        axes[s, 0].set_title(f"{SNAME[sn]}    R² 이전 {100 * sc['before']:.0f} · 공용 {100 * sc['shared']:.0f} · "
                             f"본인 {100 * sc['own']:.0f} %", loc="left", fontsize=9.5, color=INK, pad=13 if s == 0 else 4)
    for c in range(3):
        axes[4, c].set_xlabel("시간 (s)")
    return info, band


def trial_title(fig, info, band):
    fig.texts[0].set_text(f"{info['subject']} · 세션 {info['session']} · {info['number']}번 “{info['content']}”  /{info['transcription']}/")
    fig.texts[1].set_text(f"{band[0]:g}–{band[1]:g} Hz 대역. 합성은 실측 시간에 맞추고 시행마다 중력 정렬 R로 실측 보드에 돌림. "
                          f"R²는 행의 세 축 합. 회색 칸 = 합성의 음소")


def trial_figure(interactive):
    style()
    fig = plt.figure(figsize=(14.5, 10.6))
    gs = fig.add_gridspec(5, 3, left=0.06, right=0.99, top=0.85, bottom=0.12 if interactive else 0.055, hspace=0.42, wspace=0.12)
    axes = np.array([[fig.add_subplot(gs[r, c]) for c in range(3)] for r in range(5)])
    fig.text(0.01, 0.988, "", ha="left", va="top", fontsize=13, color=INK, fontweight="bold")     # fig.texts[0], [1]: trial_title
    fig.text(0.01, 0.955, "", ha="left", va="top", fontsize=9.5, color=INK2)
    for c in range(3):
        box = axes[0, c].get_position()
        fig.text((box.x0 + box.x1) / 2, 0.905, AXN[c], ha="center", va="bottom", fontsize=10.5, color=INK, fontweight="bold")
    fig.legend(handles=[Line2D([], [], color=COLOR[k], **STYLE[k]) for k in ("meas", *MODELS)],
               labels=[LABEL[k] for k in ("meas", *MODELS)], loc="upper right", bbox_to_anchor=(0.99, 0.995), ncol=4,
               frameon=False, fontsize=10)
    return fig, axes


def save_trial(T, i, band, path):
    fig, axes = trial_figure(False)
    info, band = draw_trial(fig, axes, T, i, band)
    trial_title(fig, info, band)
    fig.savefig(path, dpi=100)
    plt.close(fig)


class Window:
    """one person's trials, stepped through"""

    def __init__(self, T, person, session, number, band):
        from matplotlib.widgets import Button, TextBox
        self.T, self.band, self.person = T, band, person
        self.fig, self.axes = trial_figure(True)
        f = self.fig
        self.b_prev = Button(f.add_axes([0.06, 0.025, 0.065, 0.045]), "◀ 이전", color="#F3F4F6", hovercolor="#E2E6EA")
        self.b_next = Button(f.add_axes([0.13, 0.025, 0.065, 0.045]), "다음 ▶", color="#F3F4F6", hovercolor="#E2E6EA")
        self.box_s = TextBox(f.add_axes([0.255, 0.025, 0.04, 0.045]), "세션 ", initial=str(session))
        self.box_t = TextBox(f.add_axes([0.345, 0.025, 0.045, 0.045]), "번호 ", initial=str(number))
        self.b_go = Button(f.add_axes([0.40, 0.025, 0.045, 0.045]), "이동", color="#FDE6DA", hovercolor="#FBD3BE")
        self.b_people = {q: Button(f.add_axes([0.48 + 0.068 * j, 0.025, 0.062, 0.045]), q, color="#F3F4F6", hovercolor="#E2E6EA")
                         for j, q in enumerate(T.people)}
        self.status = f.text(0.99, 0.012, "", ha="right", va="bottom", fontsize=9, color=INK2)
        self.b_prev.on_clicked(lambda _: self.step(-1))
        self.b_next.on_clicked(lambda _: self.step(1))
        self.b_go.on_clicked(self.go)
        self.box_s.on_submit(self.go)
        self.box_t.on_submit(self.go)
        for q, b in self.b_people.items():
            b.on_clicked(lambda _, q=q: self.pick(q))
        f.canvas.mpl_connect("key_press_event", self._key)
        self._order()
        self.pos = self.order.index((session, number)) if (session, number) in self.order else 0
        self.draw()

    def _order(self):
        self.order = sorted((s, n) for (p, s, n) in self.T.where if p == self.person)
        for q, b in self.b_people.items():   # the shown person's button in the accent
            b.color = "#FDE6DA" if q == self.person else "#F3F4F6"
            b.ax.set_facecolor(b.color)
            b.label.set_fontweight("bold" if q == self.person else "normal")

    def _key(self, ev):
        if self.box_s.capturekeystrokes or self.box_t.capturekeystrokes:
            return
        if ev.key in ("left", "right"):
            self.step(-1 if ev.key == "left" else 1)

    def step(self, d):
        self.pos = (self.pos + d) % len(self.order)
        self.draw()

    def go(self, _=None):
        try:
            key = (int(self.box_s.text), int(self.box_t.text))
        except ValueError:
            return self.say("세션과 번호에 숫자를 넣으세요", "#C0392B")
        if key not in self.order:
            return self.say(f"{self.person}에게 세션 {key[0]} {key[1]}번이 없음", "#C0392B")
        self.pos = self.order.index(key)
        self.draw()

    def pick(self, person):
        here = self.order[self.pos]
        self.person = person
        self._order()
        self.pos = self.order.index(here) if here in self.order else 0
        self.draw()

    def say(self, msg, color=INK2):
        self.status.set_text(msg)
        self.status.set_color(color)
        self.fig.canvas.draw_idle()

    def draw(self):
        s, n = self.order[self.pos]
        self.say("그리는 중…")
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        info, band = draw_trial(self.fig, self.axes, self.T, self.T.where[(self.person, s, n)], self.band)
        trial_title(self.fig, info, band)
        self.box_s.set_val(str(s))
        self.box_t.set_val(str(n))
        self.say(f"{self.pos + 1} / {len(self.order)}  (← → 키로 이동)")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--view", action="store_true", help="one person's trials in a window (or --save)")
    p.add_argument("--subject", default="LTG")
    p.add_argument("--session", type=int, default=6)
    p.add_argument("--number", type=int, default=1)
    p.add_argument("--band", nargs=2, type=float, default=[LO, HI], metavar=("LO", "HI"), help="the band shown (Hz); --view only")
    p.add_argument("--save", metavar="PNG", help="--view: draw the trial to this file instead of a window")
    p.add_argument("--examples", nargs="*", default=["6/1", "6/2", "7/1"], metavar="SESSION/NUMBER",
                   help="scoring: also draw these trials of each person into figs_person")
    p.add_argument("--plots-only", action="store_true", help="scoring: redraw the figures from tilt_person_summary.csv")
    p.add_argument("--backend", default="TkAgg")
    a = p.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    T = Trials()
    band = tuple(a.band)
    if a.view:
        if a.subject not in T.people:
            sys.exit(f"--subject: one of {', '.join(T.people)}")
        if a.save:
            i = T.where.get((a.subject, a.session, a.number))
            if i is None:
                sys.exit(f"no word trial {a.subject} session {a.session} number {a.number}")
            save_trial(T, i, band, a.save)
            print("wrote", a.save)
            return
        plt.switch_backend(a.backend)
        w = Window(T, a.subject, a.session, a.number, band)  # noqa: F841  (the window holds the callbacks)
        plt.show()
        return

    if a.plots_only:
        S = pd.read_csv(f"{CACHE}/tilt_person_summary.csv", dtype={"sessions": str})
    else:
        D = score(T)
        D.to_csv(f"{CACHE}/tilt_person.csv", index=False)
        S = summary(D)
        S.to_csv(f"{CACHE}/tilt_person_summary.csv", index=False)
    pd.set_option("display.width", 200)
    for g, name, _ in GROUPS:
        s = S[S.sessions == g]
        print(f"\nR^2 (%) of the measured 0.3-2 Hz band, resynthesized, {name}")
        t = s.pivot(index="subject", columns="sensor", values=MODELS) * 100
        print(t.round(1).to_string())
        print("mean over people:", {m: dict(zip(SENS, (s.groupby("sensor")[m].mean() * 100).round(1).loc[SENS])) for m in MODELS})
    os.makedirs(FIGS, exist_ok=True)
    style()
    span = spans_of(T)
    for person in T.people:
        plot_r2(S, person, f"{FIGS}/{person}_r2.png")
        plot_gains(person, span, f"{FIGS}/{person}_gains.png")
        for ex in a.examples:
            se, num = (int(v) for v in ex.split("/"))
            i = T.where.get((person, se, num))
            if i is not None:
                save_trial(T, i, (LO, HI), f"{FIGS}/{person}_s{se}_{num}.png")
    print("\nwrote", FIGS if a.plots_only else f"{CACHE}/tilt_person.csv, {CACHE}/tilt_person_summary.csv and {FIGS}")


if __name__ == "__main__":
    main()
