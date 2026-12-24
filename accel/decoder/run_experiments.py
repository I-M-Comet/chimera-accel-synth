"""Several decoder trainings from a TOML file, and their comparison (as the decoder project's run_experiments.py).

    python accel/decoder/run_experiments.py --config accel/decoder/configs/bands.toml [--dry_run | --summary]
        [--only 0.3-2 0.3-7] [--part 0/2]
    python accel/decoder/run_experiments.py --list_args

Every key is one of train.py's options, in whichever section ([experiment] [filter] [train] [logging]); each
[[conditions]] has a name and what it changes. [experiment] baseline: the condition the table's differences are from.
All conditions are checked before the first training. Runs that are there are skipped, so the same command goes on
after a stop.

The table (%): PER (lower is better), the word right among the 600 and among the session's 100, the mean over people
and test sessions; new: the test session's words, again: session 7's. A difference is over the runs both conditions
have, with a 95 % interval from drawing the people and the sessions again.
-> <results>/decoder/<config's name>.csv"""
import argparse
import difflib
import json
import os

import numpy as np
import pandas as pd

import train
from common import FULL, OUT

try:
    import tomllib                                          # Python 3.11
except ModuleNotFoundError:
    import tomli as tomllib

SECTIONS = ["experiment", "filter", "train", "logging"]
OWN = {"experiment": {"baseline"}, "conditions": {"name", "enabled"}}   # this script's keys, not train.py's
MEASURES = ["per", "all600", "own100"]


def stop(text):
    raise SystemExit(f"[설정 오류] {text}")


def known(keys, valid, where):
    for k in keys:
        if k not in valid:
            near = difflib.get_close_matches(k, list(valid), n=1)
            stop(f"{where}의 '{k}'는 없는 이름입니다" + (f" (혹시 '{near[0]}'?)" if near else "") + ". 전체 목록: --list_args")


def options(params, where):
    """train.py's options from TOML values, checked by its own parser"""
    argv = []
    for k, v in params.items():
        if isinstance(v, bool) or k == "wandb":
            argv += [f"--{k}"] * bool(v)
        else:
            argv += [f"--{k}", *map(str, v if isinstance(v, list) else [v])]
    try:
        return train.check(train.parser().parse_args(argv))
    except (SystemExit, ValueError) as e:
        stop(f"{where}: {e if isinstance(e, ValueError) else '위 메시지의 값을 고쳐 주세요'}")


def load(path, only=None, part="0/1"):
    """[(condition's name, its options)], and the baseline's name"""
    if not os.path.isfile(path):
        stop(f"설정 파일이 없습니다: {path}")
    with open(path, "rb") as f:
        try:
            cfg = tomllib.load(f)
        except tomllib.TOMLDecodeError as e:
            stop(f"{path}: {e}")
    args = {x.dest for x in train.parser()._actions} - {"help", "part"}
    known(cfg, SECTIONS + ["conditions"], "설정 파일")
    common, own = {}, {}
    for s in SECTIONS:
        known(cfg.get(s, {}), args | OWN.get(s, set()), f"[{s}]")
        for k, v in cfg.get(s, {}).items():
            (own if k in OWN.get(s, ()) else common)[k] = v
    plan = []
    for i, c in enumerate(cfg.get("conditions", []), 1):
        known(c, args | OWN["conditions"], f"{i}번째 [[conditions]]")
        if "name" not in c:
            stop(f"{i}번째 [[conditions]]에 name이 없습니다")
        if c.get("enabled", True):
            o = options({**common, **{k: v for k, v in c.items() if k not in OWN["conditions"]}}, f"조건 '{c['name']}'")
            o.part = part
            plan.append((c["name"], o))
    names, folders = [n for n, _ in plan], [train.folder(o) for _, o in plan]
    if not plan:
        stop("돌릴 [[conditions]]가 없습니다")
    if len(set(names)) < len(names) or len(set(folders)) < len(folders):
        stop(f"이름이나 설정이 같은 조건이 있습니다: {[(n, os.path.basename(f)) for n, f in zip(names, folders)]}")
    base = own.get("baseline", names[0])
    if base not in names:
        stop(f"baseline '{base}'가 돌릴 조건에 없습니다: {names}")
    if only:
        known(only, names, "--only")
    return [(n, o) for n, o in plan if not only or n in only or n == base], base


def cells(plan):
    """a row per finished run and set of words"""
    out = []
    for name, o in plan:
        for seed, test, person, cond, share, path in train.runs(o):
            if os.path.exists(path):
                with open(path, encoding="utf-8") as f:
                    r = json.load(f)
                for words in ("new", "again"):
                    out.append(dict(words=words, train=cond if cond in FULL else f"{cond} {share} %", name=name, person=person,
                                    test=test, seed=seed, **{m: 100 * r[words][m] for m in MEASURES}))
    return pd.DataFrame(out)


def interval(d, draws=10000):
    """95 % of the mean of d (a series by person, test) when the people and the sessions are drawn again"""
    t = d.groupby(["person", "test"]).mean().unstack("test")
    x, rng = t.to_numpy(), np.random.default_rng(0)
    p, s = (rng.integers(n, size=(draws, n)) for n in x.shape)
    return np.nanpercentile(np.nanmean(x[p[:, :, None], s[:, None, :]], axis=(1, 2)), [2.5, 97.5])


def compare(D, names, base):
    """per words, training set and condition: the means, and the differences from base"""
    out = []
    for (words, tr), d in D.groupby(["words", "train"], sort=False):
        by = {n: x.set_index(["person", "test", "seed"])[MEASURES] for n, x in d.groupby("name")}
        for n in [n for n in names if n in by]:
            row = dict(words=words, train=tr, name=n, runs=len(by[n]), **by[n].mean())
            diff = (by[n] - by[base]).dropna() if n != base and base in by else []
            if len(diff):
                row["pairs"] = len(diff)
                for m in MEASURES:
                    lo, hi = interval(diff[m])
                    better = diff[m] < 0 if m == "per" else diff[m] > 0
                    row |= {f"{m}_diff": diff[m].mean(), f"{m}_lo": lo, f"{m}_hi": hi, f"{m}_better": int(better.sum())}
            out.append(row)
    return pd.DataFrame(out)


def show(plan, base, path):
    D = cells(plan)
    if D.empty:
        print("끝난 학습이 없습니다")
        return
    T = compare(D, [n for n, _ in plan], base)
    label = dict(per="PER", all600="600단어 중 1위", own100="100단어 중 1위")
    for (words, tr), t in T.groupby(["words", "train"], sort=False):
        print(f"\n{'새 단어 (테스트 세션)' if words == 'new' else '세션 7 (세션 1 단어를 다시 말한 것)'}, {tr}, %")
        for r in t.to_dict("records"):
            print(f"  {r['name']:<10} 학습 {r['runs']:>3}번 | " + " | ".join(f"{label[m]} {r[m]:5.1f}" for m in MEASURES))
        if "pairs" in t:
            print(f"  '{base}'와의 차이 (%p, [사람과 세션을 다시 뽑은 95 % 구간], 좋아진 수/짝)")
            for r in t.dropna(subset=["pairs"]).to_dict("records"):
                print(f"  {r['name']:<10} " + " | ".join(
                    f"{label[m]} {r[m + '_diff']:+5.1f} [{r[m + '_lo']:+.1f}, {r[m + '_hi']:+.1f}] {r[m + '_better']:.0f}/{r['pairs']:.0f}"
                    for m in MEASURES))
    T.to_csv(path, index=False, encoding="utf-8-sig")
    print(f"\n-> {path}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", help="configs/*.toml")
    p.add_argument("--only", nargs="+", help="these conditions (by name), and the baseline")
    p.add_argument("--part", default="0/1", help="i/n: this process takes every n-th run from the i-th")
    p.add_argument("--dry_run", action="store_true", help="say what would be trained")
    p.add_argument("--summary", action="store_true", help="the table of what is there, no training")
    p.add_argument("--list_args", action="store_true", help="every key a TOML file can have")
    a = p.parse_args()
    if a.list_args:
        print(train.parser().format_help())
        return
    if not a.config:
        p.error("--config accel/decoder/configs/bands.toml")
    plan, base = load(a.config, a.only, a.part)
    left = 0
    for name, o in plan:
        runs = train.runs(o)
        done = sum(os.path.exists(r[-1]) for r in runs)
        left += len(runs) - done
        print(f"{name:<10} {train.band_name(o) or '필터 없음':<10} {done:>3}/{len(runs)} 끝남 | {train.folder(o)}"
              + (f" | wandb {o.wandb_project} ({o.wandb_mode})" if o.wandb else ""))
    print(f"남은 학습 {left}번", flush=True)
    if a.dry_run:
        return
    if not a.summary:
        for name, o in plan:
            train.go(o)
    show(plan, base, f"{OUT}/{os.path.splitext(os.path.basename(a.config))[0]}.csv")


if __name__ == "__main__":
    main()
