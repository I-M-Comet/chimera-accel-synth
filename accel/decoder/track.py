"""The decoder runs in Weights & Biases, project chimera-accel-synth (accel/decoder/README.md).

train.py --wandb writes a run here as it trains; this script sends the finished ones that are not there yet, from
their result files. One training is one run, grouped by condition ("a25 synth_new"), so the project's charts show
each condition's mean over people and sessions.

Sent: the condition and the training's settings, the person as P1-P5 (common.PEOPLE's order, not their initials), the test session, the seed,
the loss, and the scores. Not sent: signals, words, code, git, or this computer's name and user.
The account's default team gets it; another with the environment variable WANDB_ENTITY.
    python accel/decoder/track.py [--unit viseme] [--tests 2 3 4 5]
--unit is the folder in <results>/decoder/runs: viseme_0.3-2Hz for a band's runs."""
import argparse
import glob
import json
import os

import numpy as np

from common import FULL, OUT, PEOPLE, STEPS

PROJECT = "chimera-accel-synth"


def start(cfg, project=PROJECT, entity=None, mode="online", tags=()):
    """a run for one training; cfg: person, test, cond, share, seed, unit, steps, trials, and since the bands also
    band, the other settings, and variant: those not at their defaults (train.py's variant()), for the names"""
    import wandb
    os.makedirs(OUT, exist_ok=True)
    who = f"P{PEOPLE.index(cfg['person']) + 1}"
    group = cfg["cond"] if cfg["cond"] in FULL else f"a{cfg['share']} {cfg['cond']}"
    if cfg["unit"] != "viseme":
        group += f" {cfg['unit']}"
    if cfg["steps"] != STEPS:
        group += f" {cfg['steps']} steps"
    group = " ".join([group, *cfg.get("variant", [])])
    if cfg["test"] == 6:                                    # the pilot's session, out of the main comparison's means
        group = f"pilot {group}"
    return wandb.init(project=project, entity=entity, mode=mode, tags=list(tags), dir=OUT, group=group, name=name(cfg), config={**cfg, "person": who, "condition": group},
                      settings=wandb.Settings(disable_git=True, disable_code=True, disable_job_creation=True, x_disable_meta=True,
                                              x_disable_machine_info=True, console="off", silent=True))


def name(cfg):
    share = "" if cfg["cond"] in FULL else f"_a{cfg['share']}"
    unit = "".join(f"_{v}" for v in ([] if cfg["unit"] == "viseme" else [cfg["unit"]]) + cfg.get("variant", []))
    return f"P{PEOPLE.index(cfg['person']) + 1}_s{cfg['test']}_{cfg['cond']}{share}{unit}_seed{cfg['seed']}_{cfg['steps']}"


def scores(out):
    """%, of train.py's result: new (the test session's words) and session 7's, trained on recorded or not"""
    sets = dict(new=out["words"]["new"], again_recorded=[r for r in out["words"]["again"] if r["recorded"]],
                again_not_recorded=[r for r in out["words"]["again"] if not r["recorded"]])
    res = {}
    for k, rows in sets.items():
        if rows:
            res[f"{k}/PER"] = 100 * float(np.mean([r["distance"] / r["length"] for r in rows]))
            res[f"{k}/word_of_600"] = 100 * float(np.mean([r["all600"] for r in rows]))
            res[f"{k}/word_of_100"] = 100 * float(np.mean([r["own100"] for r in rows]))
    return res


def finish(run, out):
    run.summary.update({**scores(out), "seconds": out["seconds"]})
    run.finish()


def main():
    import wandb
    p = argparse.ArgumentParser()
    p.add_argument("--unit", default="viseme")
    p.add_argument("--tests", type=int, nargs="+", default=[])
    a = p.parse_args()
    api = wandb.Api()
    path = f"{os.environ.get('WANDB_ENTITY') or api.default_entity}/{PROJECT}"
    try:
        there = {r.name for r in api.runs(path) if r.state in ("finished", "running")}
    except (ValueError, wandb.errors.CommError):            # no such project yet: the first run makes it
        there = set()
    sent = 0
    for f in sorted(glob.glob(f"{OUT}/runs/{a.unit}/*.json")):
        with open(f, encoding="utf-8") as h:
            out = json.load(h)
        cfg = {k: v for k, v in out.items() if k not in ("seconds", "loss", "new", "again", "words")}
        if name(cfg) in there or (a.tests and out["test"] not in a.tests):
            continue
        run = start(cfg)
        for i, v in enumerate(out["loss"], 1):
            run.log({"loss": v}, step=i * (out["steps"] // len(out["loss"])))
        finish(run, out)
        sent += 1
        print(f"{sent}: {name(cfg)}", flush=True)
    print(f"{sent} runs sent, {len(there)} there before -> https://wandb.ai/{path}")


if __name__ == "__main__":
    main()
