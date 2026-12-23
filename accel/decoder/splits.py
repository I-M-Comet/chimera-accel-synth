"""Which words are said by whom: for each test session (2-6), the 500 training words, the a % of them that keep
their recording, and the label swap of the null (accel/decoder/README.md). The same for the five people.

  real  a % of each training session's words, drawn at random, 25 in 50 in 75
  swap  for the replaced words: whose label each one's synthetic signal takes in the null. A random permutation
        within the words of the same number of visemes, never onto itself or a word of the same visemes. (A word
        with no other of its length joins the next length's.)
Words are numbered 0-599 (session 1-6, 100 each). -> <results>/decoder/splits.json
    python accel/decoder/splits.py"""
import json
import os

import numpy as np

from common import OUT, SHARES, SPLITS, load_words

SEED = 0


def swap_labels(replaced, words, rng):
    """{word: the word whose label it takes}"""
    groups = {}
    for i in replaced:
        groups.setdefault(len(words[i]["viseme"]), []).append(i)
    for n in sorted(groups):
        if n in groups and len(groups[n]) == 1:
            near = min((m for m in groups if m != n), key=lambda m: abs(m - n))
            groups[near] += groups.pop(n)
    out = {}
    for g in groups.values():
        for _ in range(100000):
            p = rng.permutation(g)
            if all(words[i]["viseme"] != words[j]["viseme"] for i, j in zip(g, p)):
                break
        else:
            raise RuntimeError(f"no swap for {[words[i]['word'] for i in g]}")
        out.update({int(i): int(j) for i, j in zip(g, p)})
    return out


def make():
    words = load_words()
    out = {}
    for test in range(2, 7):
        rng = np.random.default_rng([SEED, test])
        train = [i for i, w in enumerate(words) if w["session"] != test]
        order = {s: rng.permutation([i for i in train if words[i]["session"] == s]) for s in range(1, 7) if s != test}
        real, swap = {}, {}
        for a in SHARES:
            real[a] = sorted(int(i) for o in order.values() for i in o[:a])
            swap[a] = swap_labels(sorted(set(train) - set(real[a])), words, rng)
        out[test] = dict(train=train, real=real, swap=swap)
    return out


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    S = make()
    with open(SPLITS, "w", encoding="utf-8") as f:
        json.dump(S, f)
    words = load_words()
    for t, d in S.items():
        same = np.mean([len(words[i]["viseme"]) == len(words[j]["viseme"]) for i, j in d["swap"][25].items()])
        print(f"test session {t}: {len(d['train'])} training words; recorded", {a: len(r) for a, r in d["real"].items()},
              f"; the null's swap at 25 %: {len(d['swap'][25])} words, {same:.1%} of the same length")
    print("e.g. (signal -> label)", [(words[i]["word"], words[j]["word"]) for i, j in list(S[6]["swap"][25].items())[:6]])
    print("->", SPLITS)
