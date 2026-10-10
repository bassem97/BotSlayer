"""Can the outcome of a play be told from what the bot saw and played? (step 2's first question)

    python -m recording.value_model                  # runs/value/examples.jsonl (recording.value_data) -> a report

Two ridge regressions of the swing (their princess towers' HP lost less ours over the 15 s after a play), scored on
matches held out (5 folds by match): V, the state alone (elixir, the towers' HP, the troops on each half and near the
tile, the clock), and Q, the state with the play (its card, where). Q over V is what the choice of play adds: a ranker
of plays needs it to be clearly above zero. Also the mean swing after each rule's plays (why) and each card's, with
their spread: which of our rules lose HP, whatever the models say.

ponytail: linear models and hand-made features; a small net once the signal is shown to be there.
"""
import json
import math
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

EXAMPLES = Path("runs/value/examples.jsonl")
CARDS = ("Knight", "Archers", "Minions", "Arrows", "Fireball", "Giant", "Mini P.E.K.K.A", "Musketeer")
TOWERS = ("enemy_left", "enemy_right", "friendly_left", "friendly_right")
FULL = 2500.0  # HP a princess tower is scaled by
NEAR = 4.0  # tiles: troops this close to the play's tile


def base(c):
    return (c or "").replace(" (Evo)", "").replace(" (Hero)", "")


def state_features(x):
    units = x["units"] or []
    theirs = [u for u in units if not u[3]]
    ours = [u for u in units if u[3]]
    return [x["elixir"] or 0.0, *[(x["hp"][t] if x["hp"][t] is not None else FULL) / FULL for t in TOWERS],
            sum(u[2] >= 15 for u in theirs), sum(u[2] < 15 for u in theirs), sum(u[2] >= 15 for u in ours),
            sum(u[2] < 15 for u in ours), (x["left"] if x["left"] is not None else 90.0) / 180.0, float(bool(x["ot"]))]


def play_features(x):
    card = base(x["card"])
    tx, ty = x["tile"]
    units = x["units"] or []
    near = lambda side: sum(u[3] == side and math.hypot(u[1] - tx, u[2] - ty) <= NEAR for u in units)  # noqa: E731
    return [*[float(card == c) for c in CARDS], tx / 17.0, ty / 31.0, float(ty < 15), float(ty >= 26),
            abs(tx - 8.5) / 8.5, near(False), near(True)]


def ridge(X, y, lam=1.0):
    X1 = np.c_[X, np.ones(len(X))]
    return np.linalg.solve(X1.T @ X1 + lam * np.eye(X1.shape[1]), X1.T @ y)


def predict(w, X):
    return np.c_[X, np.ones(len(X))] @ w


def held_out(xs, featurize, folds=5):
    """Predictions for every example from a model fit on the other folds' matches."""
    X = np.array([featurize(x) for x in xs], float)
    y = np.array([x["swing"] for x in xs], float)
    fold = np.array([zlib.crc32(x["clip"].encode()) % folds for x in xs])
    mu, sd = X.mean(0), X.std(0) + 1e-9
    X = (X - mu) / sd
    out = np.zeros(len(xs))
    for k in range(folds):
        w = ridge(X[fold != k], y[fold != k])
        out[fold == k] = predict(w, X[fold == k])
    return out, y


def r2(pred, y):
    return 1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum()


def auc(pred, y):
    """P(a play that gained HP is scored above one that lost HP)."""
    pos, neg = pred[y > 0], pred[y < 0]
    if not len(pos) or not len(neg):
        return float("nan")
    order = np.argsort(np.r_[pos, neg])
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return (ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def groups(xs, key):
    g = defaultdict(list)
    for x in xs:
        g[key(x)].append(x["swing"])
    return sorted(((k, len(v), float(np.mean(v)), float(np.std(v) / math.sqrt(len(v)))) for k, v in g.items()
                   if len(v) >= 20), key=lambda r: r[2])


def report(xs):
    lines = [f"{len(xs)} plays in {len({x['clip'] for x in xs})} matches; swing mean {np.mean([x['swing'] for x in xs]):+.0f}"
             f" HP, median {np.median([x['swing'] for x in xs]):+.0f}"]
    v, y = held_out(xs, state_features)
    q, _ = held_out(xs, lambda x: state_features(x) + play_features(x))
    lines.append(f"held out (by match): V (state) R2 {r2(v, y):.3f} AUC {auc(v, y):.3f} | "
                 f"Q (state + play) R2 {r2(q, y):.3f} AUC {auc(q, y):.3f} | the play adds R2 {r2(q, y) - r2(v, y):+.3f}")
    for name, key in (("rule (why)", lambda x: x["why"] or "-"), ("card", lambda x: base(x["card"]))):
        lines.append(f"\nmean swing after each {name} (n >= 20; +- one standard error):")
        lines += [f"  {k:28s} {n:5d}  {m:+6.0f} +- {se:.0f}" for k, n, m, se in groups(xs, key)]
    return "\n".join(lines)


def main():
    xs = [json.loads(s) for s in EXAMPLES.read_text(encoding="utf-8").splitlines() if s.strip()]
    xs = [x for x in xs if x["tile"]]
    text = report(xs)
    print(text)
    (EXAMPLES.parent / "report.txt").write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
