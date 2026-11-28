"""PPO self-play from the human clone, in RoyaleSim, held close to the clone.

    python -m sim.ppo --steps 100000 --save runs/sim/ppo_pilot     # pilot: a few minutes, checks it trains
    python -m sim.ppo --steps 50000000                              # the long run (Ctrl+C saves; same command resumes)
    python -m sim.ppo --eval runs/sim/ppo                           # measure the newest checkpoint

The public bots' lessons (docs/HANDOFF.md, 2026-11-27): start from a clone (self-play from nothing doesn't get far on
one computer), keep the policy near it (a KL budget against the clone: without one RL drifted from human play and got
worse), win as the big reward with crowns and tower damage as small hints, and judge it against fixed opponents (the
clone itself, the scripted bots), never by its self-play score.
"""
import argparse
import json
from pathlib import Path

from royaleimitate.artifacts import artifact_digest
from royalegym import (CallableOpponent, CombinedReward, CrownReward, DefendOpponent, FirstAffordableOpponent,
                       TowerHPReward, WinLossReward, evaluate, make_env)
from royalelearn import Learner

from sim.train import build_env as build_env_giant
from sim.train import build_env_random



def _snapshot_index_reread():
    """royalelearn 0.5.26: a process-farm evaluation worker reads the snapshot index once, at start, so the gate's
    first battle against a snapshot saved after that dies ("no snapshot 'snap:v2' under .../snapshots"; 2026-11-28,
    the 4-worker run at 2.5M decisions). Re-read the index on a miss. Module level, because the workers import this
    module (it holds build_env) before playing."""
    from royalelearn.ladder import snapshots

    store = next(c for c in vars(snapshots).values() if isinstance(c, type) and hasattr(c, "_folder")
                 and hasattr(c, "_read_index"))
    folder = store._folder

    def _folder(self, snapshot_id):
        if snapshot_id not in self._index:
            self._read_index()
        return folder(self, snapshot_id)

    store._folder = _folder


_snapshot_index_reread()

CLONE = "runs/sim/clone_10k"  # 10,000 human games, every card: 99-1 / 76-24 against the scripted bots


def build_env():
    """Random decks every battle (all the cards), paid mostly for the win."""
    reward = CombinedReward([(WinLossReward(), 1.0), (CrownReward(), 0.2), (TowerHPReward(), 0.1)])
    return make_env(reward=reward, deck="random")


def pin_provenance(save_dir):
    """royalelearn stamps a run with `git describe` of the folder its packages sit in: our .venv is inside the
    BotSlayer repo, so the stamp is BotSlayer's commit, and any commit made while a run trains stops it resuming
    ("a run started with another ... setup": royalegym_git, royalelearn_git; 2026-11-28, 2M decisions in). The
    packages never change with our commits: a run keeps the stamp it was started with (its identity.json), a new
    one gets "botslayer"."""
    import royalelearn.identity as identity

    saved = Path(save_dir) / "identity.json"
    stamp = json.loads(saved.read_text(encoding="utf-8")) if saved.exists() else {}
    identity.git_describe = lambda: stamp.get("royalelearn_git", "botslayer")
    identity._describe_repo = lambda _path: stamp.get("royalegym_git", "botslayer")


def learner(save_dir, n_envs, workers=0, overlap=False):
    pin_provenance(save_dir)
    # self_test_atol: the GPU picks its kernels by timing, so a reload's log-probs can differ from the recorded ones by
    # ~0.01 (seen 2026-11-27: 0.0113 on one probe row; the pilot an hour before passed at the default 1e-5)
    start = {"path": CLONE, "sha256": artifact_digest(CLONE), "self_test_atol": 0.05}
    lrn = Learner(
        build_env,
        save_dir=save_dir,
        n_envs=n_envs,
        opponent="self",  # half against itself, a third against older versions, the rest scripted bots
        steps_per_update=16_384,
        ppo_batch_size=16_384,
        ppo_minibatch_size=2_048,
        ppo_epochs=2,
        ppo_ent_coef=0.01,
        checkpoint_every=500_000,
        n_checkpoints_to_keep=5,
        # trunk_channels / trunk_blocks stay at the defaults the clone was trained with
        extensions={
            "warm_start": {"init": start},
            "imitation": {
                "references": {"clone": {"kind": "snapshot", **start}},
                "regularisers": [{"kind": "reference_kl", "name": "clone", "reference": "clone"}],  # budget 0.1 nats
            },
        },
    )
    if workers:
        # Learner hard-codes one in-process source (`source="inline", workers=1`): every battle steps on one thread
        # (measured 2026-11-28: 0.98 of a core; 32 battles were no faster than 16). The library's process farm runs
        # `workers` processes of n_envs / workers battles, each stepping one shard while the GPU infers the other.
        from royalelearn import config as cfg
        lrn._settings["rollout"] = cfg.RolloutConfig(source="process", workers=workers,
                                                     games_per_worker=n_envs // workers, shards_per_worker=2,
                                                     overlap=overlap)  # plays the next batch while it trains
    return lrn


def measure(folder, games):
    """The PPO bot against the clone it started from and the scripted bots, random and Giant decks."""
    bot = Learner.load_policy(folder, greedy=False)
    clone = Learner.load_policy(CLONE, greedy=False)
    me = CallableOpponent(lambda obs, mask: bot(obs))
    opponents = (("clone", CallableOpponent(lambda obs, mask: clone(obs))), ("first_affordable", FirstAffordableOpponent()),
                 ("defend", DefendOpponent()))
    for deck, env in (("random", build_env_random), ("giant", build_env_giant)):
        for name, opp in opponents:
            r = evaluate(me, opp, env, games=games, names=("ppo", name))
            print(f"{deck} decks, ppo vs {name}: {r.wins}-{r.losses}-{r.draws} (crown margin {r.mean_crown_margin:+.2f})",
                  flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=50_000_000, help="the run's total decisions (resumes count)")
    ap.add_argument("--save", default="runs/sim/ppo")
    ap.add_argument("--envs", type=int, default=16, help="battles played at once (CPU)")
    ap.add_argument("--workers", type=int, default=0,
                    help="battle processes (0: the library's single in-process loop, ~1 core); --envs is the total")
    ap.add_argument("--overlap", action="store_true",
                    help="with --workers: play the next batch while the network trains on this one (a batch behind)")
    ap.add_argument("--eval", help="a run folder or checkpoint: measure it, train nothing")
    ap.add_argument("--games", type=int, default=100)
    args = ap.parse_args()
    if args.eval:
        return measure(args.eval, args.games)
    lrn = learner(args.save, args.envs, args.workers, args.overlap)
    lrn.learn(total_steps=args.steps)
    lrn.save(f"{args.save}/bot")
    measure(f"{args.save}/bot", args.games)


if __name__ == "__main__":
    main()
