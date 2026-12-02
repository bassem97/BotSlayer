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


# The real game's tap-to-land delay, as the public bots train it (2026-11-28 research: action delay among their domain
# randomisations): each command lands 0.5-1.5 s (10-30 ticks) after the network picks it, drawn per battle.
DELAY_TICKS = (10, 30)


def build_env_delay():
    """build_env with the real game's command delay. A module-level function: the process farm imports it by name."""
    reward = CombinedReward([(WinLossReward(), 1.0), (CrownReward(), 0.2), (TowerHPReward(), 0.1)])
    return make_env(reward=reward, deck="random", command_delay_ticks=DELAY_TICKS)


def build_env_delay_evo():
    """build_env_delay that also shows the bot its own Evo charge (SpatialObsBuilder(evolutions=True), as the RoyaleGym
    quickstart sets for evolutions): own_hand_evolved, own_next_evolved. Without it the network can't tell that the
    next Knight comes out evolved. Live, sim.rb_play counts our plays into PlayerState.evo (RoyaleBot 0.1.4 leaves it
    empty)."""
    from royalegym import SpatialObsBuilder

    reward = CombinedReward([(WinLossReward(), 1.0), (CrownReward(), 0.2), (TowerHPReward(), 0.1)])
    return make_env(reward=reward, deck="random", command_delay_ticks=DELAY_TICKS,
                    obs_builder=SpatialObsBuilder(evolutions=True))


from royalegym.state_mutator import DeckCurriculumStateMutator  # noqa: E402


class EvoDeckCurriculum(DeckCurriculumStateMutator):
    """The ladder's deck deal, with `evolved` cards played in their Evo form wherever a seat holds them (the RoyaleGym
    bots train their deck as dealt live: "Skeletons (evolved)"; make_env's own forms are lost when the ladder swaps in
    its deal). Ours on Null's: Evo Knight, Evo Furnace (FirespiritHut). Heroes stay base: a Hero adds ability buttons
    to the action space, which RoyaleBot 0.1.4 can't press. `field_evolved`, [[deck, evos], ...]: the Evo forms
    an opponent seat holding that deck plays (live opponents bring theirs); a seat holding our deck plays `evolved`."""

    def __init__(self, deck, *, evolved=(), field_evolved=(), **kw):
        self.evolved, self.field_evolved = tuple(evolved), [[list(d), list(e)] for d, e in field_evolved]
        super().__init__(deck, **kw)

    def config(self):
        return {**super().config(), "evolved": list(self.evolved), "field_evolved": self.field_evolved}

    def set_curriculum(self, **changes):
        evolved = changes.pop("evolved", self.evolved)
        field = changes.pop("field_evolved", self.field_evolved)
        super().set_curriculum(**changes)
        self.evolved, self.field_evolved = tuple(evolved), [[list(d), list(e)] for d, e in field]

    def evos_of(self, names):
        """The Evo cards of a seat holding the deck `names` (a set): ours, a field deck's, or none."""
        if names == set(self.deck):
            return set(self.evolved)
        return next((set(e) for d, e in self.field_evolved if set(d) == names), set())

    def build(self, rng, cards):
        import msgspec

        setup = super().build(rng, cards)
        name = {c.card_id: c.name for c in cards}
        forms = []
        for d in setup.decks:
            evo = self.evos_of({name[i] for i in d})
            forms.append([int(name[i] in evo) for i in d])
        return msgspec.structs.replace(setup, forms=forms)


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


def learner(save_dir, n_envs, workers=0, overlap=False, init=CLONE, delay=False, deck=None, reference=CLONE,
            evolved=(), field_evos=False, evo_obs=False, kl_budget=None, weights=None):
    pin_provenance(save_dir)
    # self_test_atol: the GPU picks its kernels by timing, so a reload's log-probs can differ from the recorded ones by
    # ~0.01 (seen 2026-11-27: 0.0113 on one probe row; the pilot an hour before passed at the default 1e-5)
    start = {"path": init, "sha256": artifact_digest(init), "self_test_atol": 0.05}
    clone = {"path": reference, "sha256": artifact_digest(reference), "self_test_atol": 0.05}
    lrn = Learner(
        build_env_delay_evo if evo_obs else build_env_delay if delay else build_env,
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
                "references": {"clone": {"kind": "snapshot", **clone}},  # held near the human clone, whatever init
                # budget 0.1 nats unless kl_budget (left out of the config when unset: a run's config is its identity)
                "regularisers": [{"kind": "reference_kl", "name": "clone", "reference": "clone",
                                  **({"budget": {"kind": "constant", "value": kl_budget}} if kl_budget else {})}],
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
                                                     overlap=overlap,  # plays the next batch while it trains
                                                     # A promotion gate is ~2,200 battles that two CPU workers played
                                                     # at a decision a time: 2+ hours of silence (2026-11-30: taken
                                                     # for a hang 21 times). On the GPU, a worker's battles in lockstep
                                                     # (both left out of the run identity: a resume accepts them).
                                                     eval_device="cuda", eval_lockstep=True)
    import msgspec

    # The first updates assert the PPO ratio is 1 within ratio_atol: on this GPU float32 runs as TF32, key "tf32",
    # default 0.005. With other GPU work running, kernel choice moved it to 1.0053 and 1.0056 (2026-11-28, ppo_gy):
    # rounding, where a real mismatch is ~0 or astronomical. 0.025 still catches those.
    lrn._settings["ppo"] = msgspec.structs.replace(lrn._settings["ppo"],
                                                   ratio_atol={"float32": 1e-4, "bfloat16": 2e-2, "tf32": 0.025})
    if deck:
        # One deck, as the public bots specialise: the learner's seat always holds it (both seats in mirror games),
        # the opponent's a deck drawn from the common decks of sim.decks (frozen past selves and scripted bots play it)
        from royalelearn import config as cfg
        from sim.decks import DECKS, EXTRA_DECKS, FIELD_EVOS

        # weights {deck: n}: the field holds that deck n times (drawn n times as often); EXTRA_DECKS join only so
        names = [n for n in DECKS if n != deck] + [n for n in EXTRA_DECKS if n in (weights or {})]
        every = {**DECKS, **EXTRA_DECKS}
        field = tuple(tuple(every[n]) for n in names for _ in range((weights or {}).get(n, 1)))
        kwargs = {"evolved": list(evolved)}
        if field_evos:
            kwargs["field_evolved"] = [[every[n], FIELD_EVOS[n]] for n in names]
        evo = {"cls": f"{EvoDeckCurriculum.__module__}.EvoDeckCurriculum", "kwargs": kwargs} if evolved or field_evos else {}
        lrn._settings["ladder"] = cfg.LadderConfig(seat_decks=cfg.SeatDecks(deck=tuple(DECKS[deck]), field=field,
                                                                            **evo))
    return lrn


def newest_snapshot(run):
    """A run's newest pool snapshot folder (actor.safetensors + spec.json): what a new run starts from."""
    folders = [p for p in Path(run, "snapshots").iterdir() if p.is_dir()]
    return str(max(folders, key=lambda p: p.stat().st_mtime))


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


def versus(new, old, games, deck, evolved):
    """The promotion test the Regime bots pass before they play (new version vs the one in use): both play `deck`
    (with its Evo forms) in mirror battles, with the real game's tap delay. Run folders load their newest checkpoint."""
    from functools import partial

    from sim.decks import DECKS

    a, b = Learner.load_policy(new, greedy=False), Learner.load_policy(old, greedy=False)
    reward = CombinedReward([(WinLossReward(), 1.0), (CrownReward(), 0.2), (TowerHPReward(), 0.1)])
    env = partial(make_env, reward=reward, deck=DECKS[deck], evolved=evolved, command_delay_ticks=DELAY_TICKS)
    r = evaluate(CallableOpponent(lambda obs, mask: a(obs)), CallableOpponent(lambda obs, mask: b(obs)), env,
                 games=games, names=("new", "old"))
    print(f"{deck} mirror, {new} vs {old}: {r.wins}-{r.losses}-{r.draws} (crown margin {r.mean_crown_margin:+.2f})",
          flush=True)
    return r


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
    ap.add_argument("--against", help="with --eval and --deck: head to head against this run/bot folder (promotion)")
    ap.add_argument("--export", help="save the --save run's newest checkpoint as an actor folder here (a new run's "
                                     "--init: snapshots carry no probe rows), train nothing")
    ap.add_argument("--save-bot", help="save the --save run's newest checkpoint as a Learner.save bot folder here "
                                       "(RoyaleBot's --bot), train nothing")
    ap.add_argument("--reference", default=CLONE,
                    help="the clone the KL budget holds the policy near (a deck's own clone with --deck)")
    ap.add_argument("--init", default=CLONE, help="start from: an actor folder, or a run folder (its newest snapshot)")
    ap.add_argument("--delay", action="store_true", help="train with the real game's 0.5-1.5 s tap-to-land delay")
    ap.add_argument("--deck", help="specialise on one deck of sim.decks.DECKS (e.g. 'user pekka') against the rest")
    ap.add_argument("--evolved", default="", help="with --deck: cards played in Evo form, comma-separated "
                                                   "(e.g. 'Knight,FirespiritHut')")
    ap.add_argument("--field-evos", action="store_true",
                    help="with --deck: opponents play their decks with Evo forms (sim.decks.FIELD_EVOS)")
    ap.add_argument("--evo-obs", action="store_true",
                    help="with the tap delay, show the bot its own Evo charge (a new observation: a new run folder)")
    ap.add_argument("--kl-budget", type=float,
                    help="how far (nats a choice) the policy may drift from the clone; default the library's 0.1")
    ap.add_argument("--weight", default="",
                    help="with --deck: field decks drawn more often, 'name=n,...' (sim.decks.EXTRA_DECKS join here)")
    args = ap.parse_args()
    weights = {k.strip(): int(v) for k, v in (w.split("=") for w in args.weight.split(",") if w)}
    if args.eval and args.against:
        return versus(args.eval, args.against, args.games, args.deck, tuple(n for n in args.evolved.split(",") if n))
    if args.eval:
        return measure(args.eval, args.games)
    init = newest_snapshot(args.init) if Path(args.init, "snapshots").is_dir() else args.init
    lrn = learner(args.save, args.envs, args.workers, args.overlap, init, args.delay, args.deck, args.reference,
                  tuple(n for n in args.evolved.split(",") if n), args.field_evos, args.evo_obs, args.kl_budget,
                  weights or None)
    if args.export:  # resume (trains nothing: the target is already passed) and save the newest checkpoint
        from royaleimitate import save_actor  # the actor-artifact format warm_start reads (Learner.save's isn't)

        lrn.learn(total_steps=1)
        return save_actor(lrn, args.export)
    if args.save_bot:  # the same, as Learner.save's bot folder: what royalebot-play --bot loads
        lrn.learn(total_steps=1)
        return lrn.save(args.save_bot)
    lrn.learn(total_steps=args.steps)
    lrn.save(f"{args.save}/bot")
    measure(f"{args.save}/bot", args.games)


if __name__ == "__main__":
    main()
