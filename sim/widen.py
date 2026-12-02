"""An actor folder carried over to a wider observation: the new network, the old weights copied in, the new inputs'
weights zero. It plays exactly as the old one until training uses the new inputs. A warm start refuses an actor whose
observation differs (obs_digest), so --evo-obs (own Evo charge, 5 more vector fields) starts from ppo_gyevo this way;
the clone the KL budget holds it near is carried over the same way.

    python -m sim.widen runs/sim/ppo_gyevo/actor runs/sim/ppo_gyevo/actor_evo
    python -m sim.widen runs/sim/clone_10k runs/sim/clone_10k_evo

Then the run (after ppo_gyfield frees the 4 workers; from its export, widened, if it beat ppo_gyevo):
    python -m sim.watchdog --idle 10800 --log out/ppo_gyevoobs.log -- .venv/Scripts/python.exe -u -m sim.ppo
        --save runs/sim/ppo_gyevoobs --envs 32 --workers 4 --deck "user graveyard" --evolved Knight,FirespiritHut
        --field-evos --evo-obs --init runs/sim/ppo_gyevo/actor_evo --reference runs/sim/clone_10k_evo --steps 50000000
"""
import argparse
import shutil
import tempfile

import numpy as np
import torch
from safetensors.torch import load_file

from sim.ppo import build_env_delay, build_env_delay_evo


def widened(old, new):
    """`old`'s tensors in `new`'s shapes: a dimension that grew keeps the old values first and zeros after (royalegym
    appends a new field after the existing ones, so the old inputs keep their positions)."""
    out = {}
    for name, target in new.items():
        src = old[name]
        if src.shape == target.shape:
            out[name] = src.clone()
            continue
        if src.dim() != target.dim() or any(s > t for s, t in zip(src.shape, target.shape)):
            raise ValueError(f"{name}: {tuple(src.shape)} does not fit in {tuple(target.shape)}")
        grown = torch.zeros_like(target)
        grown[tuple(slice(0, s) for s in src.shape)] = src
        out[name] = grown
    if set(old) - set(new):
        raise ValueError(f"tensors the new network lacks: {sorted(set(old) - set(new))}")
    return out


def widen(src, dst, build_env=build_env_delay_evo):
    from royaleimitate import save_actor
    from royalelearn import Learner
    from royalelearn.coordinator import LearningCoordinator

    tmp = tempfile.mkdtemp(prefix="widen_")
    try:
        lrn = Learner(build_env, save_dir=tmp, n_envs=2, opponent="self", steps_per_update=256, ppo_batch_size=256,
                      ppo_minibatch_size=128, ppo_epochs=1)
        run = LearningCoordinator(lrn.config, device=lrn.device, resume=None, run_dir=lrn.save_dir, **lrn._kwargs)
        with run:  # entered, not trained: the network exists in the new shapes
            actor = run.model.actor
            state = {k: v.detach().cpu() for k, v in actor.state_dict().items()}
            grew = [k for k in state if load_file(f"{src}/actor.safetensors")[k].shape != state[k].shape]
            actor.load_state_dict(widened(load_file(f"{src}/actor.safetensors"), state))
            lrn.run = run
            digest = save_actor(lrn, dst)
        print(f"{src} -> {dst} ({digest[:16]}); grown: {grew}")
        return digest
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def same_play(old, new, states=300):
    """The check: on the same battles, the old actor on the old observation and the widened one on the new pick the
    same moves (greedy) -> the share of decisions that match (1.0 expected)."""
    from royalelearn import Learner

    a, b = Learner.load_policy(old, greedy=True), Learner.load_policy(new, greedy=True)
    e_old, e_new = build_env_delay(), build_env_delay_evo()
    o_old, _ = e_old.reset(seed=7)
    o_new, _ = e_new.reset(seed=7)
    rng, same, n = np.random.default_rng(0), 0, 0
    for _ in range(states):
        acts = {}
        for agent in o_old:
            x, y = int(a(o_old[agent])), int(b(o_new[agent]))
            same, n = same + (x == y), n + 1
            acts[agent] = int(rng.choice(np.flatnonzero(o_old[agent]["action_mask"])))  # same random moves on both
        o_old, _, t_old, u_old, _ = e_old.step(acts)
        o_new, _, t_new, u_new, _ = e_new.step(acts)
        if any(t_old.values()) or any(u_old.values()):
            o_old, _ = e_old.reset(seed=8)
            o_new, _ = e_new.reset(seed=8)
    return same / n


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src")
    ap.add_argument("dst")
    args = ap.parse_args()
    widen(args.src, args.dst)
    share = same_play(args.src, args.dst)
    print(f"same moves as {args.src}: {share:.3f}")
    assert share > 0.99, "the widened actor plays differently: the new inputs are not where the zeros went"
