"""Imitation: crforge's network (sim.cr_ppo's, examples/ppo.py Policy) taught to play as the players of the IL_Replay
dataset did, from sim.cr_imitate's rows -- the observation the bot is shown, the mask, the player's action. The waits
were kept at cr_imitate.WAIT_KEEP, so each counts 1/WAIT_KEEP here: the bot plays about as often as people do.
The result is a checkpoint sim.cr_play reads and sim.cr_ppo --init starts self-play from.

    python -m sim.cr_bc --rows data/il_rows/gy --out runs/cr/bc --epochs 2
"""
import argparse
import glob
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from sim.cr_imitate import WAIT_KEEP


def shards(rows):
    return sorted(glob.glob(str(Path(rows) / "part*" / "shard_*.npz")))


def load(f, actions):
    z = np.load(f)
    masks = np.unpackbits(z["masks"], axis=1, count=actions).astype(bool)
    return z["obs"], masks, z["actions"].astype(np.int64)


def batches(files, actions, batch, rng, buffer=4):
    """Minibatches from `buffer` shards at a time, shuffled together."""
    files = list(files)
    rng.shuffle(files)
    for i in range(0, len(files), buffer):
        parts = [load(f, actions) for f in files[i:i + buffer]]
        O, M, A = (np.concatenate(x) for x in zip(*parts))
        order = rng.permutation(len(A))
        for j in range(0, len(order), batch):
            k = order[j:j + batch]
            yield O[k], M[k], A[k]


def step(model, O, M, A, device):
    o, m, a = (torch.from_numpy(x).to(device) for x in (O, M, A))
    m[torch.arange(len(a), device=device), a] = True  # a label the row's mask closes was left out; never -inf
    logits, _ = model(o, m)
    w = torch.where(a == 0, 1.0 / WAIT_KEEP, 1.0)
    loss = (F.cross_entropy(logits, a, reduction="none") * w).sum() / w.sum()
    return loss, logits, a


def evaluate(model, files, actions, device, s):
    """On the player's plays: the bot's best play (wait left out) is the player's tile / card; and how much likelier
    the bot is to play at the player's plays than at their waits (it samples: it plays about as often as they do)."""
    model.eval()
    plays = exact = card = near = 0
    p_play, p_wait = [], []
    slot = lambda x: (x - 1) // (s.cols * s.rows)
    with torch.no_grad():
        for O, M, A in batches(files, actions, 2048, np.random.default_rng(0)):
            _, logits, a = step(model, O, M, A, device)
            go = 1 - logits.softmax(1)[:, 0]
            pick = (logits[:, 1: s.first_ability].argmax(1) + 1).cpu().numpy()
            a, go = a.cpu().numpy(), go.cpu().numpy()
            p = a != 0
            plays += p.sum()
            exact += (pick[p] == a[p]).sum()
            card += (slot(pick[p]) == slot(a[p])).sum()
            r1, c1 = np.divmod((pick[p] - 1) % (s.cols * s.rows), s.cols)
            r2, c2 = np.divmod((a[p] - 1) % (s.cols * s.rows), s.cols)
            near += ((slot(pick[p]) == slot(a[p])) & (abs(c1 - c2) <= 2) & (abs(r1 - r2) <= 2)).sum()
            p_play.append(go[p])
            p_wait.append(go[~p])
    model.train()
    return {"right card": card / max(plays, 1), "right card within 2 tiles": near / max(plays, 1),
            "exact tile": exact / max(plays, 1), "play chance at plays": float(np.concatenate(p_play).mean()),
            "play chance at waits": float(np.concatenate(p_wait).mean())}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rows", default="data/il_rows/gy")
    ap.add_argument("--out", default="runs/cr/bc")
    ap.add_argument("--epochs", type=float, default=2)
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--arch", default="mlp", help="sim.cr_net: mlp (crforge's example network) or board")
    ap.add_argument("--init", help="a checkpoint to go on from (same --arch)")
    args = ap.parse_args()

    import sim.cr_live as C
    from crforge_env import VectorBattle

    from sim.cr_net import make

    v = VectorBattle(1, 1, install=C.INSTALL, tables=C.TABLES)
    s, entities = v.schema, 64
    device = torch.device(args.device)
    model = make(s, v.vocabulary_size, entities, args.arch).to(device)
    if args.init:
        model.load_state_dict(torch.load(args.init, map_location=device, weights_only=False)["model"])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    files = shards(args.rows)
    held, train = files[:1], files[1:]  # the first shard is the check set
    print(f"{len(train)} training shards, check set {held}", flush=True)
    rng = np.random.default_rng(0)
    seen, best, t0 = 0, -1.0, time.time()
    epoch = 0
    while epoch < args.epochs:
        for O, M, A in batches(train, s.actions, args.batch, rng):
            loss, _, _ = step(model, O, M, A, device)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            seen += 1
            if seen % 500 == 0:
                print(f"step {seen}  loss {loss.item():.3f}  {time.time() - t0:.0f} s", flush=True)
            if seen % 5000 == 0:  # a pass over all the replays is hours: what is learnt so far, playable
                torch.save({"model": model.state_dict(), "entities": entities, "metadata": v.metadata,
                            "arch": args.arch, "step": seen}, out / "last.pt")
        epoch += 1
        score = evaluate(model, held, s.actions, device, s)
        print(f"epoch {epoch}: " + ", ".join(f"{k} {x:.1%}" for k, x in score.items()), flush=True)
        ck = {"model": model.state_dict(), "entities": entities, "metadata": v.metadata, "bc": score, "epoch": epoch,
              "arch": args.arch}
        torch.save(ck, out / f"epoch{epoch}.pt")
        if score["right card"] > best:
            best = score["right card"]
            torch.save(ck, out / "best.pt")


if __name__ == "__main__":
    main()
