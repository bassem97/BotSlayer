"""Train the learned brain on the lessons.

    python -m recording.train_brain                  # data/plays -> models/brain/best.pt (GPU if there is one)
    python -m recording.train_brain --epochs 20
    python -m recording.train_brain --extra data/plays_bot --extra-weight 5   # the bot's own wins too
    python -m recording.train_brain --init models/brain/best.pt --deck-min 4 --lr 2e-4 --out models/brain/deck.pt
        # fine-tune on the clips of pros playing our deck (4 or more of our 8 cards: 149 of 5,164 clips)

Loss: the choice (wait / slot) on every example, plus the tile for plays that have one, the tile scored only over
the tiles the card may go (the chosen card is the one the player played). Keeps the epoch with the lowest val loss.
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from bot.brain import COLS, base, load_cards
from bot.learned import INPUTS, BrainNet, Encoder, save
from recording.brain_data import Examples, build_vocab, read, split


OUR_DECK = {"Knight", "Archers", "Minions", "Arrows", "Fireball", "Giant", "Mini P.E.K.K.A", "Musketeer"}


def our_deck(lessons, k):
    """The lessons of the clips whose player showed k or more of our deck's cards (in hand, next or played)."""
    seen = {}
    for x in lessons:
        seen.setdefault(x["clip"], set()).update(base(c) for c in [*x["hand"], x["next"], x["card"]] if c)
    return [x for x in lessons if len(seen[x["clip"]] & OUR_DECK) >= k]


def mix(lessons, extra, weight):
    """The lessons plus `extra` (the bot's own wins, recording.lessons on them) counted `weight` times each: 209 bot
    matches against 6,600 pro ones would barely move the net once each."""
    return lessons + [x for x in extra for _ in range(weight)]


def _step(net, b, device):
    b = {k: v.to(device) for k, v in b.items()}
    choice, tile = net(**{k: b[k] for k in INPUTS}, card=b["card"], tile_mask=b["tile_mask"])
    loss = F.cross_entropy(choice, b["choice"])
    tiled = b["tile"] >= 0
    if tiled.any():
        loss = loss + F.cross_entropy(tile[tiled], b["tile"][tiled])
    return loss, choice, tile, b


def train(train_set, val_set, vocab, epochs=10, device="cpu", out=None, dim=64, lr=1e-3, batch=256, say=print,
          init=None):
    net = BrainNet(len(vocab), dim)
    if init:  # a trained net's weights to start from (same vocabulary and size)
        net.load_state_dict(init)
    net = net.to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    best = None
    for epoch in range(0 if init else 1, epochs + 1):  # epoch 0: the starting net as it was, scored first
        net.train()
        for b in DataLoader(train_set, batch_size=batch, shuffle=True) if epoch else ():
            loss, *_ = _step(net, b, device)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        n = tot = right = tiles = exact = near = 0
        with torch.no_grad():
            for b in DataLoader(val_set, batch_size=batch):
                loss, choice, tile, b = _step(net, b, device)
                k = len(b["choice"])
                n, tot = n + k, tot + loss.item() * k
                right += (choice.argmax(1) == b["choice"]).sum().item()
                tiled = b["tile"] >= 0
                if tiled.any():
                    got, want = tile[tiled].argmax(1), b["tile"][tiled]
                    dx = (got % COLS - want % COLS).abs()
                    dy = (got // COLS - want // COLS).abs()
                    tiles, exact = tiles + int(tiled.sum()), exact + (got == want).sum().item()
                    near += (torch.maximum(dx, dy) <= 1).sum().item()
        m = {"epoch": epoch, "val_loss": tot / max(1, n), "val_choice": right / max(1, n),
             "val_tile": exact / max(1, tiles), "val_tile1": near / max(1, tiles)}
        say(f"epoch {epoch}: val loss {m['val_loss']:.3f}, choice {m['val_choice']:.3f}, tile {m['val_tile']:.3f}, "
            f"within 1 {m['val_tile1']:.3f}")
        if best is None or m["val_loss"] < best["val_loss"]:
            best = m
            if out:
                Path(out).parent.mkdir(parents=True, exist_ok=True)
                save(net, vocab, out, metrics=m)
    return net, best


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--plays", default="data/plays")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--dim", type=int, default=64)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--out", default="models/brain/best.pt")
    ap.add_argument("--extra", help="more lessons (the bot's own wins: data/plays_bot)")
    ap.add_argument("--extra-weight", type=int, default=1, help="times each extra lesson counts in training")
    ap.add_argument("--deck-min", type=int, help="only the clips showing this many of our deck's 8 cards")
    ap.add_argument("--init", help="a trained net to start from (its vocabulary and size are kept)")
    args = ap.parse_args()
    cards, pros = load_cards(), read(args.plays)
    if args.deck_min:
        pros = our_deck(pros, args.deck_min)
    extra = read(args.extra) if args.extra else []
    lessons = pros + extra
    ck = torch.load(args.init, map_location="cpu", weights_only=False) if args.init else None
    vocab = ck["vocab"] if ck else build_vocab(lessons)
    if ck:
        args.dim = ck["dim"]
    enc = Encoder(vocab, cards)
    part = lambda ls, s: [x for x in ls if split(x["clip"]) == s]  # noqa: E731
    sets = {"train": Examples(mix(part(pros, "train"), part(extra, "train"), args.extra_weight), enc, cards),
            "val": Examples(part(lessons, "val"), enc, cards)}  # the repeats in training only
    print(f"{len(lessons)} lessons, vocabulary {len(vocab)}: train {len(sets['train'])}, val {len(sets['val'])}",
          flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, m = train(sets["train"], sets["val"], vocab, args.epochs, device, args.out, args.dim, args.lr, args.batch,
                 say=lambda s: print(s, flush=True), init=ck and ck["model"])
    print(f"best epoch {m['epoch']} -> {args.out}")


if __name__ == "__main__":
    main()
