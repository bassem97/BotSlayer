"""Train the learned brain on the lessons.

    python -m recording.train_brain                  # data/plays -> models/brain/best.pt (GPU if there is one)
    python -m recording.train_brain --epochs 20

Loss: the choice (wait / slot) on every example, plus the tile for plays that have one, the tile scored only over
the tiles the card may go (the chosen card is the one the player played). Keeps the epoch with the lowest val loss.
"""
import argparse
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from bot.brain import COLS, load_cards
from bot.learned import INPUTS, BrainNet, Encoder, save
from recording.brain_data import Examples, build_vocab, read, split


def _step(net, b, device):
    b = {k: v.to(device) for k, v in b.items()}
    choice, tile = net(**{k: b[k] for k in INPUTS}, card=b["card"], tile_mask=b["tile_mask"])
    loss = F.cross_entropy(choice, b["choice"])
    tiled = b["tile"] >= 0
    if tiled.any():
        loss = loss + F.cross_entropy(tile[tiled], b["tile"][tiled])
    return loss, choice, tile, b


def train(train_set, val_set, vocab, epochs=10, device="cpu", out=None, dim=64, lr=1e-3, batch=256, say=print):
    net = BrainNet(len(vocab), dim).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr)
    best = None
    for epoch in range(1, epochs + 1):
        net.train()
        for b in DataLoader(train_set, batch_size=batch, shuffle=True):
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
    args = ap.parse_args()
    cards, lessons = load_cards(), read(args.plays)
    vocab = build_vocab(lessons)
    enc = Encoder(vocab, cards)
    sets = {s: Examples([x for x in lessons if split(x["clip"]) == s], enc, cards) for s in ("train", "val")}
    print(f"{len(lessons)} lessons, vocabulary {len(vocab)}: train {len(sets['train'])}, val {len(sets['val'])}",
          flush=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    _, m = train(sets["train"], sets["val"], vocab, args.epochs, device, args.out, args.dim, args.lr, args.batch,
                 say=lambda s: print(s, flush=True))
    print(f"best epoch {m['epoch']} -> {args.out}")


if __name__ == "__main__":
    main()
