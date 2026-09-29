"""Lessons -> training examples for the learned brain (bot/learned.py). Clips are split by video (80/10/10, stable:
by a hash of the video's name), so a video's matches all land on one side and the offline test sees unseen videos."""
import json
import re
import zlib
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from bot.brain import COLS, base
from recording.lessons import legal_tiles

ELIXIR_SLACK = 2.0  # 15% of plays are read 1-2 elixir short (pros drag as it comes in); more than this: a misread
HIDE_TOWERS = 10  # % of examples whose towers the net doesn't see, like a live read that is still "unknown" (the
# live eyes read towers since 2026-09-29; before that it was 40%). The tile mask still uses the real towers.


def read(root):
    """Every lesson of every finished clip under root, each with its "clip", by clip then time. A folder still named
    <clip>.part is a killed run's leftovers: skipped."""
    out = []
    for f in sorted(Path(root).glob("*/lessons.jsonl")):
        if not f.parent.name.endswith(".part"):
            out += [dict(json.loads(line), clip=f.parent.name) for line in f.read_text(encoding="utf-8").splitlines()]
    return sorted(out, key=lambda x: (x["clip"], x["t"]))


def video(clip):
    return re.sub(r"_m\d+$", "", clip)


def split(clip):
    h = zlib.crc32(video(clip).encode()) % 10
    return "test" if h == 0 else "val" if h == 1 else "train"


def build_vocab(lessons):
    names = set()
    for x in lessons:
        names.update(c for c in [x["card"], x["next"], *x["hand"]] if c)
        names.update(u[0] for u in x["units"])
    return ["<unk>"] + sorted(names)


class Examples(Dataset):
    def __init__(self, lessons, encoder, cards):
        self.enc, self.cards = encoder, cards
        self.lessons = [x for x in lessons if self._hand_ok(x["hand"]) and (x["kind"] == "wait" or (
            x["hand"][x["slot"] - 1] == x["card"] and self._reach(x)))]

    @staticmethod
    def _hand_ok(hand):
        """A deck holds one of each card (an Evo or Hero form is the same card): a card read twice is a misread of the
        hand (the full run: 1.9% of lessons, mostly Magic Archer read as Miner, Goblin Hut as Tornado)."""
        names = [base(c) for c in hand if c]
        return len(set(names)) == len(names)

    def _reach(self, x):
        cost = self.enc.cost(x["card"])
        return x["elixir"] is None or cost is None or cost <= x["elixir"] + ELIXIR_SLACK

    def __len__(self):
        return len(self.lessons)

    def __getitem__(self, i):
        x = self.lessons[i]
        hide = (i * 2654435761) % 100 < HIDE_TOWERS  # fixed per example, spread over the index
        item = self.enc.encode(x["hand"], x["next"], x["elixir"], x["t_battle"], {} if hide else x["towers"],
                               x["units"], ELIXIR_SLACK)
        play = x["kind"] == "play"
        item["card"] = self.enc.token(x["card"]) if play else 0
        item["choice"] = x["slot"] if play else 0
        item["tile"] = x["tile"][1] * COLS + x["tile"][0] if play and x["tile"] else -1
        item["tile_mask"] = legal_tiles(x["card"], x["towers"], self.cards) if play else np.ones_like(
            item["planes"][0], bool)
        if play and x["tile"]:  # a label under a masked logit would blow the loss up (1e8 seen)
            item["tile_mask"][x["tile"][1], x["tile"][0]] = True
        return item
