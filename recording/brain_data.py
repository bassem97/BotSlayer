"""Lessons -> training examples for the learned brain (bot/learned.py). Clips are split by video (80/10/10, stable:
by a hash of the video's name), so a video's matches all land on one side and the offline test sees unseen videos."""
import json
import re
import zlib
from pathlib import Path

import numpy as np
from torch.utils.data import Dataset

from bot.brain import COLS
from recording.lessons import legal_tiles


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
        self.lessons = [x for x in lessons if x["kind"] == "wait" or x["hand"][x["slot"] - 1] == x["card"]]

    def __len__(self):
        return len(self.lessons)

    def __getitem__(self, i):
        x = self.lessons[i]
        item = self.enc.encode(x["hand"], x["next"], x["elixir"], x["t_battle"], x["towers"], x["units"])
        play = x["kind"] == "play"
        item["card"] = self.enc.token(x["card"]) if play else 0
        item["choice"] = x["slot"] if play else 0
        item["tile"] = x["tile"][1] * COLS + x["tile"][0] if play and x["tile"] else -1
        item["tile_mask"] = legal_tiles(x["card"], x["towers"], self.cards) if play else np.ones_like(
            item["planes"][0], bool)
        if play:  # what the player did was allowed: a label under a masked logit would blow the loss up (1e8 seen)
            item["playable"][x["slot"] - 1] = True  # 15% of plays read 1-2 elixir short: pros drag as it comes in
            if x["tile"]:
                item["tile_mask"][x["tile"][1], x["tile"][0]] = True
        return item
