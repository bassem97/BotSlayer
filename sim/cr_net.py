"""The crforge bots' networks. "mlp" is crforge's examples/ppo.py Policy as it is: every unit goes through one small
network and the board is their mean and max, so who stands next to whom is lost (live 2026-12-02: the imitation bot of
that shape was 2.6 times likelier to play when a player played than when one waited, and lost 2-8 to rushes it
answered seconds late). "board" keeps the units apart:

- each unit, the four hand cards and the header are tokens of a transformer, so a unit is read with the others;
- the units are also laid on the arena's 18 x 32 tiles and read by a convolution, and a card's tile is scored from
  that map, so where a card goes is decided from what stands around the tile.

Same inputs, outputs and call as examples/ppo.py's Policy, so sim.cr_ppo / cr_play / cr_look / cr_bc take either;
a checkpoint names its shape under "arch" (none: "mlp").

"hand" is "board" told the enemy's hand as a player counts it: a card played comes back after four more plays, so of
the enemy's cards seen, those in its last four plays are out of its hand and the rest are in it (against the
simulator's own hands, 48 battles 2026-12-02: 99.8% of the cards called in hand were, 3.5 of the 4 known once the
enemy had played 8). The enemy's elixir needs nothing: the header's count is the simulator's, exact to 0.01, and
"board" reads it already. The new inputs enter through a layer of zeros, so a "board" checkpoint grown into "hand"
(--graft) plays as it did until training moves that layer.

    python -m sim.cr_net                       # the shapes give the same outputs' shapes and keep the mask
    python -m sim.cr_net --graft IN.pt OUT.pt  # a "board" checkpoint as a "hand" one, the same play
"""
import torch
from torch import nn

from sim.cr_ppo import ex

D, GRID = 128, 48


class Board(ex.Policy):
    def __init__(self, schema, vocabulary_size, entities, width=256, d=32, layers=3, heads=4):
        super().__init__(schema, vocabulary_size, entities, width, d)
        self.cols, self.rows = schema.cols, schema.rows
        self.tile = float(schema.tile_units)
        feats = d + ex.KINDS + ex.SIDES + 8 + ex.FLAG_BITS
        self.entity_in = nn.Sequential(ex.layer(feats, D), nn.ReLU(), ex.layer(D, D))
        self.hand_in = ex.layer(d + 1, D)
        head = len(self.scales) + len(ex.TOWERS) + 3 * d  # the header's amounts, towers, next card, deck, enemy seen
        self.head_in = nn.Sequential(nn.LayerNorm(head), ex.layer(head, D))
        self.kind = nn.Parameter(torch.zeros(3, D))  # header / hand / unit tokens
        block = nn.TransformerEncoderLayer(D, heads, 2 * D, dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(D), ex.layer(D, width), nn.ReLU())
        self.slot_head = nn.Sequential(ex.layer(width + D, 128), nn.ReLU(), ex.layer(128, 1, 0.01))
        # the board as a picture: each unit's token on its tile, read by convolutions wide enough to see a lane
        self.to_grid = ex.layer(D, GRID)
        self.conv = nn.Sequential(
            nn.Conv2d(GRID + 2, GRID, 5, padding=2), nn.ReLU(),
            nn.Conv2d(GRID, GRID, 5, padding=4, dilation=2), nn.ReLU(),
            nn.Conv2d(GRID, GRID, 5, padding=2), nn.ReLU())
        self.card_to_grid = ex.layer(width + D, GRID, 0.01)  # a card's question to each tile of the picture
        self.tile_head = nn.Sequential(ex.layer(width + D, 128), nn.ReLU(), ex.layer(128, self.tiles, 0.01))
        ys, xs = torch.meshgrid(torch.linspace(-1, 1, self.rows), torch.linspace(-1, 1, self.cols), indexing="ij")
        self.register_buffer("where", torch.stack([xs, ys])[None], persistent=False)

    def extra(self, header):
        """What a shape built on this one adds to the header's token."""
        return 0.0

    def forward(self, observations, masks):
        B = observations.shape[0]
        header = observations[:, : self.header_ints]
        h = header.float()
        towers = h[:, self.hp_at] / h[:, self.max_hp_at].clamp(min=1.0)
        hand = self.embed(header[:, self.hand_card_at])  # (B, slots, d)
        costs = h[:, self.hand_cost_at].unsqueeze(-1) / 10.0

        rows = observations[:, self.header_ints:].reshape(B, self.entities, self.entity_ints)
        e, r = self.e, rows.float()
        written = torch.arange(self.entities, device=rows.device) < header[:, self.count_at, None]
        numbers = torch.stack([
            r[..., e["x"]] / self.units[0], r[..., e["y"]] / self.units[1],
            r[..., e["hp"]].clamp(min=0.0) / r[..., e["max_hp"]].clamp(min=1.0), (r[..., e["hp"]] < 0).float(),
            torch.log1p(r[..., e["max_hp"]].clamp(min=0.0)) / 10.0, r[..., e["dx"]] / 1000.0, r[..., e["dy"]] / 1000.0,
            r[..., e["state"]].clamp(min=0.0) / 16.0], dim=-1)
        features = torch.cat([
            self.embed(rows[..., e["row"]]),
            nn.functional.one_hot(rows[..., e["kind"]].long().clamp(0, ex.KINDS - 1), ex.KINDS),
            nn.functional.one_hot(rows[..., e["side"]].long().clamp(0, ex.SIDES - 1), ex.SIDES),
            numbers, (rows[..., e["flags"], None].long() & self.flag_bits) != 0], dim=-1)

        head = self.head_in(torch.cat([h[:, self.scaled_at] / self.scales, towers,
                                       self.embed(header[:, self.next_card_at]).squeeze(1),
                                       self.embed_set(header[:, self.deck_at]),
                                       self.embed_set(header[:, self.enemy_seen_at])], dim=1))
        tokens = torch.cat([head.unsqueeze(1) + self.kind[0] + self.extra(header),
                            self.hand_in(torch.cat([hand, costs], -1)) + self.kind[1],
                            self.entity_in(features) + self.kind[2]], dim=1)
        pad = torch.cat([torch.zeros(B, 1 + self.slots, dtype=torch.bool, device=rows.device), ~written], dim=1)
        tokens = self.encoder(tokens, src_key_padding_mask=pad)
        trunk = self.out(tokens[:, 0])  # (B, width)
        cards = tokens[:, 1: 1 + self.slots]  # (B, slots, D)
        units = tokens[:, 1 + self.slots:] * written.unsqueeze(-1)

        col = (r[..., e["x"]] / self.tile).long().clamp(0, self.cols - 1)
        row = (r[..., e["y"]] / self.tile).long().clamp(0, self.rows - 1)
        grid = torch.zeros(B, self.rows * self.cols, GRID, device=rows.device, dtype=units.dtype)
        grid.scatter_add_(1, (row * self.cols + col).unsqueeze(-1).expand(-1, -1, GRID), self.to_grid(units) * written.unsqueeze(-1))
        grid = grid.transpose(1, 2).reshape(B, GRID, self.rows, self.cols)
        picture = self.conv(torch.cat([grid, self.where.expand(B, -1, -1, -1)], dim=1))  # (B, GRID, rows, cols)

        per_slot = torch.cat([trunk.unsqueeze(1).expand(-1, self.slots, -1), cards], dim=-1)
        slot = self.slot_head(per_slot)  # (B, slots, 1)
        asked = torch.einsum("bsg,bgt->bst", self.card_to_grid(per_slot), picture.flatten(2))  # (B, slots, tiles)
        tile = self.tile_head(per_slot) + asked
        logits = torch.cat([self.wait_head(trunk), (slot + tile).flatten(1), self.ability_head(trunk)], 1)
        return logits.masked_fill(~masks, -1e9), self.value_head(trunk).squeeze(-1)


class Hand(Board):
    def __init__(self, schema, vocabulary_size, entities, width=256, d=32, **kw):
        super().__init__(schema, vocabulary_size, entities, width, d, **kw)
        # the enemy's last four plays, newest first: the cards not back in its hand
        self.register_buffer("enemy_play_at", torch.tensor(list(schema.header["enemy_play_card"])[:4]), persistent=False)
        self.enemy_in = nn.Linear(3 * d + 2, D)
        nn.init.zeros_(self.enemy_in.weight)
        nn.init.zeros_(self.enemy_in.bias)

    def enemy_hand(self, header):
        """Of the enemy's cards seen (B, 8): those in its hand now, those out of it."""
        seen, last = header[:, self.enemy_seen_at], header[:, self.enemy_play_at]
        out = (seen[:, :, None] == last[:, None, :]).any(-1) & (seen >= 0)
        return (seen >= 0) & ~out, out

    def extra(self, header):
        held, out = self.enemy_hand(header)
        cards = self.embed(header[:, self.enemy_seen_at])
        mean = lambda w: (cards * w[..., None]).sum(1) / w.sum(1, keepdim=True).clamp(min=1.0)
        back = self.embed(header[:, self.enemy_play_at[3]])  # the card its next play brings back (none before 4 plays)
        return self.enemy_in(torch.cat([mean(held.float()), mean(out.float()), back, held.sum(1, keepdim=True) / 4.0,
                                        (held | out).sum(1, keepdim=True) / 8.0], dim=1)).unsqueeze(1)


ARCH = {"mlp": ex.Policy, "board": Board, "hand": Hand}


def make(schema, vocabulary_size, entities=64, arch="mlp"):
    return ARCH[arch or "mlp"](schema, vocabulary_size, entities)


def load(path, schema, vocabulary_size, device="cpu"):
    """A checkpoint's network, ready to play, and the checkpoint."""
    ck = torch.load(path, map_location=device, weights_only=False)
    model = make(schema, vocabulary_size, ck.get("entities", 64), ck.get("arch")).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


def graft(src, dst):
    """A "board" checkpoint saved as a "hand" one: the same weights, the new layer zeros."""
    ck = torch.load(src, map_location="cpu", weights_only=False)
    assert ck.get("arch") == "board", ck.get("arch")
    zeros = nn.Linear(3 * 32 + 2, D)
    ck["model"].update({"enemy_in.weight": torch.zeros_like(zeros.weight), "enemy_in.bias": torch.zeros_like(zeros.bias)})
    torch.save({**ck, "arch": "hand", "grafted_from": str(src)}, dst)


if __name__ == "__main__":
    import sys

    import numpy as np

    if sys.argv[1:2] == ["--graft"]:
        graft(*sys.argv[2:4])
        raise SystemExit

    import sim.cr_live as C
    from crforge_env import VectorBattle

    from sim.cr_ppo import Battles

    v = Battles(4, 1, 0).v
    s = v.schema
    rng = np.random.default_rng(0)
    for i in range(120):  # some units on the board
        for seat in (0, 1):
            for b in range(4):
                legal = np.flatnonzero(v.masks[b, seat])
                v.actions[b, seat] = rng.choice(legal) if i % 15 == 14 else 0
        v.step()
    o = torch.from_numpy(v.observations[:, 0, : s.header_ints + 64 * s.entity_ints].copy())
    m = torch.from_numpy(v.masks[:, 0].astype(bool))
    for arch in ARCH:
        net = make(s, v.vocabulary_size, 64, arch)
        logits, value = net(o, m)
        assert logits.shape == (4, s.actions) and value.shape == (4,), arch
        assert (logits[~m] < -1e8).all() and torch.isfinite(logits[m]).all(), arch
        print(arch, sum(p.numel() for p in net.parameters()), "parameters")
    # "hand" with its new layer still zeros is "board"; and the hand it counts is the other seat's own
    board, hand = make(s, v.vocabulary_size, 64, "board"), make(s, v.vocabulary_size, 64, "hand")
    hand.load_state_dict(board.state_dict(), strict=False)
    assert torch.equal(board(o, m)[0], hand(o, m)[0]) and torch.equal(board(o, m)[1], hand(o, m)[1])
    nn.init.normal_(hand.enemy_in.weight)
    assert not torch.equal(board(o, m)[0], hand(o, m)[0])
    for i in range(600):  # on into the battles, until the seats have played
        for seat in (0, 1):
            for b in range(4):
                v.actions[b, seat] = rng.choice(np.flatnonzero(v.masks[b, seat])) if i % 15 == 14 else 0
        v.step()
    me, foe = (torch.from_numpy(v.observations[:, seat, : s.header_ints].copy()) for seat in (0, 1))
    held, out = hand.enemy_hand(me)
    seen, theirs = me[:, hand.enemy_seen_at], foe[:, hand.hand_card_at]
    true = (seen[:, :, None] == theirs[:, None, :]).any(-1)
    assert held.sum() >= 8 and (held & true).sum() >= 0.9 * held.sum(), (held.sum(), (held & true).sum())
    print(f"hand: with its layer zeros plays as board; {int((held & true).sum())} of {int(held.sum())} cards called in the enemy's hand are")
