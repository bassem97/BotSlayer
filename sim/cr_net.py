"""The crforge bots' networks. "mlp" is crforge's examples/ppo.py Policy as it is: every unit goes through one small
network and the board is their mean and max, so who stands next to whom is lost (live 2026-12-02: the imitation bot of
that shape was 2.6 times likelier to play when a player played than when one waited, and lost 2-8 to rushes it
answered seconds late). "board" keeps the units apart:

- each unit, the four hand cards and the header are tokens of a transformer, so a unit is read with the others;
- the units are also laid on the arena's 18 x 32 tiles and read by a convolution, and a card's tile is scored from
  that map, so where a card goes is decided from what stands around the tile.

Same inputs, outputs and call as examples/ppo.py's Policy, so sim.cr_ppo / cr_play / cr_look / cr_bc take either;
a checkpoint names its shape under "arch" (none: "mlp").

    python -m sim.cr_net          # both shapes give the same outputs' shapes and keep the mask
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
        tokens = torch.cat([head.unsqueeze(1) + self.kind[0],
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


ARCH = {"mlp": ex.Policy, "board": Board}


def make(schema, vocabulary_size, entities=64, arch="mlp"):
    return ARCH[arch or "mlp"](schema, vocabulary_size, entities)


def load(path, schema, vocabulary_size, device="cpu"):
    """A checkpoint's network, ready to play, and the checkpoint."""
    ck = torch.load(path, map_location=device, weights_only=False)
    model = make(schema, vocabulary_size, ck.get("entities", 64), ck.get("arch")).to(device)
    model.load_state_dict(ck["model"])
    model.eval()
    return model, ck


if __name__ == "__main__":
    import numpy as np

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
