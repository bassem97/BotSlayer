"""royalebot-play with a crforge-trained bot (sim.cr_ppo): each live frame goes to the battle's crforge twin
(sim.cr_live), and at each of the twin's decisions the bot reads our seat's crforge observation -- the one it trained
on -- and its play goes out through Null's game link as RoyaleBot's own plays do.

    python -m sim.cr_play --bot runs/cr/gy16/best.pt --serial 127.0.0.1:16416 [--dry-run] [--greedy]
    python -m sim.rb_loop --bot runs/cr/gy16/best.pt --cr --matches 10      # match after match

A Hero's ability is never pressed: the link takes card plays only (its actions are masked).
"""
import sys
import time

import msgspec
import numpy as np

import sim.cr_live as C
from royalebot import bridge as rb

OUR_FORMS = {"Knight": 1, "FirespiritHut": 1, "IceWizard": 2}  # Null's: Evo Knight, Evo Furnace, Hero Ice Wizard
IN_FLIGHT = 60  # ticks to wait for a sent play to leave our hand before deciding again
LOOK = False  # --look: each play checked against the network's next best and waiting (sim.cr_look)
DUMP = None  # --dump FILE: every 10th frame and every frame of a play, as sim.rb_play's (sim.cr_fidelity reads it)
EAGER = 1.0  # taken off the wait's logit: the imitation bot holds elixir as players do (6.3 on average); in crforge the
# same bot with 0.7-1.4 off beat it 66-69% on the field decks, holding 4.4-5.3 (2026-12-02, sim.cr_net board)
FULL = 9500  # elixir (thousandths) from which the bot never waits: what regenerates at 10 is lost


class CrBridge:
    """RoyaleBot's Bridge interface (step, sent, team) over a crforge twin."""

    def __init__(self, bot, *, team=None, greedy=False):
        import torch

        from sim.cr_net import load

        self.torch, self.greedy = torch, greedy
        self.twin = C.Twin()
        s = self.twin.s
        # the lookahead runs the network 800 times a play: 1.9 s on the CPU, 0.37 s on the GPU (2026-12-03)
        self.device = "cuda" if LOOK and torch.cuda.is_available() else "cpu"
        self.model, ck = load(bot, s, self.twin.v.vocabulary_size, self.device)  # the checkpoint names its network's shape
        self.entities = ck.get("entities", 64)  # last.pt (a resume point) does not record it; cr_ppo uses 64
        self.obs_ints = s.header_ints + self.entities * s.entity_ints
        torch.set_num_threads(2)
        self.look = None
        if LOOK:
            from sim.cr_look import Look

            # 24 take 0.5 s: the link's whole half second. delay 2: live a play lands 2 decisions later than
            # in the simulator (out/_delay.py); told so, the lookahead won 94.0% of 250 delayed battles, not told 87.6%
            self.look = Look(self.model, self.obs_ints, horizon=16, delay=2)
        self.team, self._fixed = team, team is not None
        self.reset()

    def reset(self):
        self.follower, self.last_tick, self.in_flight, self.decision = None, -1, None, -1
        self.before = {}
        if not self._fixed:
            self.team = None

    def step(self, frame):
        if frame.tick < self.last_tick - 100:
            self.reset()
        self.last_tick = frame.tick
        if frame.game_over:
            return None
        if self.team is None:
            self.team = rb.Bridge.detect_team(frame)
        f = msgspec.to_builtins(frame)
        if DUMP and (True or (self.follower and self.follower.prev
                                              and any(a["hand"] != b["hand"] for a, b in
                                                      zip(f["players"], self.follower.prev["players"])))):
            with open(DUMP, "ab") as out:
                out.write(msgspec.json.encode(frame) + b"\n")
        if self.follower is None:
            if frame.tick > 40:  # joined mid-battle: the plays before are unknown, so no twin this battle
                return None
            self.follower = C.Follower(self.twin, self.team, OUR_FORMS)
        hand_before = list(frame.players[self.team].hand)
        t0 = time.perf_counter()
        self.follower.feed(f)
        if self.in_flight is not None:
            slot, card, sent = self.in_flight
            if hand_before[slot] != card or frame.tick - sent > IN_FLIGHT:
                self.in_flight = None
            else:
                return None
        lb = self.twin.lb
        decision = lb.tick() // 5  # the twin writes the seats' observations every 5 ticks: decide once on each
        if decision == self.decision:
            return None
        # the link shows a frame every 10 ticks, the network decides every 5 (as it trained): the decisions that
        # passed unseen are taken here, by waiting only as often as it would have waited through all of them
        missed = min(max(decision - self.decision, 1), 2) if self.decision >= 0 else 1
        self.decision = decision
        self.sync = getattr(self, "sync", [0, 0])
        self.sync[0] += self.twin.hand(self.team) == list(frame.players[self.team].hand)
        self.sync[1] += 1
        obs, mask = self.twin.observation(self.team)
        s = self.twin.s
        if self.twin.lb.done():
            print(f"twin ended at its tick {lb.tick()} (game tick {frame.tick}): no more plays this battle", flush=True)
            return None
        gap, self.looked = frame.tick - getattr(self, "looked", frame.tick), frame.tick
        obs = C.see(self.twin, obs, f, self.team, self.before, gap)  # the board as the game has it, not the twin's
        mask[s.first_ability:] = False  # no ability button through the link
        tiles = s.cols * s.rows
        for k, cost in enumerate(obs[list(s.header["hand_cost"])]):  # the game's elixir, not the twin's
            if cost * 1000 > frame.players[self.team].elixir_milli:
                mask[1 + k * tiles: 1 + (k + 1) * tiles] = False
        C.aim(s, self.twin.names, obs, mask)  # a spell only where it reaches an enemy
        if not mask.any():
            return None
        full = frame.players[self.team].elixir_milli >= FULL and mask[1:].any()
        if full:
            mask[s.wait] = False
        with self.torch.no_grad():
            logits, _ = self.model(self.torch.from_numpy(obs[None, : self.obs_ints].copy()).to(self.device),
                                   self.torch.from_numpy(mask[None]).to(self.device))
            logits = logits.cpu()
            logits[0, s.wait] -= EAGER
            p = logits[0].softmax(0)
            wait = float(p[s.wait]) ** missed
            p[s.wait] = 0
            if self.greedy:
                a = int(logits.argmax())
            elif float(p.sum()) <= 0 or self.torch.rand(()) < wait:
                a = s.wait
            else:
                a = int(self.torch.multinomial(p, 1))
        if a == s.wait or not (0 < a < s.first_ability):
            return None
        if self.look is not None and lb.tick() >= 10:
            first = a
            try:
                a = self.look.choose(lambda S, to, seeds: self.twin.fork_into(S, self.team, to, seeds),
                                     self.team, obs, mask, first)
                print(f"lookahead: {first} -> {a} ({1000 * self.look.last[0]:.0f} ms)", flush=True)
            except Exception as err:  # live 2026-12-03 a lookahead that could not start ended the bot, and two
                # matches were left in their last seconds: whatever it raises, the pick stands
                print(f"lookahead failed, the network's pick stands: {str(err).splitlines()[0][:200]}", flush=True)
            if a == s.wait:
                if not full:
                    return None
                a = first
        slot, col, row = s.decode(a)
        x, y = C.to_world(self.team, col * C.TILE + C.TILE // 2, row * C.TILE + C.TILE // 2)
        hand = frame.players[self.team].hand
        card = hand[slot] if slot < len(hand) else ""
        self.in_flight = (slot, card, frame.tick)
        if frame.tick % 200 < 5:
            print(f"twin: tick {lb.tick()}, {len(self.twin.plays)} plays, dropped {self.twin.desync}, our hand in step "
                  f"{self.sync[0]}/{self.sync[1]}, twin {self.twin.hand(self.team)} real {list(hand)}, "
                  f"{1000 * (time.perf_counter() - t0):.0f} ms", flush=True)
        return rb.Play(slot, card, int(x), int(y), frame.tick)

    def sent(self, ok):
        if not ok:
            self.in_flight = None


if __name__ == "__main__":
    import royalebot.play as P

    if "--look" in sys.argv:
        LOOK = True
        sys.argv.remove("--look")
    if "--dump" in sys.argv:
        i = sys.argv.index("--dump")
        DUMP = sys.argv[i + 1]
        del sys.argv[i:i + 2]
    P.Bridge = CrBridge
    sys.exit(P.main())
