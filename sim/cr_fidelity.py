"""What the crforge bot sees against what is on the live board: a recorded live battle (rb_play --dump) fed to the twin
as live. On every frame each real troop is matched to the nearest twin unit of its side and card (the twin's units
read from a seat's observation and turned back to the battle's frame, sim.cr_live.to_world), and each side's elixir
compared; every `--every` ticks the board is printed. Ends with how far off the twin is, by card.

    python -m sim.cr_fidelity out/frames_1.jsonl
"""
import argparse
import collections
import json

import numpy as np

import sim.cr_live as C


def twin_units(t, seat=0):
    """[(side, name, x, y, hp)] of the characters `seat`'s observation holds, in the battle's frame."""
    o, s = np.asarray(t.lb.observation(seat)), t.s
    e, n = s.entity, int(o[s.header["entity_count"][0]])
    rows = o[s.header_ints: s.header_ints + n * s.entity_ints].reshape(n, s.entity_ints)
    return [(int(r[e["side"]]), t.names[int(r[e["row"]])], *C.to_world(seat, int(r[e["x"]]), int(r[e["y"]])),
             int(r[e["hp"]])) for r in rows if int(r[e["kind"]]) == s.kinds["character"]]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("frames")
    ap.add_argument("--every", type=int, default=300)
    a = ap.parse_args()
    frames = [json.loads(line) for line in open(a.frames)]
    us = frames[-1]["meta"]["local_team"] if "meta" in frames[-1] else 1
    t = C.Twin()
    fol = C.Follower(t, us, {"Knight": 1, "FirespiritHut": 1, "IceWizard": 2})
    hd = t.s.header
    off, missing, extra, el_err, next_at = collections.defaultdict(list), collections.Counter(), 0, [], a.every
    for f in frames:
        fol.feed(f)
        twin = twin_units(t)
        real = [u for u in f["units"] if u["kind"] in (0, 1) and u["name"]
                and not any(c in u["name"] for c in ("Dummy", "dummy", "FloatingCube"))]
        show = f["tick"] >= next_at
        if f["tick"] % 10 == 0:  # the frames dumped on a play are just after it: the twin's observation is 0-4 ticks old
            o = [np.asarray(t.lb.observation(s)) for s in (0, 1)]
            el = [(int(o[s][hd["elixir"][0]])) / 10 for s in (0, 1)]
            el_err += [abs(el[s] - f["players"][s]["elixir_milli"]) / 1000 for s in (0, 1)]
        if show:
            next_at = f["tick"] + a.every
            print(f"\ntick {f['tick']}  elixir real {[p['elixir_milli'] for p in f['players']]}  twin units "
                  f"{len(twin)} real {len(real)}")
        left = list(twin)
        for u in real:
            same = [m for m in left if m[0] == u["team"] and C.base(m[1]) == C.base(u["name"])]
            if not same:
                missing[C.base(u["name"])] += 1
                if show:
                    print(f"  real t{u['team']} {u['name']:<18} ({u['x']:5d},{u['y']:5d})   NOT IN TWIN")
                continue
            m = min(same, key=lambda m: np.hypot(m[2] - u["x"], m[3] - u["y"]))
            left.remove(m)
            d = np.hypot(m[2] - u["x"], m[3] - u["y"]) / 1000
            off[C.base(u["name"])].append(d)
            if show:
                print(f"  real t{u['team']} {u['name']:<18} ({u['x']:5d},{u['y']:5d}) hp {u['hp']:5d}   twin "
                      f"({m[2]:5d},{m[3]:5d}) hp {m[4]:5d}   off {d:.1f} tiles")
        extra += len(left)
        if show:
            for m in left:
                print(f"  twin only t{m[0]} {m[1]} ({m[2]},{m[3]})")
    every = np.concatenate([np.array(v) for v in off.values()])
    print(f"\n{len(every)} unit sightings matched: median {np.median(every):.2f} tiles off, 90% within "
          f"{np.percentile(every, 90):.2f}; real units the twin lacks {sum(missing.values())}, twin units the game "
          f"lacks {extra}; elixir off by {np.mean(el_err):.2f} mean, {np.percentile(el_err, 90):.2f} at 90%")
    for card, v in sorted(off.items(), key=lambda kv: -np.median(kv[1])):
        print(f"  {card:<16} seen {len(v):4d}  median off {np.median(v):.2f}  lacking {missing.get(card, 0)}")
    for card in set(missing) - set(off):
        print(f"  {card:<16} never in the twin ({missing[card]} sightings)")


if __name__ == "__main__":
    main()
