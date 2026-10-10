"""python -m recording.test_rule_scan"""
import random

from recording.rule_scan import scan, spot


def test_spots_mirror_the_lanes():
    assert spot([8, 23]) == spot([9, 23]) == "middle row 23" and spot([3, 17]) == spot([14, 17]) == "bridge (15-18)"
    assert spot([2, 22]) == "lane 19-25" and spot([3, 10]) == "their half" and spot([1, 29]) == "back 26+"


def test_a_finding_counts_only_when_both_eras_say_so():
    rnd = random.Random(0)
    xs, res = [], []
    for era in ("recent", "older"):
        for _ in range(60):
            xs.append({"why": "defender", "card": "Musketeer", "tile": [8, 23], "era": era})
            res.append(-100 + rnd.gauss(0, 50))  # bad in both
            xs.append({"why": "counter", "card": "Giant", "tile": [3, 17], "era": era})
            res.append((150 if era == "older" else 0) + rnd.gauss(0, 50))  # good once, not now
    got = {key[0]: both for key, _, _, both in scan(xs, res, lambda x: x["era"])}
    assert got == {"defender": True, "counter": False}, got


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
