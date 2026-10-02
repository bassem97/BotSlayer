"""recording.tv_tiles: run as python -m recording.test_tv_tiles."""
from recording.tv_tiles import new_clock


def test_a_play_takes_the_first_clock_of_its_colour_that_was_not_there_before():
    seen = {9.0: [(3, 20, False)], 10.0: [(3, 20, False), (12, 8, True)], 10.4: [(3, 20, False), (12, 8, True),
                                                                                  (14, 22, False)]}
    at = lambda t: seen.get(round(t, 1), [])  # noqa: E731 - the clocks seen at t: (x, y, theirs)
    assert new_clock(at, 10.0, theirs=False) == [14, 22]  # (3, 20) stood there a second before: another play's
    assert new_clock(at, 10.0, theirs=True) == [12, 8]
    assert new_clock(lambda t: [], 10.0, theirs=True) is None  # no clock: a spell, or the tap never landed


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
