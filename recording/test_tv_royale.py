"""recording.tv_royale's screen tests on synthetic 1440x2560 screens: run as python -m recording.test_tv_royale."""
import cv2
import numpy as np

from recording.tv_royale import OK_BOX, REFS, TITLE, buttons, deck, like, watched


def screen():
    return np.full((2560, 1440, 3), 200, np.uint8)


def test_the_list_and_the_result_screen_are_told_by_their_title_and_ok_button():
    title, ok = cv2.imread(str(REFS / "title.png")), cv2.imread(str(REFS / "ok.png"))
    f = screen()
    assert not like(f, TITLE, title, 14) and not like(f, OK_BOX, ok, 15)
    f[TITLE] = title
    assert like(f, TITLE, title, 14)
    f[OK_BOX] = ok
    assert like(f, OK_BOX, ok, 15)


def test_a_watch_button_is_found_and_its_entry_read():
    f = screen()
    cv2.rectangle(f, (1060, 1150), (1340, 1240), (60, 200, 60), -1)  # a green Watch button, BGR
    assert buttons(f) == [(1200, 1195)], buttons(f)
    assert not watched(f, 1195) and deck(f, 1195).shape[:2] == (36, 128)
    cv2.putText(f, "Watched", (600, 700), cv2.FONT_HERSHEY_SIMPLEX, 3, (60, 220, 60), 12)  # the game's green tag
    assert watched(f, 1195)
    assert watched(f, 900) and deck(f, 900) is None  # the entry's top is under the banner



def test_a_match_runs_from_the_list_to_the_result_screen_and_lasts_a_minute():
    from recording.tv_split import matches
    kinds = {0: "list", 5: "play", **{i: "play" for i in range(10, 700, 5)}, 700: "result", 705: "list",
             710: "play", 715: "play", 720: "list"}  # a real match, then a replay opened and left at once
    assert matches(kinds) == [(5, 700)]
    assert matches({0: "play", 300: "play", 600: "list"}) == []  # no result screen: left before the end

if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
