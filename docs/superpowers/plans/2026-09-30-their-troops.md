# Their Troops From Their Clocks Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Label the opponent's troops on BlueStacks the way ours are labelled, so the side model (ours / theirs) can be fine-tuned on BlueStacks crops and judged on both sides before the eyes use it.

**Architecture:** Every deploy, ours or theirs, shows the same deploy clock for about 1.5 s with the troop standing still over it (the unit detector's `clock` class; `recording/bluestacks_units.py` already anchors our labels on it). A clock on their half that is not one of our logged plays is their deploy: the unit-class box standing over it at the second look is theirs. Side crops are cut the way the live eyes and the original side set cut them (the box itself), ours from our labelled frames, theirs from their clocks. `units_check` gains a `theirs` rate measured at their clocks, and a side model is switched in only when both `ours` and `theirs` pass.

**Tech Stack:** Python 3.12, OpenCV, ultralytics (the detector and the side classifier), the repo's plain-assert `test_*.py` modules.

**Spec:** `docs/superpowers/specs/2026-09-28-clash-bot-design.md` ("What they saw": troop recognition, ours / theirs). The branch `units-bluestacks` (plan `docs/superpowers/plans/2026-09-29-units-bluestacks.md`, Task 5 reverted) is where this starts from: its review found the first side-model fine-tune judged on a measure that only saw our own troops.

## Global Constraints

- Lines at most 120 characters; comments and docstrings in plain words, like the rest of the repo.
- No new dependency.
- Nothing under `data/` is deleted; a build refuses a folder that already holds one (as `build()` does).
- The GPU is shared with the live eyes: no build, training or check while a match is running.
- Commits carry no AI attribution.

## Review Focus

- Their clock next to one of our plays (both deploy at the bridge within a second): it must not become a theirs label (test in Task 1: a clock within 2 tiles and 3 s of a logged play is ours, skipped).
- A clock seen once (a flicker, or the last frame of a deploy): no label (test in Task 1).
- Their deploy on our half after a tower falls: still theirs by the rule (a clock not ours), and the crops test does not assume the half (test in Task 2 uses a spot on our half).
- A side model that answers "ours" or "theirs" for everything: the gate needs both rates (test in Task 3: `passes_sides`).
- A recording still being written: skipped with a message, as in `build()` (Task 1 reuses the same open check).

---

### Task 1: Their deploys from their clocks

**Files:**
- Modify: `recording/bluestacks_units.py` (after `last_lag`)
- Test: `recording/test_bluestacks_units.py`

**Interfaces:**
- Consumes: `spawn_frame(cap, frame, at, detector, arena, until)`, `detections`, `_near`, `tile_in_view`, `CLOCK_FROM`, `STEP`, `NEXT_NEAR`.
- Produces: `their_clocks(cap, plays, detector, arena, every=10) -> [(frame, spot)]`: one entry per deploy of theirs (a `clock` box seen at two looks `STEP` apart, not within `NEXT_NEAR` tiles and `CLOCK_FROM + 30` frames of one of our logged plays), `frame` the second look, `spot` the clock's centre in view coordinates. `THEIRS_SCAN = 10` frames between looks (a clock lasts ~15 frames).

- [x] **Step 1: Write the failing test** (append to `recording/test_bluestacks_units.py`)

```python
def test_their_deploys_are_clocks_that_are_not_one_of_our_plays():
    from recording.bluestacks_units import their_clocks
    ours = tile_in_view((3, 17), ARENA)
    theirs = (0.5, 0.25)  # their half
    mine = (*ours, 0.05, 0.05, "clock", 0.9)
    other = (*theirs, 0.05, 0.05, "clock", 0.9)
    with tempfile.TemporaryDirectory() as d:
        write_match(d, "m", [], frames=60)
        cap = cv2.VideoCapture(str(Path(d) / "m.mp4"))
        plays = [{"frame": 2, "card": "Knight", "tile": [3, 17]}]
        # looks every 10 frames from 0: 0, 10, 20 (+3), 30, 40, 50; our clock at 10-20, theirs at 30 and 33
        det = FakeDetector({10: [mine], 13: [mine], 20: [mine], 30: [other], 33: [other]}, by_frame=True)
        got = their_clocks(cap, plays, det, ARENA)
        assert got == [(33, (0.5, 0.25))], got  # theirs once, at its second look; ours skipped
        det = FakeDetector({30: [other]}, by_frame=True)  # seen once: a flicker, or the end of a deploy
        assert their_clocks(cap, plays, det, ARENA) == []
        cap.release()
```

with `FakeDetector` extended to answer by frame index when `by_frame=True` (the frame is what `cap.get(cv2.CAP_PROP_POS_FRAMES)` reports before `read()`; pass the capture to the fake, or have `their_clocks` call `detector.detect(v, frame)`? No: keep `detect(v)`; the fake counts calls and `their_clocks` looks at frames in a fixed order (0, 10, 20, 30, ...; a second look 3 frames after every clock seen), so the test's `per_call` list can be written in that order instead of `by_frame`. Use the existing `FakeDetector(per_call)` with the calls in that order: `[[], [mine], [mine], [mine], [], [other], [other], [], []]` for frames 0, 10, 13, 20, 23, 30, 33, 40, 50 and drop the `by_frame` idea.)

- [x] **Step 2: Run it to see it fail**

Run: `.venv/Scripts/python.exe -m recording.test_bluestacks_units`
Expected: `ImportError: cannot import name 'their_clocks'`

- [x] **Step 3: Implement** (in `recording/bluestacks_units.py`, after `last_lag`)

```python
THEIRS_SCAN = 10  # frames between looks for their clocks (a clock shows ~15 frames)
OURS_FOR = CLOCK_FROM + 30  # frames after one of our logged plays during which a clock near its tile is ours


def their_clocks(cap, plays, detector, arena, every=THEIRS_SCAN):
    """Their deploys in a recording: a clock seen at two looks STEP apart that is not one of our logged plays
    (within NEXT_NEAR tiles of its tile, up to OURS_FOR frames after it). -> [(frame of the second look, spot)]."""
    ours = [(p["frame"], tile_in_view(p["tile"], arena)) for p in plays if p.get("tile")]
    r = (NEXT_NEAR / COLS, NEXT_NEAR / ROWS)
    got, frame, n = [], 0, int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    while frame < n:
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
        ok, f = cap.read()
        if not ok:
            break
        clocks = [b for b in detections(view(cv2.resize(f, (540, 960)), arena), detector) if b[4] == "clock"
                  and not any(0 <= frame - pf <= OURS_FOR and abs(b[0] - at[0]) <= r[0] and abs(b[1] - at[1]) <= r[1]
                              for pf, at in ours)]
        if clocks:
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame + STEP)
            ok, f = cap.read()
            if not ok:
                break
            again = detections(view(cv2.resize(f, (540, 960)), arena), detector)
            for c in clocks:
                near = [b for b in _near(again, c[:2], (0.5 / COLS, 0.5 / ROWS)) if b[4] == "clock"]
                if near:
                    got.append((frame + STEP, near[0][:2]))
        frame += every
    return got
```

- [x] **Step 4: Run the tests: all pass**

Run: `.venv/Scripts/python.exe -m recording.test_bluestacks_units`
Expected: every `ok` line, the new one last.

- [x] **Step 5: Commit**

```bash
git add recording/bluestacks_units.py recording/test_bluestacks_units.py
git commit -m "bluestacks_units: their deploys from their clocks (a clock that is not one of our plays, seen twice)"
```

---

### Task 2: Side crops, ours and theirs, cut like the live eyes

**Files:**
- Modify: `recording/bluestacks_units.py` (a `sides()` after `their_clocks`, and `main()`)
- Test: `recording/test_bluestacks_units.py`

**Interfaces:**
- Consumes: `their_clocks` (Task 1), `label_spawn`'s first label line in `<out>/labels/<split>/*.txt` (our card's box), `src/training/units_dataset.py`'s crop geometry (read it: the box itself, resized to the side model's input; copy its padding and size).
- Produces: `sides(out, matches, to, detector, arena) -> {"ours": n, "theirs": n}`: `<to>/<split>/ours/*.jpg` from our labelled frames (the first line of each label file, the frame's split), `<to>/<split>/theirs/*.jpg` from their clocks (the unit-class box standing over the clock by its feet within `NEAR`, one crop per deploy, the match's split). Refuses a `to` that already holds crops.

- [x] **Step 1: Write the failing test**

```python
def test_side_crops_are_our_labelled_boxes_and_the_units_over_their_clocks():
    from recording.bluestacks_units import sides
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "units_bs"
        for sub in ("images/train", "labels/train"):
            (out / sub).mkdir(parents=True)
        write_match(d, "bot_20260929_000001", [{"frame": 2, "card": "Knight", "tile": [3, 17]}])
        cv2.imwrite(str(out / "images/train/bot_20260929_000001_24.jpg"), np.full((896, 568, 3), 90, np.uint8))
        (out / "labels/train/bot_20260929_000001_24.txt").write_text(f"{IDS['knight']} 0.5 0.8 0.1 0.08\n"
                                                                     f"{IDS['clock']} 0.5 0.84 0.05 0.05\n")
        (out / "data.yaml").write_text(yaml.safe_dump({"names": NAMES}))
        other = (0.5, 0.25, 0.05, 0.05, "clock", 0.9)
        unit = (0.5, 0.22, 0.06, 0.06, "skeleton", 0.6)  # feet at 0.25: standing over their clock
        det = FakeDetector([[], [other, unit], [other, unit]] + [[]] * 9)  # frames 0, 10, 13, then nothing
        got = sides(out, d, Path(d) / "sides_bs", det, ARENA)
        assert got == {"ours": 1, "theirs": 1}, got
        for side in ("ours", "theirs"):
            img, = (Path(d) / "sides_bs" / "train" / side).glob("*.jpg")
            assert cv2.imread(str(img)).shape[:2] == (SIDE_SIZE, SIDE_SIZE)
```

with `SIDE_SIZE = 48` in `recording.bluestacks_units` (what `units_dataset.side_crops` resizes the box to; the live eyes hand the box itself to the classifier, which resizes it the same way).

- [x] **Step 2: Run it to see it fail**

Expected: `ImportError: cannot import name 'sides'`

- [x] **Step 3: Implement**

Read `src/training/units_dataset.py`'s side crop code first and copy its geometry into one helper `side_crop(img, box) -> image` (the box in 0-1 of the image, the same padding, the same output size `SIDE_SIZE`). Then:

```python
def sides(out, matches, to, detector, arena):
    """Crops for the side model: ours from our labelled frames (the first label of each file), theirs from the
    units standing over their deploy clocks (their_clocks). -> counts."""
    out, to = Path(out), Path(to)
    if any(to.glob("*/*/*")):
        raise FileExistsError(f"{to} already holds crops: cut into a fresh folder")
    names = yaml.safe_load((out / "data.yaml").read_text(encoding="utf-8"))["names"]
    got = Counter()
    for f in sorted(out.glob("labels/*/*.txt")):
        img = cv2.imread(str(out / "images" / f.parent.name / f"{f.stem}.jpg"))
        c, cx, cy, w, h = f.read_text().splitlines()[0].split()
        (to / f.parent.name / "ours").mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(to / f.parent.name / "ours" / f"{f.stem}.jpg"),
                    side_crop(img, (float(cx), float(cy), float(w), float(h))))
        got["ours"] += 1
    for log in sorted(Path(matches).glob("bot_*.jsonl")):
        cap = cv2.VideoCapture(str(log.with_suffix(".mp4")))
        if not cap.isOpened() or cap.get(cv2.CAP_PROP_FRAME_COUNT) < 1:
            continue
        plays = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        for k, (frame, spot) in enumerate(their_clocks(cap, plays, detector, arena)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
            ok, f = cap.read()
            if not ok:
                break
            v = view(cv2.resize(f, (540, 960)), arena)
            near = [b for b in detections(v, detector) if b[4] not in NOT_A_UNIT
                    and all(d <= r for d, r in zip(_stands(b, spot), NEAR))]
            if not near:
                continue
            b = min(near, key=lambda b: sum(_stands(b, spot)))
            (to / split_of(log.stem) / "theirs").mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(to / split_of(log.stem) / "theirs" / f"{log.stem}_{frame}_{k}.jpg"), side_crop(v, b[:4]))
            got["theirs"] += 1
        cap.release()
    return dict(got)
```

(The test's fake answers the detector calls in order: `their_clocks` looks at frames 0, 10, 13 (the second look), 20, ... then `sides` looks once more at the second look's frame for the unit: write the `per_call` list in that order; the plan's list above is a sketch, count the calls when the test runs and fix the list, not the code.)

In `main()`, after the sheet: `print("side crops:", sides(args.out, args.matches, Path(args.out).parent / "sides_bs", detector, arena))`.

- [x] **Step 4: Run the tests: all pass**

- [x] **Step 5: Cut the real crops** (no match running)

```bash
.venv/Scripts/python.exe -u -m recording.bluestacks_units --sides --weights models/units/best.pt --out data/datasets/units_bs > data/datasets/sides_bs.log 2>&1
```
(`--sides` cuts from the build in `--out` without building; `data/datasets/sides_bs` must be fresh.)
  Done 2026-09-30 twice. First as planned, over the clock: ours 576, theirs 374, and the strip by eye showed the
  flaw at once: **every clock of ours is blue, every clock of theirs red**, so a side model trained on those crops
  learns the clock, not the troop (trained anyway, Task 4: on clock-free frames it read 0.47 of ours as ours, the
  dataset side model 0.68; kept as `models/sides/bluestacks_v1.pt`, crops as `data/datasets/sides_bs_clock`).
  Ruling: their deploys are the red clocks (`bot.units.clock_theirs`: red minus blue on the face, -86 to -23 on
  ours, +22 to +180 on theirs, measured on 296 and 81 clocks), which also gives the live elixir count their plays
  without the tap memory; and the crops are cut `LATER` = 15 frames after the second clock look, when the clock is
  gone and the troop walks, the unit nearest the spot within 1.5 tiles (`_walker`), for ours and theirs alike;
  `check_theirs` judges at the same moment (lags 15 and 21 after the second look). Counts of the second cut below.
  Expected: `side crops: {'ours': ~570, 'theirs': N}` with N in the hundreds. Look at 20 of each by eye (a strip like the sheet): ours are our troops, theirs theirs. Record the counts here.

- [x] **Step 6: Commit**

```bash
git add recording/bluestacks_units.py recording/test_bluestacks_units.py
git commit -m "bluestacks_units: side crops cut like the live eyes, ours from our labels and theirs from their clocks"
```

---

### Task 3: The check's `theirs` rate

**Files:**
- Modify: `recording/units_check.py`
- Test: `recording/test_units_check.py`

**Interfaces:**
- Consumes: `their_clocks` (Task 1); `UnitEyes.units(f, arena) -> [Unit(name, x, y, ours, air, tank)]`.
- Produces: `check_theirs(matches, units, arena, detector) -> {"n": int, "found": float, "theirs": float}` over the val matches' their-deploys at the second look and 0.6 s later (a unit within 2 tiles of the clock's tile, read as theirs); `passes_sides(ours, theirs) -> bool` (both >= 0.85); the CLI prints a second line per weights: `theirs: N deploys; found F, of those theirs T`.

- [x] **Step 1: Write the failing test**

```python
def test_the_check_scores_their_deploys_read_as_theirs():
    from recording.units_check import check_theirs, passes_sides
    from recording.bluestacks_units import tile_in_view
    with tempfile.TemporaryDirectory() as d:
        write_match(d, VAL, [], frames=60)
        theirs = FakeUnits([Unit("Knight", 9, 8, False, False, False)])  # on their half, read as theirs
        spot = tile_in_view((9, 8), ARENA)
        det = FakeDetector(spot, looks=2)  # a clock at the first two looks of the scan
        m = check_theirs(d, theirs, ARENA, det)
        assert m["n"] == 2 and m["found"] == 1.0 and m["theirs"] == 1.0, m
        assert check_theirs(d, FakeUnits([Unit("Knight", 9, 8, True, False, False)]), ARENA, FakeDetector(spot, looks=2))["theirs"] == 0.0
    assert passes_sides(0.9, 0.9) and not passes_sides(0.9, 0.5)
```

(`FakeDetector(at, looks)` answers a clock for the first `looks` calls: the scan's first frame and the second look.)

- [x] **Step 2: Run it to see it fail**

Expected: `ImportError: cannot import name 'check_theirs'`

- [x] **Step 3: Implement**

```python
SIDES_FROM = 0.85  # the gate for a side model: our troops read as ours, theirs as theirs, this often


def check_theirs(matches, units, arena, detector, lags=(0, 6)):
    """-> over the val matches' their-deploys (their_clocks): n frames, found (a unit within 2 tiles of the
    clock's tile at the second look and 0.6 s later), of those theirs (read as not ours)."""
    n = Counter()
    for log in sorted(Path(matches).glob("bot_*.jsonl")):
        if split_of(log.stem) != "val":
            continue
        cap = cv2.VideoCapture(str(log.with_suffix(".mp4")))
        plays = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        for frame, spot in their_clocks(cap, plays, detector, arena):
            tx, ty = tile_of(spot, arena)
            for lag in lags:
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame + lag)
                ok, f = cap.read()
                if not ok:
                    break
                near = [u for u in units.units(cv2.resize(f, (540, 960)), arena)
                        if abs(u.x - tx) <= 2 and abs(u.y - ty) <= 2.5]
                n["n"] += 1
                if near:
                    n["found"] += 1
                    n["theirs"] += not min(near, key=lambda u: abs(u.x - tx) + abs(u.y - ty)).ours
        cap.release()
    return {"n": n["n"], "found": n["found"] / max(1, n["n"]), "theirs": n["theirs"] / max(1, n["found"])}


def passes_sides(ours, theirs):
    return ours >= SIDES_FROM and theirs >= SIDES_FROM
```

with `tile_of(spot, arena)` the inverse of `tile_in_view` (view coordinates -> tile), added to `bluestacks_units.py` next to `tile_in_view` with a one-line test that `tile_of(tile_in_view(t, ARENA), ARENA) == t` for two tiles. In `main()`, after the first line per weights: `t = check_theirs(...)`; print `theirs: {t['n']} frames; found {t['found']:.2f}, of those theirs {t['theirs']:.2f}`.

- [x] **Step 4: Run the tests: all pass**

- [x] **Step 5: Commit**

```bash
git add recording/units_check.py recording/test_units_check.py recording/bluestacks_units.py recording/test_bluestacks_units.py
git commit -m "units_check: their deploys read as theirs, the second rate a side model needs"
```

---

### Task 4: The side model, judged on both sides

**Files:**
- Modify: `src/config/settings_bluestacks.yaml` (only on a PASS), `docs/HANDOFF.md`, this plan.

- [x] **Step 1: Train** (no match running)

```bash
.venv/Scripts/python.exe -u -m src.training.train_cards --data data/datasets/sides_bs --model models/sides/best.pt --imgsz 48 --epochs 10 --project runs/sides_bs --out models/sides/bluestacks.pt --export "" > runs/sides_bs/train.log 2>&1
```
(48 px, as the original side model: README step 5.) Follow: `Get-Content runs\sides_bs\train.log -Wait -Tail 5`.

- [x] **Step 2: Check both side models on both sides**

```bash
.venv/Scripts/python.exe -m recording.units_check --weights models/units/bluestacks.pt > runs/sides_bs/check_dataset_sides.log 2>&1
```
then the same with a scratch copy of the settings whose `models.sides` is `models/sides/bluestacks.pt` (`--settings <copy>`) into `runs/sides_bs/check_bluestacks_sides.log`. Expected: four numbers per side model, ours and theirs. Record them here and in the handoff.

  Done 2026-09-30 (`runs/sides_bs/check.log`, `check_dataset_sides.log`; the shipped detector, the same 484 play
  frames and 888 frames at their deploys, clock-free): the side model trained on the clock-free crops (338 ours, 696
  theirs; val top-1 0.85, kept as `models/sides/bluestacks_v2.pt`) reads **ours 0.51, theirs 0.89**; the dataset
  side model **ours 0.68, theirs 0.82**. Over the clock, before the fix, the dataset model had read 0.91 theirs: the
  clock was doing the work. The first fine-tune (crops over the clock, `bluestacks_v1.pt`) read ours 0.47, theirs
  0.95.
  Redone after the final review's I2 (their_clocks listed a deploy twice when two scan looks caught its clock):
  the crops re-cut, ours 338, theirs 501 (195 of the 696 were duplicates; the old set kept as
  `data/datasets/sides_bs_dup`), and 588 frames at their deploys instead of 888 (`runs/sides_bs_v3/check.log`,
  `check_dataset_sides.log`): the side model trained on them (val top-1 0.84, `models/sides/bluestacks_v3.pt`)
  reads **ours 0.60, theirs 0.86**, the dataset side model **ours 0.68, theirs 0.83**. Still no PASS.

- [x] **Step 3: Switch only on a PASS**
  No PASS (both need 0.85): the settings keep `models/sides/best.pt`, the better balanced of the two (0.75 against
  0.70 averaged over the sides; after the duplicates' fix 0.76 against v3's 0.73). Next round: more matches (the
  crops are few: 338 ours, 501 theirs), or the side from the colour of the level badge or health bar next to each
  troop (blue ours, red theirs), the way the clock gave it away.

If `passes_sides(ours, theirs)` for the fine-tuned side model and both rates beat the dataset side model's: `models.sides: models/sides/bluestacks.pt` in `settings_bluestacks.yaml`. Otherwise the settings stay, and the line goes in the handoff with what was short.

- [x] **Step 4: Commit**

```bash
git add src/config/settings_bluestacks.yaml docs
git commit -m "eyes: the BlueStacks side model judged on both sides (ours <x>, theirs <y>)"
```

---

## Out of scope, noted

- Their card names from the popup text ("Knight lvl 5" over their deploy): a text read would name their troops for a detector fine-tune too; the side model only needs the side.
- Their deploys while one of ours is within 2 tiles and 4.5 s: skipped, not resolved.
