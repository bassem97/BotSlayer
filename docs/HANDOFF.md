# BotSlayer handoff (2026-09-28, night; last updated 2026-10-10)

Read this first when picking the project up in a new Claude session or account. It says what exists, what is
running, what is next and the user's standing rules. Details live in the files it points to.

## What the project is

A Clash Royale bot that plays in BlueStacks on the user's PC: **eyes** read the emulator window (`bot/screen.py`,
`bot/eyes.py`), a **brain** picks a card and a tile (`bot/brain.py`), **hands** tap through adb (`bot/hands.py`), and
`bot/loop.py` runs match after match. Today's brain is hand-written rules (M1). The goal (M2) is a brain that learns
card play by imitation from ~6,700 YouTube match clips: `recording/lessons.py` turns each clip into "lessons" (what
the player saw, which card, which tile), then a model trains on them.

- Design spec: `docs/superpowers/specs/2026-09-28-clash-bot-design.md`
- Plans: `docs/superpowers/plans/2026-09-28-bot-m1.md` (done, reviewed), `docs/superpowers/plans/2026-09-28-m2-lessons.md` (Tasks 1-3 done, 4 gate failed on cards, 5 not started)
- Commands for everything: `README.md` (bot, lessons, card training, footage in `recording/README.md`)

## The user's standing rules (keep them)

- **Scope:** the user said "just focus on the play itself" and handles where it plays. It was agreed early on that
  it plays on the user's private server, Training Camp and friendly battles.
- **Commits:** never add `Co-Authored-By: Claude` or any AI attribution to commits or PRs (user's global CLAUDE.md).
- **After every commit:** check the output for `[graphify hook] launching background rebuild`. If missing, run
  `graphify hook install` and the graphify skill. For doc or image changes, run `/graphify --update` by hand.
- **Never delete footage** (`data/matches`, `data/youtube`, `data/bot_matches`) or offer to. Move things aside
  instead (`data/matches_excluded/`, `data/plays_pilot_v*`). The user deletes by hand when they choose.
- **Downloads** need the user's explicit yes, stating file, source and size.
- **Never log in** or create accounts. **Never spend** gems, gold or other in-game resources (no card upgrades, no
  paid challenge restarts) unless the user does it.
- **No anti-detection work.** Catalyst (another project's tool) is read-only.
- The user often runs long commands (downloads, crops, full runs) in their own PowerShell terminal: give them the
  command. They have also asked Claude to run the bot itself ("run the command automatically").
- The user talks casually and wants results, short answers, and the win rate tracked every time.

## Environment

- Windows 11, repo at `C:\Users\basse\Desktop\SyntaxEror\BotSlayer`, Python 3.12 venv in `.venv` (uv's own venv launcher
  is blocked by Windows App Control: `py install 3.12` + `py -V:3.12 -m venv .venv`, then `uv sync`).
- GPU: RTX 5070 Ti laptop (CUDA 12.8 torch). ffmpeg with NVENC.
- BlueStacks portrait 1440x2560, adb on at `127.0.0.1:5555`, game account "BotSlayer" (~550 trophies, level 52).
- **Since 2026-11-27 the game runs in MuMu Player (6.8, NetEase), not BlueStacks** (the user's choice; the Android
  Studio emulator `clash_pixel` was tried first and the game's protection crashes it on start: don't work around that).
  Instance 0 renamed "BotSlayer", phone mode 1440x2560 dpi 640 like BlueStacks (so `settings_bluestacks.yaml` and every
  calibration still apply), performance and GPU "high". adb `127.0.0.1:16384` (the bot's default now); `bot.screen`
  captures the window "BotSlayer" / child "MuMuNxDevice" (721x1282 at 60 fps). CLI:
  `"C:\Program Files\Netease\MuMuPlayer\nx_main\MuMuManager.exe" info -v 0` (state), `control -v 0 launch` / `restart`,
  `setting -v 0 -a` (all settings). BlueStacks still works: `--device 127.0.0.1:5555` and `WindowCapture(*BLUESTACKS)`.
- Tests are plain scripts, all pass (42 + 13 + 6 + 5 + 3 + 2 + 1):
  `python -m tests.test_bot`, `tests.test_smoke`, `tests.test_tags`, `recording.test_lessons`,
  `recording.test_split_matches`, `recording.test_crop_game`, `recording.test_fit_layout`.
- Claude's memory for this project (same PC): `C:\Users\basse\.claude\projects\C--Users-basse-Desktop-SyntaxEror-BotSlayer\memory\`.
  Some of it is older than this file; where they disagree, this file is newer.

## Git

- Everything is on **`main`** since 2026-09-29 evening: `bot-m1` and `m2-lessons` were fast-forwarded into it and
  deleted; `origin/main` (https://github.com/bassem97/BotSlayer.git) matches. Work on `main` or a new branch per
  milestone; push only when the user asks.

## The bot today

```bash
.venv/Scripts/python.exe -m bot.loop --matches 10                  # Giant starter deck (default --deck giant)
.venv/Scripts/python.exe -m bot.loop --matches 10 --deck logbait   # Log Bait set in the game
.venv/Scripts/python.exe -m bot.loop --stats                       # win rate per day, per deck, all time
.venv/Scripts/python.exe -m bot.scorecard --since "2026-09-30 14:13"  # per brain: first tower lost, spells, answers
```

- Between matches it taps only known buttons (`bot/templates/screens.yaml`): Battle, the result screen's OK, Trophy
  Road's OK, and **Play Again** (while matches are left; OK after the last). No Play Again (Classic Challenge):
  it presses OK and then Battle.
- Unknown screen for 15 s (60 s right after Battle), or a known screen for 60 s without a tap: it says so and saves
  a screenshot to `data/bot_matches/unknown/`. F12 stops it; closing BlueStacks stops it.
- **Results:** each match's winner is read from the result screen ("WINNER!" over our banner or the opponent's) and
  appended to `data/bot_matches/results.csv` (time, result, clip, source, deck), with the result screen saved in
  `data/bot_matches/results/`. Every battle is recorded to `data/bot_matches/bot_*.mp4`. The loop prints to the
  terminal only; `data/bot_matches/run_*.log` exist only for runs Claude started with the output redirected.
- **Win rate so far:** Giant deck 32-42 (43%) over 74 matches (2026-09-29: 2-1 with the detector's tank flag, the
  old card model; a 4th match stopped by the user). Log Bait 0-3, all before the fix below.
- **Log Bait** (`LogBaitBrain`): the most played version in the clips (Goblin Barrel, Princess, Goblin Gang, Knight,
  Inferno Tower, Rocket, The Log, Ice Spirit; evos Goblin Barrel + Knight). The first batch (Classic Challenge) went
  0-3 because the rules never threw the Goblin Barrel and kept Rocket for 9 elixir: both clogged the hand. Fixed in
  `d9b6478` (Barrel from 4 elixir, Rocket from 8, counter on the other lane while defending), **not yet tested
  live**. The challenge ended at 3 losses; its Restart costs 10 gems (the bot never taps it; the user's call).
  The air/ground gap (a Log on a Minions swarm) is closed by the unit detector below once its weights exist.
- The Giant deck's typical loss (read off 55 recordings): it drops one princess tower and never takes one back.
- **Every brain plays under the tower finisher** (`Finisher`, `bot/brain.py`, since 2026-09-30; results under
  `-finish` labels): the eyes read the enemy towers' HP numbers (`State.tower_hp`), and a spell goes on a tower the
  spells in hand can take (Fireball 75 + Arrows 42 on a tower at our level 5, measured) once nothing of ours has
  hit it for 2 s. Each play's note in the match's `.jsonl` keeps the towers' HP. Details below (2026-09-30, 11:14).
  In the last 8 s of overtime every spell goes on their weakest tower (the lower one loses a draw); the eyes read
  the match clock for it (`State.time_left`, `State.overtime`; noted as `left`, `ot`).
- **Spells only where they kill** (rules and guarded, since 2026-09-30 15:20; results under `giant-v3`): with the
  unit detector's names a spell needs 3 (Arrows) or 2 (Fireball) enemy troops it kills under it where they will be
  (1.5 tiles on toward our tower), and the net never sees a spell without such a target. Details below (13:30).
- **A troop for every push, their deck as it shows** (on `main` and pushed since 2026-09-30 18:00; results under
  `giant-v4`; its A/B 6-4 against today's rules' 5-5, the first tower lost by 60 s in 2 of 10 against 6 of 10,
  median 84 s against 26 s): under attack, a lane without a troop of ours sent there in the
  last 6 s gets one (the net's, if it plays one there, else the rules' defender in front of the push); an air group
  gets a defender that hits air; each deploy of theirs is named by the troop on its red clock (`State.their_cards`),
  and their Hog Rider gets the Mini P.E.K.K.A. `python -m bot.scorecard` scores each brain beyond its win rate.
  Details below (15:30).
- **Spells with a real target, the counter-push** (branch `spells-counter`, **not merged**; results under
  `giant-v5`): a frame the detector saw no one on has no spell target (it fell back to the badge count rule), a
  troop named like one of our deck's counts only once they deployed that card, and a push of theirs met by our
  troop and beaten gets the Giant at that lane's bridge. Details below (18:00).

## M2 (lessons) status

1. **Footage:** `data/matches` holds 6,674 match clips, one per match, cut from `data/youtube` (mostly Ryley). Today:
   82 new Mohamed Light videos were cropped and split (`data/youtube_uncropped` originals were deleted by the user
   after checking every one had its cropped copy). 99 clips that aren't full-screen battles (tournament broadcast,
   spectating, drafts, menus) were moved to `data/matches_excluded/` (see its README.txt).
2. **Deck index:** `data/matches_decks.csv`: cards read in each clip (10 points per clip; 6,640 clips, 4,862 with
   all 8 cards). Answer "which deck is played most" from it instead of re-reading clips.
3. **Card model fix (the gate blocker):** the pilot gate needs >= 90% of 100 plays with the right card and was at 86%
   because 25 of 120 cards had no class. Today 45 of 57 unnamed crop groups in `data/cards/_unsorted_m2` were named
   by matching them to RoyaleAPI's card art (`data/cards/_reference/cards-150`, zoom-aware match, >= 0.75 with a
   clear gap, the rest checked by eye); 11 unsure groups stay unsorted (`names.txt` there). 11,462 crops were moved
   into `data/cards/<card>/`; the dataset was rebuilt (155 classes).
4. **Card model training was stopped by the user at epoch 24/50** (val top-1 0.992 already). `models/cards/best.pt`
   is still the round-4 model; `runs/cards/train/weights/last.pt` resumes it whenever wanted:
   ```bash
   .venv/Scripts/python.exe -c "from ultralytics import YOLO; import shutil; m = YOLO('runs/cards/train/weights/last.pt'); m.train(resume=True); shutil.copy(m.trainer.best, 'models/cards/best.pt')"
   ```
   If `runs/cards/train/results.csv` already shows epoch 50, just copy `runs/cards/train/weights/best.pt` to
   `models/cards/best.pt`.

5. **Unit detector and side model (new, 2026-09-28 night).** After analysing hastylmao/hasty-cr (clone at
   `C:\Users\basse\Desktop\SyntaxEror\hasty-cr`; a deterministic simulator + PPO for 2.6 Hog Cycle: its RL agent never
   won a real match and its live rule bot lost at 5,500 trophies, so the user chose to stay on the imitation route
   and borrow only its perception recipe), wty-yy's Clash-Royale-Detection-Dataset (MIT, 6,939 hand-labelled frames,
   201 classes, every box flagged ours/theirs) was cloned to `data/detection/`. `src/training/units_dataset.py`
   builds `data/datasets/units` (YOLO detection) and `data/datasets/sides` (31k 48 px crops, ours/theirs);
   `train_units.py` and `train_cards.py` run on them unchanged (README step 5). **Result:** detector val mAP50
   0.953, side model 0.983. It must see the arena framed like the dataset (`bot/units.py` DATASET_VIEW: arena only,
   no card bar). It reads YouTube clips well but most BlueStacks troops only at 0.26-0.40, so live threats stay with
   the badge finder and take air/tank from the detector (`enrich`); fine-tune on our frames next (plan Task 4b).
   Training was launched in the
   background: the side model (50 epochs, val top-1 0.984 at epoch 40) -> `models/sides/best.pt`, then the detector
   (yolo11s, 100 epochs at 960 px, hours) -> `models/units/best.pt`; logs in `runs/sides/train.log` and
   `runs/units/train.log`. If the detector run was interrupted: `runs/units/train/weights/last.pt` + resume, as
   with the card model. `bot/units.py` (commit 5bae40f) turns detections into `State.units` and `Threat`s that
   know air from ground and tanks (a Log never goes on a flying swarm); the eyes fall back to the level-badge
   finder until `models/units/best.pt` exists. Lessons now carry `units` (name, tile, ours) seen before each play,
   empty until the detector exists: **run the full lessons extraction only after the detector has trained**, or
   the 17 h run has no units in it.

### Next steps, in order

**Now (2026-09-29, 01:30):** the full lessons run is going in the background (`--jobs 5`, the user's choice; ~13 h;
log `data/plays/full_run.log`, follow it with `Get-Content data\plays\full_run.log -Wait -Tail 5`; it ends with `exit 0`
and the summary). M2 part 2, the learned brain, is built and reviewed (plan `docs/superpowers/plans/2026-09-29-m2-brain.md`,
Tasks 1-6 done; ledger `.superpowers/sdd/2026-09-29-m2-brain/progress.md`). When the run ends: plan Task 7 (train,
offline test, record). A smoke on 5% of the data: it beats a random legal move and places cards better than the rule
brain, but picks the pro's card about as often as the rule brain (0.437 vs 0.449) and almost never decides to play by
itself (timing from one snapshot is near chance): see the plan's M3 section.

**2026-09-29, 16:47: the full lessons run is done and M2 is done (plan part 2, Task 7).** 6,618 clips, 262,003 plays
(151,599 with a tile), 299,839 waits. The brain trained on all of it (`models/brain/best.pt`, best epoch 4 of 10;
the 3,511-clip model kept as `best_morning.pt`) **passes the offline test**: card 0.353, card + tile within 1 0.073
on unseen videos (rule brain 0.037 / 0.003, random 0.264 / 0.007); on the plays the rule brain made it beats it
overall (0.412 vs 0.359 card, 0.093 vs 0.028 card + tile) but not on the starter deck's cards (0.417 vs 0.701
card, 0.067 vs 0.078 card + tile): **mostly the metric, see "After Task 7" below**. It rarely decided to play by
itself (8.4% of the pros' plays): fixed after, see below. Tables in the spec's "Brain (M2-M3)". Left for the user: the live hybrid test
(plan Task 7 Step 4b), then M3.

**2026-09-29, 21:45-23:30: the unit detector fine-tuned on BlueStacks (plan `docs/superpowers/plans/2026-09-29-units-bluestacks.md`,
branch `units-bluestacks`).** The bot's play logs label our own troops for free: the troop stands at the deploy
clock's spot the frame the clock goes (`recording/bluestacks_units.py`; the tapped tile at 1.2-2.0 s was the clock,
a bystander or a tower bar: 16 of 40 boxes wrong, then 7 of 40 with the clock anchor). 943 frames from 50
matches, mixed with the dataset, 15 epochs from `best.pt` -> `models/units/bluestacks.pt` (the last epoch: the
trainer's pick was chosen by the pseudo-labelled towers). On held-out matches (`recording/units_check.py`, plays
that landed only: 39% of the logged plays never did): found 0.57 -> 0.60, read as ours 0.56 -> 0.68, named right
0.48 -> 0.62, both 0.40 -> 0.53; the original dataset's val mAP50 0.945. Short of the plan's 0.70 gate, better on
every count, so `settings_bluestacks.yaml` uses it (the YouTube layouts keep the dataset model).
**Reviewed overnight (2026-09-30, the Opus review of the branch):** the labeller was wrong in ways the sheet could
not show (box centres compared with the clock's spot, where the feet stand: most of our troops fell back to the
guessed box, and 357 Archers/Minions frames were written with no box of ours, teaching them as background),
`--lr0` was ignored under `optimizer=auto` (this fine-tune ran AdamW at 0.00005), a neighbouring play's clock could
take over a search, and the side model had been judged on a measure that only saw our own troops. All fixed
test-first (commits de17f68, eae3277, d9dcd33, d4daf0b): a unit is ours by its feet; the frame is the second look
with the clock (the troop stands still over it; the first clock-free frame had it a tile away); a multi-unit card
needs two boxes; a play's window ends before a neighbour's clock; `--lr0` names SGD and `--keep last` copies what
ships; the check finds the clocks with one reference detector for every weights; the settings' side model went
back to the dataset's. The rebuilt set (576 frames, 0 of 50 crops wrong by eye; Archers and Minions unboxed, the
dataset model does not see them at the spot) retrained at SGD 0.002 scored **worse** on the fair check (484
frames, the same for every model): last epoch found 0.46 / ours 0.63 / name 0.56 / both 0.50, epoch 7 0.54 / 0.64
/ 0.56 / 0.50, against this first fine-tune's 0.60 / 0.68 / 0.62 / 0.53 and the dataset model's 0.57 / 0.56 / 0.48
/ 0.40. So **`models/units/bluestacks.pt` stays the first fine-tune** (kept as `bluestacks_v1.pt`; the SGD run as
`bluestacks_sgd.pt`, its epoch 7 as `bluestacks_e7.pt`). Two controlled runs settle why. Run B, the rebuilt set
with the first fine-tune's own training (AdamW at 0.00005), found 0.50 / 0.60 / 0.56 / 0.48 (`bluestacks_auto.pt`):
not the learning rate. The size test, the first build's labels cut to the rebuilt set's 431 frames, found 0.58 /
0.67 / 0.62 / 0.53, the first fine-tune within 0.02 (`bluestacks_small.pt`): not the size. The rebuilt labels make
the weaker detector, and the likeliest part is the moment: they show the troop standing over its clock, the first
build (and the check, and the live eyes) the troop walking, the clock gone. **The walk round confirms it**
(`bluestacks_units --walk`: the first look after the clock went, the rules unchanged; `bluestacks_walk.pt`): found
0.61 / ours 0.64 / name 0.65 / both 0.53, a tie with the first fine-tune within the check's noise, so
`bluestacks.pt` stays the first fine-tune and the walk model waits beside it. By eye about 10 of its 50 boxes are
guesses on grass beside a troop that has walked off (the clock round had none and the weaker detector): the next
round should take the detector's box within the walking reach and never guess, and use more matches.
The side model: the dataset's reads 0.68 of ours as ours and 0.83 of theirs as theirs (the shipped detector,
their troops judged 1.5-2.1 s after their clock, each deploy once); the fine-tuned ones, trained on crops cut the
same way, read 0.60 / 0.86 (`models/sides/bluestacks_v3.pt`) and 0.51 / 0.89 (v2, crops with duplicates), and the
first one, cut over the clock, learned the clock's colour (0.47 / 0.95). None passes 0.85 on both sides, so the
settings keep the dataset's (`docs/superpowers/plans/2026-09-30-their-troops.md` Task 4).

**The final goal (user, 2026-09-30): the bot beats a human Clash Royale player, in a friendly match.** The
opponents on the user's custom server are already real players (the user's bot-testing community, playing the bot
to train it; user, 2026-09-30), not an AI: every win rate in `results.csv` is against humans. Humans punish a
leak, attack when the bot is low, and see a brain that never spends on spells or a tank killer. Weigh the work
below by what a human would exploit.

**2026-10-01, 16:30-20:50: v9, Fireball on Barbarians (branch `v9`: 16b06d6, ac2ef8d, from `main` = v7; the
user's idea; not merged).** Barbarians were in 27 of the 48 pushes that took a tower from v6 and v7 (the loss study,
branch `steady-score`) and no spell went on them: `SPELL_KILLS` leaves them out since 2026-09-30 (24 Fireballs and
40 Arrows on Barbarians that outlived both at our level). v9 counts them as a Fireball's on 3 or more
(`SPELL_CRIPPLES`, `CRIPPLE_NEEDS`, `spell_worth`: the target worth the most, kills and cripples each against their
own need; cripples on our half and the river only), for the rules and unhidden for the net. The Opus review's one
important finding (2 Archers on their half took a Fireball meant for 5 Barbarians at our tower) fixed test-first
(ac2ef8d). **v9 against v7** (`data/bot_matches/run_v9_1001.log`, 17:06-20:47, stopped 18:03-18:47 when BlueStacks
closed and 19:10-19:52 on a lost connection, both matches unread and not counted; blocks of 5, the order flipped
after the second round; `runs/review/scorecard_vs_v9_1001.log`, scored with `steady-score`'s scorecard): **v9 14-6,
v7 7-12** (and one result unread); margin +0.40 against +0.05, hp60 603 against 1081, a tower lost in 9 against 14
of 20, taken in 11 against 12 (sooner, 94 s against 124 s). One-sided p that v9 beats v7: **wins 0.028**, margin
0.12, hp60 0.16. Its spells "kill nothing" 77% by the scorecard (cripples aren't kills; troops under each 1.57
against 1.14). v9's blocks went 5-0, 2-3, 5-0, 2-3, v7's 2-3, 3-2, 1-3, 1-4; trophies rose 765 to ~1,100 over the
day, mostly on v9's wins, so v7's blocks after them met stronger players; the order flip evens part of it.
**The Finisher bug the user saw** (match 6, v7, 17:26): our Giant's last hit took their tower from 56 to rubble, the
56 unchanged for 2 s, and a Fireball went on the rubble while their Barbarians stood by it. Fixed on branch
`finisher-fix` (e69904e, on top of `v9`): no tower spell while a troop of ours stands at that tower.

**2026-10-02: v10 (the detector `bluestacks_1001.pt`, branch `detector-1001`) is no better; the woken-king fix.**
**The king fix** (2d8e671, on main): a princess tower down wakes their king and changes its look for good, and the
tower tracker read the king as destroyed from then on, so the Finisher never threw at a king (the user saw a king left
at 52 HP, Fireball in hand). A king now never reads destroyed. Every Finisher result before it had the bug.
**v10 against v9** (`data/bot_matches/run_v10_1002.log` without the fix: v10 6-4, v9 4-2; then both with the fix,
`run_v10k_1002.log`, labels giant-v10k / giant-v9k): **v10k 9-11, v9k 13-9**; one-sided p that v10k beats v9k 0.89.
`bot.scorecard --vs` printed no rows for these labels (not looked into). Main stays v9k with `bluestacks.pt`.
**TV Royale labels:** 31 matches -> `units_tv_walk3` (132 frames); `bluestacks_tv.pt` (1001 fine-tuned with them)
names 0.51 of other cards' troops right on the TV val matches against 1001's 0.31, but finds fewer (0.24 against 0.30;
`units_check --all-cards`), and ties 1001 on our own matches: not wired in. Next: boxes for every troop, not only ours.
`bot.scorecard --since` takes "YYYY-MM-DD HH:MM" with a space: "2026-10-02T14:20" sorts after every row and prints
none (that was the empty --vs above). Properly scored: margin +0.18 (v10k) against +0.17; v10k lost less HP in the
first minute (687 against 1,251, p 0.033) and its spells killed more (0.88 a spell against 0.24; none in 52% against
82%): the new eyes aim spells better, not yet into wins.

**2026-10-02 evening (branch `loop-stop`, the user away):**
- **Stop file:** `data/bot_matches/STOP` makes the battle being played the last (OK, not Play Again, then the menu);
  `bot.loop` refuses to start while it's there; the A/B runner checks it between blocks. Live: touched in match 2 of
  3, the bot stopped at the menu after it. Twice today a stop at the result lost the race with Play Again.
- **Reward screens:** after its 15 s an unknown screen is tapped at two empty spots by turns (the arena's middle, the
  bottom middle: Trophy Road's OK), at most 60 taps (the user's OK). A chest stalled the A/B 30 min today.
- **TV Royale, both sides:** `tv_royale --channels 2` (Ultimate Champion, then the left arrow to Royal Champion; left
  alone it slid down to Arena 1), 20 more matches (51 in all). `lessons --theirs` reads their hand too (the TV layout
  now has their next card and elixir boxes) into `their_plays.jsonl`; `recording.tv_tiles` gives both sides' plays
  their tile from their deploy clock (ours blue 1,138 of 1,245 troop plays, theirs red 1,328 of 1,422; 89% of theirs
  on their half) and writes the play logs; `units_tv_both`: 421 frames (132 with ours only), 62 classes boxed.
- **Today's lost towers** (`runs/review/loss_report_1002.txt`, `loss_deep_1002.txt`, the 28 of the v9k/v10k A/B):
  still met in time and lost (26 of 28). Against yesterday: our elixir when the last push began median 4.6 (3.1),
  the tower 800 HP (955); still 1 or 2 of ours into it (1 alone in 9), 6 s apart; 14 pushes had a troop Arrows kills
  and 11 defensive spells went. Barbarians in 14. The lever left: more of ours at once into a big push.
- **v11** (branch `detector-both`: v9k with `bluestacks_both.pt`, 1001 fine-tuned with `units_tv_both`): TV val
  (410 play frames) names 0.37 (1001 0.20) but finds 0.20 (0.27); a lower unit_min_conf finds more and names fewer,
  0.35 stays best. **v11 against v9k** (`data/bot_matches/run_v11_1002.log`, 22:26-00:15): **v11 4-11, v9k 8-7**.
  Not adopted: main stays v9k with `bluestacks.pt`. Three detectors from our and TV frames (1001, tv, both) have now
  failed to win more: the TV labels' unboxed troops teach background; more labels per frame before another try.

**2026-10-03: A/Bs of small changes stopped; the bug hunter instead (main: v13).** 20 matches a side sees only a
25-30 point difference: v8, v10, v11 and **v12** (branch `v12`: a push answered until the elixir sent covers it;
10-10 against v9k's 12-8) all came out flat. The biggest gains were plain bugs a person saw. **`bot.bughunt`** reads
the recorded matches again (2 frames a second, cached in runs/bughunt/) and lists each mistake with the match and
second: elixir leaks, spells on rubble, missed finishes, refused taps, towers lost with elixir held, pushes left
alone. Every kind was checked by eye before trusting it, and three were wrong at first: "wasted spells" (6 of 6 had
troops under them: the detector misses them, the badges start a row past the river: removed), our troops by the
detector (it misses ours: the play log instead), a tower's fall (the tracker says so 8 s late: counted back). Over 114
matches (2026-10-02 14:20 to 10-03 02:38) it then found **v13**'s two bugs: the bot froze 16 s at 6-9 elixir while a
push took a tower to 38 HP, the hand the Mini P.E.K.K.A (kept for their tank), two spells and the Giant (now the
tank killer goes when no other defender is in hand and the net would wait); and it sat on full elixir 4-11 s at 5
matches' starts (the net may wait at full with no threat: now at 9 it plays its best card). v13's first 10 matches
(5-5): 1 finding, a tower lost after the bot did defend: none of either bug. Keep running it after each batch.
v13 over 30 matches: 16-14, 0 real findings. **v14** (merged on the user's say, 2026-10-03 16:20): a spell on our half
is worth it when the cards it kills or hurts there cost at least the spell (bot.brain.spell_value; Arrows hurt
Archers, Bombers, Firecrackers), from the user's "even Archers alone are worth Arrows" after Archers and a Bomber
crossed unanswered. 20 matches: 7-13, 0 findings; Arrows 1.2 a match against v13's 0.8. Not a fair comparison: the
trophies rose ~1,100 to 1,300 over the day, v14 played last against stronger players. To compare two versions
fairly, alternate them match by match.

**2026-10-04 night: v17 (branch `hog-spot`, not merged; the user decides), alternated with v15 (main): 28-22 against
23-27 over the night's first 100 alternating matches.** v15 = v14 + the Mini P.E.K.K.A on a Hog Rider or Battle Ram
seen once. v16 (branch `enemy-level`) reads their king's level badge (`bot.eyes.read_level`, digits 2 and 4-8) and
sets our level-3 spells' kill lists from `bot/card_levels.json` at that level; 5-5 in its only 10. v17 = v16 + the
user's three: the Mini P.E.K.K.A on their spot for a Hog Rider ((2, 21) / (15, 21), from a screenshot); for a Giant,
at the bridge when its elixir was there as the Giant came, else that spot a tile toward the middle ((3, 21) /
(14, 21)), and always in the tank's face (2 rows on from its badge, never behind it); spells led where the troops
will be. **The spell lead, measured** (`out/spell_land.py`, `out/spell_aim.py`, `out/lead_eval.py`): a spell lands
1.18 s + 0.088 s a tile from our king tower after the look it was decided on (Fireball, 102 seen by the detector;
Arrows 1.44 + 0.075, 24), about 2.3 s on our half; the card leaves our hand 0.2 s after the look (`out/tap_lag.py`),
the rest is the game. Leading a troop by its measured velocity missed by a median 3.0 tiles (whole tiles a second
apart, times 2.3 s); moving or not from it, then its card's official speed toward our tower: 1.6 tiles, 65% within
a Fireball's radius against the old flat 1.5 tiles' 48% (223 tracked troops; `bot.brain.ahead`, SPEED, MOVING).
**What loses** (`out/tower_damage.py`, 86 losses of 10-03): Barbarians did the most damage to our towers (35,600 in
48 matches), then Knight (11,000); by their level (read off recordings): level 6 19-10, level 7 101-101, level 8
6-16. Our elixir when a push crosses is the same in wins and losses (median 4.1; under 3 in 24% of both, ~2,000
pushes): a reserve rule would not help.

**2026-10-04 to 10-06: v17 merged, then v18-v22 on main (each from the user or the pros' lessons).**
- **Our levels off our deck** (`bot/deck.py`): at the menu, before a run's first Battle, the loop taps the Cards tab,
  reads each Battle Deck card's "Level N" (the card classifier names the art, the tower-HP digit templates read the
  number) and taps back to Battle; `bot.brain.set_our_levels` sets the Finisher's tower damage and our spells' kill
  lists (the user upgrades between runs: on 10-04 Fireball 3 -> 6, Arrows 3 -> 7). Not after Play Again (the
  user: cards don't upgrade themselves), not in friendlies or watch mode.
- **v18**, Barbarians (the user): a Fireball on 3 or more; Minions when nothing with them hits air, else a Knight in
  front first, the Minions after; a Mini P.E.K.K.A 4 rows on, never on top; Archers in the middle, never behind the
  tower.
- **Each play says why** (the play log's `why`, printed after each play): finish, tank, spell, barbarians,
  defender, counter, snipe, giant behind the king, net, net at full elixir.
- **v19**, the Giant behind our king tower at full elixir, (8, 30) or (9, 30), in the rule brain's lane (away from
  their last attack): the pros' Giant at the back (the lessons: (8, 31) the most played back tile, 51 of 113).
  The user asked why it wasn't taken from the 6,600 matches: **look in the lessons first** (data/plays/*/
  lessons.jsonl: card, tile, the units on the board) before guessing a placement.
- **v20**, the user's snipe: their Wizard (Witch, Executioner, Electro/Ice Wizard, Musketeer) within 6 tiles of
  our Giant gets the Musketeer 3 rows behind the Giant; she is kept for it while one is coming.
- **v21**: a spell on troops it kills only when those cards cost at most an elixir less (a Fireball on Skeletons
  and an Electro Spirit, the user).
- **v22**: Musketeer and Archers defend from the middle, (8, 23) or (9, 23): the pros (Musketeer 62% of 244
  defensive plays, Archers 56% of 644; behind the push's tower 7% and 4%). The Giant's lane from behind the king:
  the pros split 19-19 against their last push's lane, so it stays as it was.
- **Results:** v18 9-11, v19 6-4, v21 17-22 (nearly all against level 8, our cards 5-9).
- **One bot at a time** (`data/bot_matches/bot.lock`): on 10-05 18:02-18:41 a queued run started at once and two
  bots tapped the same game; those 21 results are labelled `-twobots` (original file: out/results_backup_1005.csv).
- **Branches cleaned (10-06):** only `main`; the experiments that lost their A/B are tags `archive/detector-both`
  (v11, 4-11), `archive/detector-1001` (v10), `archive/v12`, `archive/v8`, `archive/punish-rule`.
- **The learned brain retrained** on the pros' lessons plus the bot's own wins since 10-03 (`data/bot_wins/`, hard
  links to 209 win clips; lessons in `data/plays_bot/`, x5): `models/brain/wins.pt`, `train_wins.log`. Offline it
  copies the bot's held-out wins better (card 0.61 against 0.55, card and tile within 1 0.34 against 0.23, plays when
  they played 0.68 against 0.20), but **in matches it lost**: alternated with best.pt (`bot.batches --models`) on
  10-06, best 12-8, wins 9-11. best.pt stays the default.
- **v23** a Skeleton Army always worth Arrows (swarms count in full from 4 seen; more than 3 Skeletons are an army);
  **v24** a defensive spell only after its target stayed worth it on every look for 0.4 s (a one-look misread threw
  Arrows on nothing); **v25** their Mortar or X-Bow gets Minions (it can't hit air), else the Mini P.E.K.K.A or Knight
  under it, else a Fireball, at our bridge in its lane (all three the user's, 10-06).

**2026-10-07 to 10-10: measure first, the situation bank, the value model (v30-v35).** The user felt the bot learned
nothing: 48.5% over 1,035 matches, flat since 09-30 across 28 versions; 10-50 matches a version can't tell 3 points
from noise, and the server matches by trophies, so a better bot meets stronger players (the account went ~550 to
~1,900 trophies; since 10-10 01:30 their kings are level 9, ours 5-9).
- **Measure:** results.csv has `their_level` (bot.loop --stats prints the win rate by it); each batch's summary in
  runs/review/batches.txt carries bot.scorecard's margin (steadier than 10 results). Level 9 is read since v34 (it
  read as 5 or 8 before: our spells' kill lists were set for level 5).
- **The situation bank** (`python -m bot.situations`; list in tests/situations.jsonl, clips in data/situations): moments
  of recorded matches with what the bot should have done, replayed through the live eyes and brain (watch mode).
  Every bug hunter incident or user screenshot goes in it; every version must pass it before it plays. 5 of 5 on v35.
  Kinds: play, card:X, no-card:X, lane:left*N, row:X>=N, tower, @FROM-TO. Open loop: a played card is out 5 s, the
  elixir seen adds back the recorded bot's spends.
- **The value model** (`recording.value_data`, then `recording.value_model`; runs/value/report.txt): each play with
  the princess towers' HP swing over the next 15 s. On 159 matches the state predicts it (AUC 0.71) but the play adds
  almost nothing (R2 +0.006): no ranker of plays yet. Each rule's swing over the state's prediction: finish +185,
  counter +130 +- 49, rush +115, net at full +96, net +16, the rules' defender -25 +- 13 (1,926 plays), giant behind
  the king -39. v35 widened the counter-push from that.
- **The deck-tuned net** (`train_brain --init --deck-min 4`, models/brain/deck.pt) tied best.pt 10-10: best.pt stays.
- **Versions:** v30 a Hog Rider skips the defence gap and a held lane; the Finisher keeps its spell's elixir in the
  quiet. v31 the Finisher chips a tower our two spells take one after the other. v32 a card counts once two looks
  agree (a misread slot played our Giant into our half). v33 a P.E.K.K.A gets Minions first (the user), else the Mini
  P.E.K.K.A in our tower's reach, never the bridge. v34 level 9 read. v35 the counter-push 10 s on, them at 8 or less.
- **Results:** v32 18-12 (margins +0.45, +0.40, -0.31; the last batch against level 9), v33 2-8 (level 9).
- **The method that works (10-10):** one play's outcome can't be told from the play (a small MLP with interactions:
  the play adds nothing, 5,700 plays), but a kind of play can. `python -m recording.rule_scan` (after
  recording.value_data) prints every (rule, card, spot) for recent and older versions; act only on "both eras" findings.
  v35 widened the counter-push on an older-only +130 and went 14-26 (v36 put it back); the Musketeer's row 23 (-101
  older, -114 recent) held: v37 moved her to row 21. Also "both eras": the net's Knight at the bridge +93 / +130.
  Not acted on (the user's to say): the Giant behind the king at full elixir, +2 older, -70 recent.
- **Next (was):** v35's batches; better features before trying a ranker again (what each troop of theirs is, our troops
  alive, their elixir); the rules' defender is the most played and slightly costly: look at where it goes.

**2026-10-01, 06:00-08:00: why v7 loses towers, a steadier A/B measure, the side model re-measured (branch
`steady-score`; the user's "do them all" after v6/v7 were merged).** **The lost towers** (`loss_study.py` and
`loss_report.py`/`loss_deep.py` in the session's scratchpad; `runs/review/loss_study_1001.jsonl`,
`runs/review/loss_report_1001.txt`): the 48 first princess towers v6 and v7 lost in the 80 A/B matches. 44 fell to a
push our troops met in time (none sent late in v7, 3 in v6; 1 with none sent); a counter-push came in the 25 s before
5 of v7's 26: not what loses towers. The tower was already chipped when that last push began (median 955 of 1750;
under 500 in 18), our elixir was low (median 3.1, under 4 in 25), and our defenders went in one at a time (1 or 2,
5.8 s apart, median 7 elixir), the elixir before it spent on earlier defence (101 of 150) more than on Giants (25).
Barbarians were in 27 of those pushes, Knight 22, Mini P.E.K.K.A 21; 28 had a troop Arrows kills, and 15 defensive
spells went in all 48. We lose the trades, push after push, more than any one push. **The margin**
(`bot/scorecard.py`: their princess towers' lost share of HP less ours, -2 to 2; `--vs A B` prints one-sided
p-values on wins (Fisher), margin and hp60 (Mann-Whitney)): it follows results (wins +0.64 on average, losses -0.48;
11 of 80 matches the other way) and says **v7 is no better than v6**: margin +0.05 against +0.16 (p 0.66 that v7
beats v6), hp60 872 against 1298 (p 0.10), wins 23-17 against 19-21 (p 0.25)
(`runs/review/scorecard_vs_counter5_1001.log`). **The side model, re-measured** (`badge_probe.py`,
`runs/review/badge_probe.jsonl`): `units_check` takes the unit nearest a deploy, and that is often a troop of the
other side (Goblins and Barbarians, not in our deck, at our deploys; our Musketeers and Knights at theirs). Counting
only units named as the card we played, it reads **0.90 of ours as ours**, not 0.68. The level badge's colour (red
theirs, blue ours, a strip at the box's top) shows on only 28% of our troops and agrees with the model 89% of the
time it shows: not worth wiring in.

**2026-09-30 22:00 - 2026-10-01 03:30: defenders, our towers' HP, the counter-push from 5 (branches `defenders`:
086f174, 287a309, 4cf79cb = giant-v6, and `counter5` on top of it: 2749f7e = giant-v7; the user's "do them all",
then "make yourself busy" overnight; neither merged).** **Why v5 lost early** (`opening_v5.py` over its early
losses): melee defenders met a push on the bridge, out of our tower's reach, while a troop walked past onto the tower;
ranged ones stood in front of the push and died; a ground-only push (Barbarians) took a tower through three ground
defenders in a row. **v6:** a melee defender meets a push no further out than row 21 (`KILL_ROW`), a ranged one
(`RANGED`) stands behind the lane's tower while it stands (`BEHIND_ROW` 27), Minions go first (`OVER_MELEE`) over a
push whose troops the detector saw as many as its badges and none hits air (`NO_AIR`), and a lone Skeleton or spirit
(`LONE_OK`) is left to the tower; `placeable()` keeps a tile off row 31 and the king's tiles. **Our towers' HP**:
`OUR_HP_BOXES`, row 3 of `digits.png` (our blue bars' digits, from 26 numbers read by eye; on 9 unseen, 6 right, 3
unread under the bar's flash, none wrong), `State.our_hp`; the scorecard's `hp60` is HP our towers lost in the first
minute. **v6 against v5** (`data/bot_matches/run_defenders_0930.log`, 23:44-00:54, control a worktree at 304a885;
`runs/review/scorecard_ab_defenders_0930.log`): **v6 6-4, v5 4-6**; a tower lost by 60 s in 0 of 10 against 4,
`hp60` 676 against 1242, spells killing nothing 28% against 48%. **v7:** `Guarded.COUNTER_FROM` 7 -> 5 (at 7 it
fired 5 times in 20 matches: our elixir was under 7 after 126 of 150 beaten pushes). **v7 against v6**
(`data/bot_matches/run_counter5_1001.log`, 01:00-03:20, 2 rounds of blocks of 5, the order flipped in the second;
`runs/review/scorecard_ab_counter5_1001.log`): **v7 12-8, v6 8-12** (20 each; one-sided Fisher p 0.17; round 1 7-3
against 5-5, round 2 5-5 against 3-7). Giants at a bridge 21 against 6; a tower taken in 11 against 7 of 20, sooner
(median 85 s against 130 s); troops killed per spell 1.20 against 0.54; defence about even (a tower lost in 13
against 10, median 72 s against 73 s; `hp60` 1216 against 1097). Blocks swung hard both ways (v7's blocks 5-0, 2-3, 3-2,
2-3; v6's 1-4, 4-1, 0-5, 3-2): opponents vary more between blocks than the arms do. **20 more each** (03:25-05:41, the
same log; the scorecard over all 40 in the same file): 11-9 each, so over 40 **v7 23-17, v6 19-21** (one-sided
Fisher p 0.25): Giants at a bridge 39 against 14, `hp60` 872 against 1298, a tower taken in 20 against 18 of 40
(median 86 s against 101 s), a tower lost in 26 against 22 but later (median 84 s against 59 s), spells killing
nothing 43% against 54%. v7 is likely no worse and maybe better; 40 a side can't show a 10-point gap. Stalls: a free reward chest after a match and a Battle
Log left open, both tapped through (the user allowed tapping reward screens to the menu, never a priced button).

**2026-09-30, 18:00-20:00: spells with a real target, the counter-push (branch `spells-counter`: ea41093,
2327fa2, f59a970; the user's "do them all", then "keep yourself busy" for the 3 h they were away; not merged; the
`punish-rule` branch is kept as the local tag `archive/punish-rule`).** **Why the lane rule's spells killed nothing**
(`spell_why.py` over the lane A/B's 21 v4 defensive spells): 11 went on a badge group while the detector ran and saw
no troop they kill (a frame without units fell back to the count rule meant for when there's no detector), 7 on
troops named like cards of our own deck (6 Minions, 1 Archers: ours, read as theirs), of which 1 killed something;
"on troops already fighting ours" was 1. **Fixed:** `State.named` (the detector looked at the frame): an empty frame
has no spell target, for the rules and for the net; `spell_units`: a troop read as theirs named like a card we played
in the last 20 s (the loop's `State.our_cards`) doesn't count. **The counter-push** (`Guarded._counter`): a push of
theirs met by a troop of ours, our half clear of them 1 s as the brain saw it and at most 5 s, one of ours still on
our half in that lane, 7 elixir held and them counted at 6 or less: the Giant at that lane's bridge, once a push
(`punish-rule`'s idea, 5-10 on the old defence). **The second review** (Opus) found, fixed test-first (f59a970): the
quiet was timed from the brain's last call, and the loop calls nothing for 1 s after a play (one missed frame then
sent the Giant into a push still there); a later troop in the lane cancelled a push already met; no check that a
defender still stood; and their deploys' names can't clear a card of ours (our Minions by their clock named 4 of the 6
"Minions" there). **The A/B** (`data/bot_matches/run_counter_0930.log`, 18:15-20:51, blocks of 5, the control from a
worktree at `main` 781ef1f; `runs/review/scorecard_ab_counter_0930.log`): **v5 12-8, v4 7-13** (20 each; one-sided
Fisher p 0.10; 9-6 against 4-11 after the first 15). Spells that kill nothing on landing 46% against 60%, troops
killed per spell 0.83 against 0.65. The first tower: lost in 10 against 12 of 20, but sooner when lost (median 42 s
against 73 s; by 60 s in 8 against 5); towers taken 11 against 10 (median 128 s against 115 s); pushes with no troop
10% against 7%. The counter-push fired 5 times in 20 matches: too rare to judge. Why so rare (`runs/review/counter_why_0930.log`: v5's first 15 recordings again, the 1-5 s after each of their pushes that ended): of 150 pushes its conditions all held after 1; at the best moment we held under 7 elixir after 126 (the defence spends it), none of ours stood in that lane after 52, they were counted over 6 after 31, the Giant wasn't in hand after 20. **Next:** a lower COUNTER_FROM (5: the Giant with nothing held back) only with its own A/B, or drop it. The evening's opponents
were stronger than the afternoon's: v4 went 8-4 at 16:32-17:40 and 7-13 at 18:15-20:51. A scare along the
way: v5 played no Giant in its first 2 matches (the same slot never played all match); the net, probed on the CPU,
never picks the Giant from an empty field or with our troops at the bridge, blanked spell slots or not, and over the
15 matches v5 played more Giants than v4: chance.

**2026-09-30, 15:30-18:00: the scorecard, the first minute of a loss, a troop for every push, their deck as it
shows (branches `scorecard`: 2beed03; `lane-defence` on top of it: 639db11, 361bb33, 59acda9, 2ec53fd, and after the
review 00bab13, 6e0ff82, 5a0cf2b, 74ec649; the user's "do them all"; not merged).** **The scorecard** (`python -m bot.scorecard [--since]`,
`bot/scorecard.py`): per deck label, beyond W-L, our first princess tower lost (in how many, the median second, how
many by 60 s), theirs taken, our defensive spells a match and what is under them 0.3 s before they land, the battle
at full elixir, and the seconds from a push reaching our half to the first troop sent to its lane (a spell or our
Giant doesn't count), with the share of pushes that got none; each clip is read once (~10 s) and kept in
`runs/scorecard/`. The day, first version (`runs/review/scorecard_0930.log`): first tower lost at a median 42 s
(guarded-v2), 58 s (guarded-v2-finish), 71 s (v3), 40 s (learned); by 60 s in 6/15, 12/30, 4/10, 8/15; elixir at
full 0-2% of the battle in every brain (no leak); the net alone casts 0.1 defensive spells a match. The version kept
(3, `scorecard3_0930.log`: pushes lane by lane, a troop sent to the lane up to 6 s before counts): 28-30% of pushes
got no troop in their lane in every brain of the day (guarded-v2 30%, v2-finish 28%, v3 28% over its 20, learned
29%; the punish rule 33-48%), v4 8%; the median answer is 0 s in all (most answered pushes had one sent already), so
`unans` is the column to read.
**The first minute** (`runs/review/opening_0930.jsonl`, `opening_report_0930.log`: every match's first 75 s again
through the eyes): of the 25 losses whose first tower fell by 75 s, 12 had no troop of ours in that lane for the whole
push (13 s on average), 13 met it with a spell first, 6 sent troops to the other lane meanwhile (the net likes (8, 22),
left of centre: its Musketeer walks the left lane while the push comes right); a troop came a median 4 s in, with 6-9
elixir held at the push's start. By eye: Barbarians at the right bridge at 13 s, our Fireball on them (they outlive
it), the Mini P.E.K.K.A at 17 s, the tower 1370 -> 269 in 3 s; a Giant and three behind it from the bridge at 7 s,
our Musketeer walking the other lane, the Knight to the left bridge, the tower down at 23 s. Our towers are level 4
(1750 HP; theirs 1890-2030, their troops level 5-6). **A troop for every push** (`Guarded._hold`,
`RuleBrain.defender`): the lane of the push nearest our king, without a troop of ours sent there in the last 6 s (a
Giant or a spell doesn't count), gets one: the net's play if it is a troop there, else the rules' defender (the first
of Knight, Musketeer, Archers, Minions in hand) 2 tiles in front of the push; the Mini P.E.K.K.A only once half their
deck is named with nothing it is kept for. An air group gets a defender that hits air (the Knight came first even
under Minions). Replayed through the new brain (`runs/review/replay_lane_0930.log`, the 40 matches whose first tower
fell by 75 s; only its first play is real, the video goes on with the old brain's): a troop in the push's lane within
1 s of its start in 39 of 40 (recorded: 7; 14 within 6 s). **Their deck as it shows** (`TheirDeploys.cards` ->
`State.their_cards`, and `their` in each play's note): each deploy of theirs is named by the troop most seen on its
red clock's spot, not read as ours, while the clock shows and 1.5 s on; the side model alone reads a third of our
troops as theirs, so the study's Knights, Giants and Mini P.E.K.K.As "of theirs" are partly ours. Their Hog Rider
(Battle Ram, Ram Rider) named there makes its push a tank's: the Mini P.E.K.K.A answers it. "Arrows kept for their
swarms" needed nothing: since 15:20 no spell goes without troops it kills under it. Their cards seen (side model,
first 75 s, of 85 matches): Goblins 65, Knight 59, Giant 59, Mini P.E.K.K.A 51, Spear Goblins 50, Skeletons 45, Ice
Golem 40, Bomber 39, Minions 39, Barbarians 34, Archers 31, Goblin Cage 29, Musketeer 28, Hog Rider 24. **Not built:**
our towers' HP (it would give HP lost in the first minute, finer than fell or not): the enemy digit templates read
ours only partly (a full 1750 unread, 636 as 535); it needs digits labelled from our bar. **The review** (a fresh
Opus pass over the branch) found, fixed test-first: a named Hog Rider marked a tank took the Giant's rule and waited
for the Mini P.E.K.K.A's elixir inside the rules' 4 s gap, the lane rule never ran, and its lane stayed a tank's for
6 s (now: the Mini P.E.K.K.A when it can go, else met like any troop); a push at y >= 29 put the defender on row 31,
where the game refused all 292 of our taps (now `placeable`: never the last row nor our king tower); the net took its
own card left in hand, when the lane rule (or Hybrid) played another, for a refused tile and masked it all battle
(`LearnedBrain.overruled`); the scorecard merged a push in the other lane within 3 s into the first and never counted
a troop sent before the push began (now lane by lane, from 6 s before, as the rule counts; version 3). **The A/B**
(`data/bot_matches/run_lane_0930.log`, 16:32-17:40, blocks of 5, the control from a worktree at `main`;
`runs/review/scorecard_ab_lane_0930.log`): v4 6-4, v3 5-5 (v4's first 2 matches ran before the review's fixes, both
won, left out). The first tower lost in 8 of 10 each, but at 23, 49, 63, 74, 95, 104, 114, 146 s against 22, 24, 26,
26, 27, 36, 80, 108 s: by 60 s in 2 against 6, median 84 s against 26 s. Pushes with no troop in their lane 9%
against 29%, the slowest answer 6.2 s against 14.7 s. v4 threw 2.1 defensive spells a match against 4.4, and they
caught less: 0.33 troops they kill under each against 0.70, nothing in 76% against 57% (our troops meet the push
first: the spell lands on troops already fighting, or dead). **Next:** a spell only on troops not already fighting
ours; merge `lane-defence` (the user's call).

**2026-09-30, 13:30-15:20: what loses matches, the overtime tiebreak, spells only where they kill (commits 305497e,
15445e3, 3d0316a, 743821d; the user's "do them all").** `--brain guarded` is the default. **The review**
(`runs/review/autopsy_0930.log`: the day's 65 matches again through the live eyes and the unit detector): in 30 of 34
losses we lost a princess tower first, 18 of them in the first minute (median 50 s), either lane, with 5.2 elixir
held on average; in the 20 s before, spells were our commonest plays (Fireball in 16 losses, Arrows in 15; in wins
Knight and Musketeer); at the tower: Barbarians, Goblins, Giant pushes, Hog Rider, Miner (the side model's 60-90%
makes Knight and Mini P.E.K.K.A unsure). **Our spells** (`spell_aim_0930.log`): of the day's 257 defensive spells,
Barbarians were under 40 Arrows and 24 Fireballs (both outlive them at our level); counted 0.3 s before landing
(`spell_rule2_0930.log`), the ones the new rule keeps had 1.29 troops they kill under them, the ones it drops 0.41
(70% none); aiming 1.5 tiles ahead caught 10% more. **The tiebreak:** `read_clock` reads the clock's M:SS (templates
in row 2 of `bot/templates/digits.png`, from 30 readings labelled by eye; the box's pink edge says overtime),
`MatchClock` takes a reading once an older one agrees and runs down between (the last 30 s flash red, unread): on 5
unseen recordings 92-96% of frames read, no jump. It has not fired live yet (no match reached overtime's last 8 s).
**The A/B** (`run_spells_0930.log`, alternating blocks of 5, the old rules from a worktree at 3d0316a): new 4-6, old
4-6; the new threw 4.1 defensive spells a match against 5.8 with 42% more enemy troops under each (1.15 against
0.81; `ab_spells_0930.log`), and lost its first tower later (median 71 s against 59 s, 8 of 10 each). Its first
match had the finisher's first real kill: a tower at 43 HP, a Fireball, the tower down (the video), a win. Still:
half the new rule's spells find nothing they kill on landing (the troops die to our towers or turn to our troops);
next, a spell only on troops not already fighting ours. The deck's plays (guarded, 814): Knight 19%, Archers 18%,
Musketeer 15%, Fireball 13%, Arrows and Mini P.E.K.K.A 10%, Minions 8%, Giant 7%: upgrades would pay most there
(the user's call: the bot never spends gold). The day: 39-46 (46%); all time 95-118 (45%) over 214 matches.

**2026-09-30, 11:14-13:01: the tower finisher (commits f7e1150, 3ea1625, e463df7; the user's call, after a king
sat at 164 HP while the Fireball and the Arrows went on troops).** The eyes read the enemy towers' HP numbers
(`bot/eyes.py` `read_hp`): white digits in each tower's box, cut at the digits' own rows (a princess tower's bar
flashes white under them when hit, a light roof sits over them), matched to 0-9 templates
(`bot/templates/hp_digits.png`, from 37 numbers labelled by eye; a row for the princess towers, one for the king);
a number is read only from its start x (every one is left-aligned: 112, 258, 395 on the 540 x 960 frame) and without
gaps, and the digits' colour (saturation <= 75) leaves out the salmon trim of some king skins, which cost the last
digit (2603 read as 260). `TowerHP` trusts a number once it holds 0.4 s (2 s for a first one or a drop past 700: a
lost digit reads 10 times lower), never above the last trusted, and drops a tower unread for 1 s (a fallen one).
Checked frame by frame on 6 recordings: every trusted value stepped down like the real HP; live, both princess
towers read from 4 s into each match. **Our spells' damage on a tower, measured on this server** (the HP numbers
around our spells' landings in the recordings): **Fireball 75** (2 hits, 620 -> 545 and 503 -> 428), **Arrows 3 x
14** (8 hits). The wiki's level-5 tables say 117 and 3 x 17, from before the June 2026 cuts (Fireball to 25%,
Arrows to 20% of their damage: 97 and 3 x 14): the Arrows match the cut, the Fireball is lower still. Both spells
take 117 at most, so the king at 164 was out of their reach. A level up adds ~10%: measure again then. Two runs of
10 with `--brain guarded` (`run_finisher_0930.log`, `run_finisher2_0930.log`): 4-6, one throw (a Fireball at a
tower at 104 that our troops took on the same frame: it hit the rubble, hence the 2 s rule), then 5-5 with no
throw (no tower sat quiet under 117; the closest were at 216-276 and still being hit); `guarded-giant-v2-finish`
9-11. At our card levels it will rarely act; the HP reading is there for other rules (an overtime tiebreak: the
lower tower loses when the crowns are level). Screens seen on the way, all cleared on their own: the end of a
battle under the game's network-lag icon, "Searching for opponent..." past 60 s, the "Battle Wins" badge. A battle
that ended 26 s in (the opponent gone at 2:34 left) was taken for a look-alike (under 30 s): its result not
counted. The day: 31-34 (48%); all time 87-106 (45%) over 194 matches.

**2026-09-30, 09:47-11:35: the punish rule, then 20 matches to pick the default brain (run by Claude,
`run_punish_0930.log`, `run_punish2_0930.log`, `run_gl_0930.log`).** The punish rule (branch `punish-rule`, not
merged): 1-4 as first written (`punish-early-giant-v2`), then 4-6 fixed to fire only after their push is beaten
(`punish-giant-v2`; it fired in 7 of the 10 and won 2 of those): shelved on the user's word. Guarded against learned
in alternating blocks of 5: guarded 6-4 (3-2, 3-2), learned 5-5 (2-3, 3-2); with the morning's 5 each, the day's 15:
**guarded 9-6, learned 8-7**, one match apart; the learned brain made 12.9% of its plays at full elixir (guarded
5.6%): **guarded is the default since** (the user's "do them all", 13:30; `--brain learned` for the net alone). Five
losses were 3-crowns in 37-122 s (learned 3, guarded 2) by much stronger players: no brain wins those.

**2026-09-30, 08:34-09:26: 5 matches each for the guarded brain and the learned brain with the new eyes (run by
Claude, `data/bot_matches/run_morning_0930.log`, `run_learned_0930.log`).** `guarded-giant-v2` 3-2 (L W L W W),
`learned-giant` 3-2 (L L W W W; 12-6 all time, 67%); the day 6-4. The guarded brain plays the Mini P.E.K.K.A in
about 11% of its plays and a spell in 22% (`learned-giant`: 2-3%); the Giant still rarely (3-7%). One loss was a
3-crown in under a minute to "pushingp", a high-level opponent who sent "Good game!". The menu's Battle button
carries a "Daily Bonus" label on each day's first matches, so the menu read as an unknown screen: a second menu
template (`bot/templates/battle_bonus.png`, commit 8b39076). **The live count of their deploys holds:** against
the red clock runs of all 10 recordings (5+ frames red on one spot; scratchpad `count_check.py`,
`runs/elixir/count_check_0930.log`) it counted 234 for 229, exact in 7 of the 10 matches. The count ended at 10 in
6 of them: the opponent holding elixir, or cards dearer than the 3.5 it takes off (it cannot name their cards).

**2026-09-30, 00:00-01:00 (overnight, the user asleep): the opponent's elixir, and what the play logs say about the
brains.** `bot/elixir.py` (commit a92b864): `OpponentElixir` estimates what they hold from their plays (5 at the
start, 1 every 2.8 s, twice from 2:00, three times from 4:00, never past 10, minus each play, 3.5 for a card it does
not name: a missed play leaves it high, a cheap deck low) and keeps their spending for the trade of an exchange
(`trade(t, ours)`: their spend since `t` minus ours, the user's "I spend 3, they spend 4, my troop wins: I am
ahead"). Their plays come from the deploy clocks the live eyes already see on every frame (`UnitEyes.clocks`,
`State.clocks`): a red clock is theirs, a blue one ours (without the colour: not within 2 tiles of one of our taps of
the last 4.5 s); `TheirDeploys` counts each once while it shows, matched once within a tile, so a support card beside
or behind their tank is a play of its own (the review's I3, commit b9a8c35); the loop feeds it every frame, puts the
count on the state (`State.their_elixir`), logs it with every play (`theirs` in the play log) and `--watch` shows it
on a line of its own, `theirs ~`. Checked on IL_Replay, where both sides' plays are known (`recording/elixir_replay.py`, 300 matches, 22,377
plays): 94.7% of plays affordable by the count strictly, 98.8% within one elixir. Run offline on every frame of two
recorded matches through the live eyes (scratchpad `live_count.py`, `runs/elixir/live_count_votes.log`): 32 and 16
deploys of theirs against our 35 and 22 plays; 16 is what the second match holds, counted by hand from its clock
boxes. Our own blue clock reads red on its first frame and on its pulse a second later, so a clock's side is the
majority of its looks: counted look by look, those flashes made 38 and 58 "deploys" and held the count near 0. The
count now runs 5 -> 5.5 (1:00) -> 8.7 (2:00) -> 9.8 on the second match (the opponent sits near full); the truth would
need a replay with their bar on screen. No brain uses it yet: `docs/superpowers/plans/2026-09-30-opponent-elixir.md`
Task 4 lists the candidates (hold the Giant opening while they sit at 9+, go when they are at 3 or less, counter-push
only after a won trade, one more scalar for the net); the choice needs live matches. The research note
`docs/elixir-counting.md` gained "Trades and the advantage" from the guides.
The play logs against the pros' lessons (scratchpad `habits.py`): **`learned-giant` plays the card that just arrived
in its hand 83% of the time (pros 33%)** because it plays five cards, Knight, Archers, Musketeer, Minions and Giant
(94% of its plays), and never Arrows, Mini P.E.K.K.A or Fireball (3%, 2%, 2%): three cards sit in the hand and one
slot cycles. It plays at 7.1 elixir (pros 5.1), 8.8 plays a minute (pros 12.0), 10% of its plays at 9.5+ (pros 2%).
`hybrid-giant-v2` plays the Giant 3% of the time (the net picks the card, and it never picks the tank). The match
review (`recording.review_matches`, all 128 recordings): `learned-giant` loses early, the first tower gone at 37 s on
average in its 4 losses (97 s in its 9 wins), answering attacks in 4.2 s (2.9 s in wins). A human would exploit all
of this: the next brain work is the unplayed cards (a cost-aware or class-balanced loss, or the hybrid's rules for
spells and the tank killer) and the elixir it hoards.
Offline, on the test split's 23,188 play lessons with the card in hand: the pros play Fireball 10% of the time and
the net 0-3%, the Giant 25% / 5-11%, the Mini P.E.K.K.A 19% / 2%, Arrows 19-21% / 5-8%, the Musketeer 25% / 11-13%;
it over-plays Archers (40% / 20%) and the Knight. A per-card bias on its card logits, fitted on the val split, changed
nothing that matters (card accuracy 0.377 -> 0.379): the under-play is in context, not a prior; not shipped.
**`--brain guarded` (commits 85b9452, ec08a26, 66ec8d9; untested live):** the learned brain, except that under
attack the rule brain's play is taken when it answers a tank with the tank killer or a swarm with a spell (the rule
brain says why it defended, `answer`): a tank always gets the Mini P.E.K.K.A (the user's rule; with it in hand but
short of elixir, or inside the rule brain's 4 s defence gap, it waits for it rather than let the net spend), a swarm
gets Arrows or Fireball; every other play is the net's, a last-resort Mini P.E.K.K.A on a lone troop included.
Results as `guarded-giant-v2`. **To try:** `python -m bot.loop --matches 5 --brain guarded`, then compare its record
with `learned-giant`'s.
`docs/superpowers/plans/2026-09-30-their-troops.md`: their troops labelled from their own deploy clocks (the same
trick mirrored), side crops cut like the live eyes (`bluestacks_units --sides`), a `theirs` rate in `units_check`
(`check_theirs`, `passes_sides`: ours and theirs both >= 0.85 before a side model is switched in). All four tasks
are done: the crops were cut, three side models trained, none passes (above), the settings keep the dataset's. The
next side model needs more matches, or the side read from the colour of each troop's level badge or health bar
(blue ours, red theirs), as the clock's colour gives a deploy's.

**2026-09-29, 20:00-21:33: the ranking run, 10 more matches per brain (run by Claude, `data/bot_matches/rank_run.log`).**
`giant-v2` 5-5 (7-8 all time, 47%), `hybrid-giant-v2` 4-6 (7-8, 47%), **`learned-giant` 6-4 (9-4 all time, 69%)**.
The learned brain leads by a margin 13 matches can show; the two rule-based brains sit at the old Giant rules'
level. The broken run's 0-5 is kept apart as `learned-giant-wall`. Open for the user: make `learned` the default
`--brain` (bot/loop.py's argparse default), or keep `rules` and choose per run.
How they differ (`review_matches`, play logs): the learned brain plays at 7.0 elixir (the rules at 4.8), pushes with
the Giant (38 plays vs the hybrid's 12), hardly uses the Mini P.E.K.K.A (3 vs 27-43), throws fewer spells (1.2 a
match vs 2.0-2.5), answers an attack later (3.0 s vs 1.5-2.8) and leaks a little (9% of plays at a full bar). It
**took a tower in every win (9 of 9)**, the rule-based brains in 5 of 7; it loses a tower first in most matches
(7 of 9 wins, at 71 s) and wins the trade; its 4 losses lost the first tower at 35 s.

**2026-09-29, 18:45-19:30: the first live test of the three brains, 5 matches each (the user).**
`giant-v2` 2-3, `hybrid-giant-v2` 3-2, `learned-giant` 0-5 (two of them 3-crown losses in about a minute).
The play logs (`data/bot_matches/bot_<time>.jsonl`) and `recording.review_matches --deck <label>` say why:
- **The learned brain's taps didn't land.** 30 taps a minute, one every 1.1 s (the loop's cooldown), the elixir
  at 9.6 every time, the same card "played" up to 48 times: it tapped tile **(8, 31)**, the wall behind our king
  tower, which the game refuses (274 of 277 taps there refused; rows 17-28 landed 29 of 36). The lessons carry
  pro back placements at rows 30-31 (the tag sits ~2.7 tiles above the troop), the net learned that spot for
  Archers, Musketeer and Knight, and the live mask only blocked the tower's rows 26-29. So it sat at full elixir
  42% of the time, really landed 4 cards a minute, and lost its first tower at 44 s in every match. **The hybrid
  hit the same wall** (six Archers taps at (8, 31) in its first seconds, five Musketeer taps at 125-130 s): its
  wins came from the rule-placed defence.
- **Fixed:** the king tower's tiles in `recording/lessons.py` now include the wall behind it (rows 30-31, cols
  7-10), which every mask uses; and `LearnedBrain` remembers refused tiles: a card still in its slot 1-5 s after
  a play means the game refused the tile (a landed card leaves its slot), and the tile is masked for the rest of
  the battle (`REFUSED_AFTER`, `REFUSED_WITHIN`). On an empty board the net now sends Archers and Musketeer to the
  back corner (1, 30) and troops to the bridge.
- **Tested live after the fix (19:42-19:52, run by Claude): `learned-giant` 3-0.** 8.3-8.5 cards a minute, a
  play every 6-7.6 s at 7.2-7.5 elixir, at 10 only once in 73 plays; the refused-tile memory worked in the game
  (a first tap at (11, 31) didn't land, the next went to (1, 30) and did). Habits: it tends to play the card that
  just arrived (slot 4: 21, 5 and 15 of the plays) and rarely throws a spell (0-1 a match). All time: giant-v2 2-3,
  hybrid-giant-v2 3-2, learned-giant 3-5 (the 5 losses are the broken run). An earlier attempt at 19:37 went
  blind mid-match: the BlueStacks window was moved while the bot ran (client size read as 0x0), so the eyes got
  no frames; keep the window still during a run.
- The rules and the hybrid played normally: 8 and 12 cards a minute (pros 11), landed at the bridge and behind
  the princess towers. Ten matches can't separate 2-3 from 3-2; keep counting.

**After Task 7 (17:00-17:30, the user out):**
- **Timing is learned now.** The full-run net ranks play moments at AUC 0.697 on the val split (0.53 on a tenth of
  the data; a logistic on elixir, threats and time: 0.687; both averaged 0.703). It rarely played only because
  it played when one card beat waiting, and the pros' plays split over four cards. **Since 7e2d07e it plays when
  playing at all is 40%+ likely** (`LearnedBrain.PLAY_FROM`, picked on val: best balanced agreement): on the test
  split it now plays on 51% of the pros' plays (was 8.4%) and waits on 73% of their waits (was 97%). So
  `--brain learned` can play whole matches by itself; the hybrid is unchanged (it always forces a card).
- **The "rule brain leads on starter cards" number was mostly the metric.** In a pro's mixed hand the rule brain
  can play only the starter card(s) in it, so it is "right" whenever the pro played that card: with one starter
  card in hand it scores 81%, the net 46%. On hands like the bot's own (3-4 starter cards: only 272 test lessons,
  128 plays, so noisy) the net picks the pro's card more often: 0.250 vs 0.078 (random 0.203), and 0.375 vs
  0.250 on the 85 plays where the rule brain played. The offline test now prints this slice as its own table.
  Offline can't settle it: the live matches do (hybrid-giant-v2 and learned-giant against giant-v2).
- Tried and dropped: training with the starter-heavy lessons (2+ starter cards, 22,697) shown 8 times as often:
  worse on the starter-hands slice (0.195 vs 0.250) and on val (loss 5.778 vs 5.733); it overfits them.

**2026-09-29, 02:00-03:00 (the user asleep until ~09:30):**
- The full run restarted at 01:50 (the previous session had ended and killed it); ~8 clips/min, done ~14:45.
- A provisional brain trained on the first ~400 clips (`models/brain/train_400clips.log`) went 1-2 live with
  `--brain hybrid` (results under `hybrid-giant`); match 3 a 3-crown loss in a minute. Since then (commit 2a23bc8)
  the hybrid keeps the rule brain's tile when defending; plan Task 7 Step 4b tests it again without that.
- **Not a tile bug:** on the val clips the net's tile beats "each card's most used tile" (within 1: 13.3% vs 10.7%),
  uses 95 tiles, and puts Archers at the back, Musketeer by the tower; Giant and Mini P.E.K.K.A go to the bridge
  because pros put them there (Giant: 67% of its plays on rows 15-18).
- **Timing:** the net's play-vs-wait AUC is 0.53; a 9-number logistic regression on inputs the net already has
  (elixir, elixir >= 9, elixir over the cheapest card, their troops on our half, our and their unit counts, battle
  time) gets 0.625 on the same val clips. Pros play more in double elixir (59-68% of moments after 2:00 vs ~37%),
  with their troops on our half (45% -> 62%) and near full elixir (59% at 9-10). Training 30 epochs instead of 10
  overfits from epoch 6 (26k examples): more data is the fix, the full run brings 18x. If the full-run model's
  timing stays near 0.53, the logistic is the fallback "when" for the learned brain.
- **The detector misnames our troops on BlueStacks** (match 3: our Giant read as Mighty Miner / Ice Golem, a Knight
  as Hog Rider); positions and sides are mostly right, and their Giant was seen as a tank from 2:34. The eyes shrink
  the frame to 540 wide before detecting and the arena is then blown up to 568, but that isn't it: the dataset's
  val images squeezed the same way score the same (mAP50 0.952 sharp, 0.956 squeezed; `models/units/blur_check.log`).
  It's how BlueStacks looks, so fine-tuning on BlueStacks frames is the fix (plan Task 4b).
- Since commit 46a2c85 every play the bot makes is logged next to its recording (`bot_<time>.jsonl`: frame, time,
  slot, card, tile, elixir): our own troops, labelled, for fine-tuning the detector on BlueStacks (plan Task 4b).
- `models/brain/overnight.sh` (log `models/brain/overnight.log`) retrains at 08:45 on what the run has done
  (`train_morning.log`, offline test `eval_morning.log`), and again when the run ends (`train_full.log`,
  `eval_full.log`; plan Task 7 Steps 2-3). Each round overwrites `models/brain/best.pt`.
- **Morning round (08:45, 3,511 clips): offline test PASS.** Test split, 13,919 plays: card 0.332 (rule brain 0.034,
  random 0.255), card + tile within 1 0.066 (0.002, 0.006); val tile within 1 0.21 (0.13 on 400 clips). On the
  1,423 plays the rule brain made: card 0.401 vs 0.337, card + tile 0.075 vs 0.022, **but on starter-deck cards the
  rule brain is better: card 0.679 vs 0.382, card + tile 0.083 vs 0.065**. Expect the hybrid not to beat the Giant
  rules yet on the deck the account plays.
- **Why the Giant rules lose** (`python -m recording.review_matches`, 74 of our recorded matches read again;
  per match in `data/bot_matches/review.csv`): wins and losses waste no elixir (0% of the time at 10), play as often
  (8.8 vs 8.6 cards a minute; pros 11.2) and answer an attack as fast (1.5 s). The difference is attack: the losses
  took a tower in 1 of 41 (wins 24 of 32), and lost one before 1:30 in 25 of 41 (wins 7 of 32).
- **So the rules changed (label `giant-v2`, results apart from the old `giant`):** with our troops standing on our
  half and the Giant affordable, the Giant goes to the bridge in that lane and support follows 3 rows behind it.
  Pros: a Giant goes to the bridge in 69% of the plays where their own troops stand on their half (7% at the
  back), and opens from the back (80% of first Giants in IL_Replay). Offline the rule brain barely moves (starter
  card 0.133 -> 0.135): too few such moments in the test clips, the live matches decide. It needs the unit
  detector to see our troops, which it does only now and then on BlueStacks (plan Task 4b).
- **The counter-push would fire as the eyes are.** The 74 recorded Giant matches replayed through the eyes with
  the unit detector and a fresh giant-v2 brain (2 fps, a decision at most once a second;
  `data/bot_matches/counter_check.log`): our troops are seen on 41% of battle frames, on our half on 30%; the Giant
  would go to the bridge 1.4 times a match (wins 1.7, losses 1.1; never in 24 matches) and open from the back 0.8
  times. The plays don't change the recording, so these are chances, not what would have followed.
- **Why towers fall early: looked at, no rule change.** The 45 s before the tower fell in the four latest early
  losses (`data/bot_matches/_early/*.png`, `early.log`: the eyes, the bot's plays, what giant-v2 would decide) all
  show the bot spending its elixir on the first small thing at the river (a Knight or Musketeer on a lone troop,
  Arrows on every group), then holding 0-2 elixir when the real push came a few seconds later; in one match it had
  8 elixir and no threat on our half while three level-5 troops massed behind the enemy king, and attacked. A rule
  "a lone non-tank troop before row 19 is the tower's job" was tried and **dropped**: pros play on 53% of the
  moments with one lone enemy troop at the bridge, the same as any other moment (54%), at every elixir level, with
  the same card costs (a 3-4 elixir answer 48% of the time), and the rule cut the rule brain's starter-card
  agreement on the test split from 0.147 to 0.109. What the losses really show is the level gap (their level-5
  troops outlive our level-3/4 answers) and a deck with no 1-2 elixir card to answer cheaply with. Two levers
  remain: the learned brain's card choice, and, with the unit detector seeing their half, holding the 8-elixir
  opening while their push forms (one match's evidence, not done).
- **The full run's lessons on the other channels are usable.** Two sheets of 50 Mohamed Light plays
  (`python -m recording.lesson_sheet --match Mohamed_Light --seed 0|1`, `data/plays/_gate/sheet_Mohamed_Light_*.png`),
  counted by eye: tiles 100/100, cards 89/100 (the older clips: 92). The misses are the card model, not the tags:
  it has **no Goblin Hut class** (read as Tornado) and reads **Magic Archer as Miner** in his layout (hands
  showing "Miner, Miner"). A hand with a card twice is impossible in the game, so it marks a misread: 1.6% of
  Ryley's lessons, 3.8% of Mohamed Light's, 0.5% elsewhere; `recording.brain_data.Examples` now leaves those
  lessons out (1.9% of all). To fix the model itself: crops of Goblin Hut (a new class) and of Magic Archer from
  Mohamed Light's clips (the lessons whose hand reads Miner twice give the clip and time), then a card retrain
  (README step 5). The user decides when.

0. When the detector has trained: `python -m bot.loop --watch` on a live battle to check the boxes and sides by
   eye (draw them if watch mode doesn't yet), then a few matches with `--deck logbait`.
1. ~~Redo the 68-clip pilot~~ Done 2026-09-29: pilot v6 gate PASS (tile 99/100, card 92/100; plan Task 4 Step 5). Keep the old pilot, don't delete it:
   ```bash
   mv data/plays data/plays_pilot_v5
   for d in data/plays_pilot_v5/*/; do n=$(basename "$d"); [ "$n" = _gate ] || .venv/Scripts/python.exe -m recording.lessons "data/matches/$n.mp4"; done
   .venv/Scripts/python.exe -m recording.lesson_sheet --n 50 --seed 0
   .venv/Scripts/python.exe -m recording.lesson_sheet --n 50 --seed 1
   ```
   Count by eye on `data/plays/_gate/sheet_0.png` and `sheet_1.png`: the red box under the yellow tag (tile) and the
   name matching the tag's text (card). Gate: >= 90% of the 100 for each. Record the result in the spec's M2
   section and in the plan's Task 4.
2. Gate passes: the full run in the user's terminal, `.venv/Scripts/python.exe -m recording.lessons --jobs 4`
   (~17 h, resumable, Ctrl+C any time), then `--summary`, record the numbers, and write the M2 part 2 plan (the
   learned brain: model, training, offline test). Gate fails: look at the wrong cells, fix, and redo step 1.
3. Test the Log Bait fix live when the user wants: normal battles (Play Again, no gems) or a Classic Challenge the
   user restarts.

### Open decisions for the user

- ~~The default brain~~ Done 2026-09-30: `--brain guarded` (9-6 against learned's 8-7, half the plays at full
  elixir).
- **Branch `punish-rule`** (not merged): 1-4, then 4-6 fixed; shelved. Merge or leave it (the user's call).

- ~~Merge `bot-m1` (and later `m2-lessons`)~~ Done 2026-09-29 evening: `main` fast-forwarded to `m2-lessons`
  (eaf978b, all suites green), both branches deleted as fully merged, pushed to `origin/main`. Work on `main` now.
- The 11 unsure card groups in `data/cards/_unsorted_m2/names.txt` (can wait; the gate shows if they matter).
- ~~Push to GitHub~~ Done 2026-09-29: `origin/main` = `main`. Push again after each session's commits (the user asks).
- OCR of the tag text to label crops automatically (a new dependency; only if the gate keeps failing on cards).
- **IL_Replay** (huggingface.co/datasets/VanguardX101/IL_Replay): **downloaded 2026-09-28** to `data/il_replay/`
  (1.8 GB parquet, checksums OK) and converted to `data/il_replay/jsonl/{replays,actions}/part-*.jsonl.gz` (3.4 GB,
  every column kept; read with `gzip` + `json`, no extra packages: pyarrow/pandas are blocked by Smart App Control).
  252,238 replays (`payload_json` holds both decks, result, tower HP) and 17,836,160 card plays (card_key, side,
  time_seconds, 20 Hz tick, grid_x 0-17 / grid_y 0-31) for both players. No hand, elixir or board. Mostly Ranked
  (Path of Legends). Use: tile and timing priors for the learned brain's card-and-tile head, after the video
  lessons, and only if tile choice turns out weak. No licence, scraped through RoyaleAPI collector accounts: local
  use only, never redistribute it or a model trained mainly on it.
- **Counting the opponent's elixir** (asked 2026-09-29): researched, see `docs/elixir-counting.md`. The rules are
  confirmed (5 to start, cap 10, 2.8 s per elixir, x2 at 2:00, x3 at 4:00); a counter that sees only the plays
  reproduces the game on 98% of 25k IL_Replay plays; the work is in seeing the opponent's plays live (the deploy
  name tags the tag finder already sees, plus a tag reader trained on our lessons). Nothing built yet.
- Other finds worth a look later (research 2026-09-28): RoyaleGym/RoyaleSim (MIT Rust engine, 132 cards, one
  week old) for offline tests of a learned brain; Keschler/cr-bot (CC BY-NC, ideas only): confirm a play only when
  the hand slot changes, elixir drops by the card's cost and a deploy clock or spell ellipse appears; scrcpy or
  windows-capture if the eyes ever need more than 10 fps.

## The simulator brain (2026-11-27, the user: "train from this")

The public Clash Royale bots' recipe (research 2026-11-27): copy human ladder games from replays, re-simulated in an
open engine, then measure (and later PPO) in that engine. `sim/train.py` does it:

- **Data:** `data/il_replay/` = VanguardX101/IL_Replay (252,238 ladder games as RoyaleAPI replays, 1.8 GB parquet).
- **Engine and tools:** RoyaleGym (MIT): `royalesim` (Rust engine), `royalegym` (env), `royaleimitate` (replays ->
  rows, `clone`), `royalelearn` (PPO). Installed into `.venv` with `uv pip install "royalegym[all]"` and
  `huggingface_hub` (not in pyproject: `uv add` would re-resolve torch).
- **Pipeline:** `from_replays` re-simulates each game play by play (every 0.5 s of both seats = a row; ~1 in 4 games
  skipped: a card the engine lacks or a play it refuses), `clone` trains the conv policy (masked cross-entropy, best
  epoch on held-out games), then `evaluate` against the engine's scripted bots (`FirstAffordableOpponent`,
  `DefendOpponent`), same seeds both ways round. Both seats play the Giant starter deck (all 8 cards in the engine).
- **Pilot** (50 games, 2 epochs, 13 s on the GPU): 2-8 against first_affordable, 0-10 against defend.
- **`runs/sim/clone_10k`** (2026-11-27, 10,000 games, every card, partial games kept: 0 skipped, 1,729 kept
  part-way; 7.69M rows; 20 epochs, ~4.5 h on the laptop GPU; validation NLL 0.5715 -> 0.5185, still falling at epoch
  20). Against the engine's scripted bots, 100 games each, both seats: Giant deck 99-1 vs first_affordable and
  99-1 vs defend; random decks 76-24 and 69-31. The scripted bots are weak and frozen: these show the copy plays,
  not that it is strong. Log `out/sim_clone_10k.log`, results in `runs/sim/runs.jsonl`. (The 5,000-game run before it
  was stopped: it predates the card names and partial games.)
- **Nothing dropped that can be kept** (the user, 2026-11-27): `sim/train.py` replays with its own copy of the
  replayer that keeps a game's decisions up to a refused play (pilot: 9 of 50 games kept part-way; skips 15 -> 2);
  `--drop-partial` for the library's own. **Void, Rune Giant and Spirit Empress were never missing from the engine**: RoyaleSim plays them as `DarkMagic`,
  `GiantBuffer`, `MergeMaiden` (form by elixir); royaleimitate 0.2.17's `replay_cards.json` just lacks RoyaleAPI's
  `void` / `rune-giant` / `spirit-empress` keys, so 1 game in 6 was skipped. `sim/train.py` adds the three names
  (100 games with them: all replay, 20 kept part-way). Nothing in IL_Replay is skipped for a card any more.
  (Rust 1.100, GNU host, was installed in `~/.cargo` for an engine change that turned out unneeded; RoyaleSim's source
  is cloned at `../RoyaleSim`.) The test plays the Giant deck and random decks.
- Lessons to keep from the research: load the clone sampling (greedy never plays: waiting is likeliest); the real
  game lands a card ~1.1 s (22 ticks) after the tap (`command_delay_ticks`, not used yet); a frozen passive opponent
  inflates win rates; keep PPO close to the clone (`reference_kl`).
- **PPO from the clone** (`sim/ppo.py`, started 2026-11-27 ~23:20): self-play (`opponent="self"`) on random decks,
  reward win 1.0 + crowns 0.2 + tower HP 0.1, warm start from `runs/sim/clone_10k` with a `reference_kl` budget of 0.1
  nats to it; 16 battles at once, ~2.4M decisions/h; target 50M (~21 h) in `runs/sim/ppo`, log `out/sim_ppo.log`.
  Ctrl+C saves a checkpoint, the same command resumes. Measure a checkpoint any time:
  `python -m sim.ppo --eval runs/sim/ppo` (against the clone, the scripted bots; random and Giant decks). Its own
  "crowns" line stays near zero in self-play by design: judge it by the eval. Pilot (65k decisions): 1-3 / 2-2 against
  the clone in 4 games, 4-0 against the scripted bots. Not yet: the real 1.1 s deploy delay, the live-screen bridge.
- **PPO with worker processes** (2026-11-28): the plain `Learner` steps every battle on one thread (0.98 of a core;
  32 battles were no faster than 16), so `sim/ppo.py --workers N` switches on the library's process farm. The user's
  cap: **4 workers** (`--envs 32 --workers 4`): 12 s an update against 22 s, ~1.8x; the first update takes ~8 min
  while the workers start. Run in the app's Terminal panel (tab "PPO 4 workers") so the user can watch it:
  `python -m sim.ppo --steps 50000000 --save runs/sim/ppo_w4 --envs 32 --workers 4 --games 100` (a run's battle
  setup is fixed: `runs/sim/ppo`, the earlier single-process run, stopped at ~3M decisions, can't be continued with
  workers). A started run resumes with the same command.

- The 4-worker run also hit a royalelearn bug at its first gate (evaluation workers read the snapshot index once at
  start: "no snapshot 'snap:v2'"); `sim/ppo.py` re-reads it on a miss (75c423a). Resumed from 2.52M, past the 3M gate.

## The live bridge (2026-11-28: built, `sim/live.py`; first offline test done)

Goal: the simulator-trained network (clone or PPO) plays the real game on MuMu. RoyaleGym's
`SpatialObsBuilder.build(state: BattleState, team, action_mask)` turns any battle state into the network's input, so
the bridge is "live eyes -> BattleState", nothing more:

- **Clock:** `State.time_left` / `overtime` -> `tick` (20 ticks a second), `elixir_rate`, `overtime`.
- **Our player:** elixir (eyes) -> `elixir_milli`; hand + next card names -> engine card ids (card table
  `display_name` -> `name`, plus Evo/Hero forms); our tower HP (`OUR_HP_BOXES`) -> `tower_hp`; crowns from fallen
  towers.
- **Their player:** hand hidden (the builder's default reveal hides it); elixir counted from their plays
  (`bot/elixir.py` / the builder's own `MatchMemory`).
- **Units:** the unit detector's (name, side, tile) -> `EntityState` (engine subtile coords, team, card id, flying
  and radius and max HP from the card table at the match's level; HP unknown -> max); crown towers as entities with
  their `tower_slot` and read HP.
- **Action mask:** slot x tile legal when affordable and placeable (`bot.brain.legal`, pocket after a tower falls).
- **Decision:** `Learner.load_policy(...)` sampled (never greedy) every 0.5 s; action -> (slot, tile) via the
  `TileActionParser` layout -> `Hands.play`. The real ~1.1 s tap-to-land delay is not in training yet.
- **First test:** offline, on recorded bot battles (`data/bot_matches/bot_*.mp4`): eyes -> state -> network, compare
  its picks with what v39 played; then Training Camp / friendlies on MuMu.
- **Built** (`sim/live.py`, `bot.loop --brain sim --model runs/sim/clone_10k`): `LiveBrain` (eyes State -> BattleState
  -> network -> Play), `SimBrain` (the loop's brain interface, asked every 0.5 s as trained, no rules/finisher).
  Engine frame: units 18,000 subtiles a tile, our side at the bottom; the parser's tiles have y from OUR back row,
  flipped to bot.brain rows. Names: card table + RoyaleAPI keys + ALIASES map all 113 detector unit classes and every
  non-event card. Building entities need a footprint (the engine's placement rules), built from footprint_tiles.
  `python -m sim.live --check` (made-up frame), `--video <bot_*.mp4>` (a recorded battle: the network's picks beside
  the bot's).
- **Made-up Hog Rider on our right lane:** the clone answers Mini P.E.K.K.A / Knight at (14-17, 21-24), all plays on
  our half.
- **On a real recording** (`bot_20261011_005358`, v38's 26 plays): every state reads right (hand ids, elixir, clock,
  legal plays), but the clone plays ~2% of its 0.5 s decisions, against 3-7% inside the simulator (10-28 cards a
  seat a game): it is held back ~3x live. Suspects, in order: the observation builder's match memory never sees a
  play happen (enemy elixir stays at its seed, our cycle unknown: `see_presses` / memory APIs), units always at full
  HP with no deploy timers. Next: compare one simulator observation with the bridge's for the same situation, field by
  field (`vector_offsets`), and feed the memory the plays the eyes see (red deploy clocks, our own taps).
- **Field-by-field diff** (a simulator moment described to the bridge as the eyes would): everything seen matched
  (hand, units, elixir); the memory fields didn't. The builder spots a play when a card leaves a hand between frames:
  ours works live (the bridge passes our real hand each frame), theirs never does (their hand is hidden), so it held
  them at 10 elixir all battle. Fix: `LiveBrain.observation` writes the bot's own count (`bot.elixir`, from their
  deploy clocks; `State.their_elixir`) into the `enemy_elixir` field. Recorded battle: 1 play -> 6 (Mini P.E.K.K.A at
  the right bridge, Musketeer and Minions on defence). Still missing: deploy timers (`enemy_deploying`), unit HP,
  their cards seen / possible hand. Next: a live Training Camp match with `--brain sim`.


## The simulator brain live on Null's Royale (2026-11-28 afternoon)

Null's Royale (the user's private server) runs on MuMu instance 1 "NullsRoyale" (Android 12, adb 127.0.0.1:16416);
instance 0 is gone. The bot taps Battle there itself (private server, allowed):
`.venv\Scripts\python.exe -u -m bot.loop --matches 3 --brain sim --model runs/sim/ppo_w4 --window NullsRoyale --device 127.0.0.1:16416 --tag <label> *> out\<log>.log`
(`--model` = a run folder: its newest checkpoint; `--friendly` to wait for a match without tapping Battle). Results go
under deck "sim" + the tag (labels before 14:40 read "sim-giant-...": that was the default --deck, not the deck played).

- **Training Camp, clone_10k:** 3-crown win in 70 s (the trainer's towers are level 3, ours 16: the levels won it).
- **Real players, all level 16, before the fixes below:** clone 0-3 (Hog 2.6), PPO 26M 0-1 (Hog) and 0-3 (user's
  Furnace / Graveyard / Goblin Hut / Poison deck), most lost early. It never played Goblin Hut or Poison.
- **Fix 1 (c78e2b7): the memory started from the simulator template**, whose hand is the Giant deck: Knight, Archer,
  Giant... stayed in own_deck all battle. Now `LiveBrain` resets the builder on the battle's first real frame. With
  Poison, Goblin Hut, Graveyard, Knight in hand and a Hog coming, PPO went from Knight 195/400 to Goblin Hut 288/400.
  Next 3 games: 0-3 but all full 3:00, the last 0-1.
- **Fix 2 (d12a4b5): their cards seen** (enemy_cards_seen / enemy_possible_hand / enemy_plays) were empty all
  battle (the builder reads enemy plays off their hidden hand). `TheirDeploys`' named cards now go into the memory.
- **After both fixes: 3-5 against real players** (the first win: 3 crowns, +45 trophies).
- **Card model misses 19 cards** (Goblin Hut is read as Tornado; also Barbarian Hut, Barbarians, Electro Giant, Lava
  Hound, Minion Horde, Mirror, Sparky, event cards) and its training crops are gone from disk: a separate session is
  rebuilding the dataset and retraining it.
- **Still missing from the bridge:** unit HP (always max), deploy timers, the ~1.1 s tap-to-land delay.
- **PPO run** `runs/sim/ppo_w4` (32 envs, 4 workers): 42.5M of 50M at 14:22, slowed while the card session used
  the CPU. When it ends: `python -m sim.ppo --eval runs/sim/ppo_w4`, then Null's matches with it.

## Card model rebuilt: 174 classes (2026-11-28 evening)

Live on Null's Royale the card model read Goblin Hut as Tornado all game (19 cards of `data/cards/_reference/cards.json`
had no class), and the labelled crops (`data/cards/<Card>/`, `data/datasets/cards`) were gone from disk. Rebuilt:

- `python -m src.training.pseudo_cards data/bot_matches data/matches data/tvroyale --every 1 --cap 8`: the old model
  names hand/next crops of every clip (its own layout from `layouts.yaml`; `bot_*` -> `settings_bluestacks.yaml`) and
  keeps reads >= 0.98, at most 8 per card per clip -> ~103k crops. Unsure ones go to `data/cards/_unsure/` (unused).
- Goblin Hut: the "Tornado" crops of the three Null's videos (all Goblin Hut by eye); `bot_20261128_134849`'s are
  held out in `data/cards/_holdout_goblin_hut/` for an honest check.
- `python -m src.training.synth_cards "<Card>=<royaleapi key>" --n N`: crops made from RoyaleAPI art
  (`data/cards/_reference/cards-150/`), 2/3 as the hand shows a card, 1/3 as the Battle Deck does (`bot.deck`).
  150 for each new class; thin or missing old classes topped up to 100 (Three Musketeers, Giant Skeleton,
  Firecracker (Evo), Clone, Phoenix, Electro Dragon, ... had no footage at all).
- A first model on that data flagged the old model's confident mistakes, checked by eye and moved: greyed Goblin Huts
  filed as Tornado (62), cost-5 Barbarians as Barbarian Barrel (Hero) (26), Minion Horde as Minions (20), greyed
  Musketeers as Heal Spirit (145); junk crops to `_unsure`.
- `dataset_builder cards --aug 2 --max-per-class 800` (new flag), `train_cards --model <previous> --epochs 20
  --batch 32` (light, beside PPO): **val top-1 0.993**, 174 classes. Goblin Hut read on all three Null's videos,
  0 Tornado (the held-out crops 80/80); `tests/deck_tab.jpg` still reads its 8 cards. Earlier weights:
  `models/cards/best_round5_pre175.pt` (old 155), `best_round6_175.pt` (first rebuild).
- **Raging Prince is left out**: RoyaleAPI's art for it is Prince's, pixel for pixel, so a class trained on it took
  real Prince reads (12 of 14 on val). It needs real footage (or its true art) before it gets a class; its synthetic
  crops wait in `data/cards/_raging_prince_synth/`. The other event cards (Super ..., Terry, Santa Hog Rider, Party
  Hut/Rocket) and the rest are classes now, trained on art only: check them against footage when they show up.
- Next round: 181 faded, misaligned Mohamed_Light crops the old model had called Arrows were moved to `_unsure`
  after this training (Arrows val 0.71 was those, not real Arrows); retrain whenever convenient.
- **Evening (user away, "make it win"):** final PPO 50M (simulator: beats the clone 76-24) live 1-4 (old card model),
  1-4 (new 174-class card model: Goblin Hut now read and played). `python -m sim.decks` ranks decks for the network
  in the simulator (PEKKA bridge 78% ... hog 2.6 34%); deck 1 (Bandit, Evo Battle Ram, E-Wiz, Fireball, Miner,
  P.E.K.K.A, Evo Royal Ghost, Zap) went 1-9 live: the ranking doesn't carry over by itself.
- **Fix 3 (451ab1e): our back row is never offered.** Row 31 (behind the king tower, engine y 0) is legal in the
  engine but the tap lands on the king tower's base live and nothing drops (the card stays selected): half of the
  network's opening picks, 23 of the failed plays in the 1-9 run (no failures on any other row). After: 3-7 with the
  same deck, 5 of 258 plays failed.
- **Evo / Hero:** the network plays them as base cards and never presses a hero ability (no button actions in the
  bridge or the training): prefer Evos with passive bonuses.
- **PPO resumed to 100M** (`--steps 100000000`, same folder, terminal tab "PPO to 100M", ~10 h).

### Evening (2026-11-28): deck test, back row, research, specialised PPO

- **PPO 50M** (`runs/sim/ppo_w4`, final): 76-24 against the clone in the simulator, but live 1-4 and 1-4 (old / new
  card model, Graveyard deck). Clone with both memory fixes: 1-4.
- **`python -m sim.decks`**: every deck against every other, PPO both seats. PEKKA bridge 78% ... Hog 2.6 34%. Live it
  didn't carry over: the user's PEKKA deck (slot 1) went 1-9.
- **Back row (451ab1e):** half the network's opening picks were bot row 31 (behind the king tower): legal in the
  engine, but live the tap lands on the king tower's base and the card stays selected. Masked out live. PEKKA deck
  after: 3-7.
- **Research (public CR bots):** nobody has published one that beats strong humans; the "Clasher" ladder account is
  unverified (Supercell hired the tool's author). What the serious projects found works: play-time lookahead in a
  "digital twin" engine (+71% / 0.625 -> 0.944), training with the real action delay and noisy inputs, one deck with
  more data, hunting bridge bugs. Sources: Redaelm47/clash-royale-reinforcement-learning, itzik123/ClashRoyaleAi,
  bean-lin/ClashAI.
- **`sim.ppo --delay --deck --init`** (1513ce4). Running: `runs/sim/ppo_gy`, the user's Goblin Hut / Graveyard deck
  (slot 3, now selected in the game) against the 11 decks of sim.decks, 0.5-1.5 s command delay, from the clone (a PPO
  snapshot has no probe rows, so warm start refuses it; `royaleimitate.save_actor` writes them but resuming ppo_w4
  is refused: env_spec_digest changed). Tab "PPO Graveyard deck", log `out/ppo_gy.log`, 30M decisions (~7 h). Test
  its checkpoints live with `--model runs/sim/ppo_gy`.
- **Next:** play-time lookahead (an engine twin fed the live plays), unit HP / deploy timers in the bridge.

## 2026-11-30: the RoyaleGym recipe on Null's (RoyaleBot)

- **One deck, as dealt live:** `sim.ppo --deck "user graveyard" --evolved Knight,FirespiritHut --delay` (EvoDeckCurriculum
  deals the Evo forms; the Hero Ice Wizard trains as a plain Ice Wizard: RoyaleBot 0.1.4 can't press hero buttons).
  Run `runs/sim/ppo_gyevo`, from ppo_gy99's checkpoint (`runs/sim/ppo_gy99/actor`), under
  `sim.watchdog --idle 10800` (terminal c13).
- **Promotion gates:** royalelearn's gate (~2,200 battles) took hours on CPU and looked like a hang; now on the GPU in
  lockstep, 4.6 min. A promoted snapshot becomes a RoyaleBot folder by copying a bot folder and swapping in the
  snapshot's `actor.safetensors` (same 33 tensors), no resume needed: `runs/sim/ppo_gyevo/bot_v1`.
- **`sim.ppo --eval NEW --against OLD --deck D --evolved ...`:** head to head, mirror, with the tap delay.
- **Live on Null's (10 matches each, `sim.rb_loop`):** ppo_gy99 3-7 (without, then with the Evo/Hero mapping in
  `sim.rb_play`); bot_v1 (gate 60.3% vs ppo_gy99, sim 59-41) **5-5**.
