# Next plan (written 2026-12-03 02:30)

Goal: the bot wins live matches on Null's Royale (MuMu instance 1, never the official server), Graveyard deck only
for now.

Where it stands: the best is `eval/best.json` (the enemy-hand network, `runs/cr/candidates/c8_hand_u300.pt`, with the
spell-target rule). A candidate is kept only if it beats the best over 1000 battles above 50% with its whole 95%
interval above 50%, and no scripted opponent drops by more than its interval (`sim.cr_eval`; failures go to
`eval/rejected.md`).

## Steps, in order

1. **Candidate 4, the lookahead: passed the test 2026-12-03 03:45** (`eval/c4_look.json`, not committed, and
   `eval/best.json` not changed yet). Against the best without it 97.0% [95.9, 98.1] (970-0-30); random 100.0%,
   ScriptedBot 97.5 -> 99.6%, cycle 99.3 -> 100.0%, frozen 85.8 -> 100.0%. Read it as a ceiling: in the simulator the
   lookahead plays on in the very game it is tested in, against the very network it meets. Live, its battle is the
   twin (not the game's fights) and the opponent a person. So the open part is live: `sim.cr_play --look`
   (`sim.rb_loop --look`), where a lookahead must fit the link's half second.
   - Speed: 24 decisions on took 1.9 s a play on the CPU and 0.50 s on the GPU. Live it now runs on the GPU with 16
     decisions: over a recorded match (`out/_look_live_check.py`) 419 ms a frame with a lookahead (p95 625; 10 of 53
     over 500 ms, late in the match, where the play goes out one frame later).
   - 16 decisions against the best without it: 92.4% [90.8, 94.0] (924-0-76; `eval/c4_look_h16.json`,
     `sim.cr_eval --look --horizon 16 --only best`).
   - Live, the first 5 matches (`out/live_look1_loop.log`): 3 won, 2 left in their last seconds, the bot ended by a
     lookahead that could not start (its battle was the twin written as a replay: the simulator's own towers, which
     had fallen; and a command still queued). Fixed: the lookahead now copies the twin's battle as it stands
     (`Twin.fork_into`, `VectorBattle.fork_from`), its towers at the game's hit points (`out/_look_towers.py`: equal
     at 6 points of a match), 0.31 s a play, and a lookahead that raises leaves the network's pick.
   - **Live, 20 finished matches with it: 13 won, 7 lost** (3-0 before the fix, 10-7 after it,
     `out/live_look2_loop.log`; the 2 left matches not counted, by the user's word). 605 lookaheads after the fix,
     none failed, 332 ms each, 19 over 500 ms; the pick changed in 429, to a wait in 152. The fine-tuned network
     without a lookahead was 11-6 live, so 20 matches show no gain yet, and nothing like the simulator's 92%.
     Still owed: 20 matches of the same network without it (it has 2, both won).
1b. **Candidate 10, the field widened to Null's decks (training since 2026-12-03 07:17).** The user, watching: weak
   defence, poor card timing, sometimes a wrong placement; not the lookahead. The 59 recorded live matches agree
   (`out/_why.py`, `out/_gy.py`): who takes the first princess tower won 43 of 49; in losses 8,600 tower damage
   taken against 3,300 in wins, while the Graveyards do their work (131 of them, 1,400 damage each); 5.8 elixir
   held on average against the opponents' 5.0; 14% of defending troops in the other lane. Self-play had met 12 field
   decks, 53 cards; Null's opponents played 104 cards, 55 of them never met. So: the 145 opponent decks recorded
   live (`sim/live_decks.json`, all played by crforge without a fault, their cards plain) added to the field
   (`sim.cr_ppo --decks`), the best trained 300 updates on it (`out/chain_c10.sh`, `runs/cr/c10_live`), then the
   suite with the head-to-head (`eval/c10_live_u300.json`) and a second measure the mirror cannot give: both networks
   against the live decks, ScriptedBot and the frozen network playing them (`sim.cr_eval --decks`,
   `eval/live_field_c10.json` against `eval/live_field_c8.json`).
   - **Rejected 2026-12-03 10:15** (`eval/rejected.md`): against the best 45.7% [42.6, 48.8]; on the live decks
     ScriptedBot 98.5 -> 99.1%, the frozen network playing them 84.3 -> 86.5% (inside the interval). Not played live.
   - The opponents are not the weak spot: on the live decks the best beats the frozen network 84.3%, the all-replays
     imitation (`runs/cr/bc_all/best.pt`) 86.1%, and itself playing them 72.5% (`sim.cr_eval --fieldnet`,
     `eval/live_field_c8_vs_*.json`). Self-play's opponent is already the hardest there is.
1c. **Candidate 11, the live link's delay in training: stopped at update 200, no gain (2026-12-03 13:00). The
   lookahead told of the delay is the gain: live matches running.** Found in the live logs:
   a play of ours has left our hand 30 to 40 ticks after the frame it was decided on, every time (`out/_delay.py`:
   1,184 plays of 4 runs, mean 37 to 39 ticks, none under 20; with or without the lookahead), and the bot decides
   nothing until it has, so our plays are never under 2 seconds apart (opponents: 17% of theirs are). 20 of those
   ticks are the game's own play delay, which crforge has too (`PLAY_DELAY_TICKS`); the rest is the link (it seems to
   take a play at its next 10-tick turn). So against the simulator the bot trained in, live gives a play 2 decisions
   late and locks the bot for 7 decisions after each. Measured there (`sim.cr_eval --lag 1,2,7`): the best against
   the frozen network on the live decks falls from 84.3% to **70.7% [67.9, 73.5]**
   (`eval/live_field_c8_lag1_2_7.json`), near what it wins live (65%). A part of the user's weak defence and poor
   timing: the defender arrives half a second later than the bot planned, and the second card 2 seconds after the
   first.
   - `sim.cr_ppo --delay 2 --lock 7`: our seat trains with that, the other seat plays at once, as people do
     (`out/chain_c11.sh`, `runs/cr/c11_delay`, the best's own recipe otherwise). Tests: the delayed measure at
     updates 100, 200, 300; the head-to-head with both delayed (`--best-lag`); the standard suite (the gate).
     **Result: 73.7% [71.0, 76.4] at update 100, 72.5% [69.7, 75.3] at update 200** against the best's 70.7%:
     inside the noise, so the run was stopped at 200 for the live matches below (`runs/cr/candidates/
     c11_delay_u100.pt`, `_u200.pt`; never through the gate, so neither kept nor in `eval/rejected.md`).
   - Which part costs: the lock alone (`--lag 1,0,7`) 81.9% [79.5, 84.3], the lateness alone (`--lag 1,2,3`)
     72.2% [69.4, 75.0]. So the lateness, not the lock. Of 12,533 late plays 30 were no longer legal when they
     landed: the play still goes through, it is just aimed at a board half a second old. Units shown where they
     will be by then (`--lead 2`, straight-line): 73.0% [70.2, 75.8], not a fix.
   - **The lookahead told of the delay** (`Look(delay=2)`, `Fork`: the candidate is given 2 decisions on, our seat
     waiting until then), the best under live timing against the frozen network, 250 battles each
     (`eval/live_field_c8_lag_look_d2.json`, `_d0.json`): no lookahead 64.8%, the lookahead not told (as it played
     live until now, 13-7) 87.6% [83.5, 91.7], **told 94.0% [91.1, 96.9]**. `sim/cr_play.py` passes `delay=2` since
     13:00. In the simulator the lookahead forks the real battle; live it forks the twin, so the live gain is the
     twin's to lose. **Live, 20 finished matches with it: 12 won, 8 lost** (`out/live_c8lookd2_loop.log`, 13:00 to
     14:31; one match left and played again). 795 lookaheads, none failed, 398 ms each (p95 514, 44 over 500 ms),
     the pick changed in 503. Not told of the delay it was 13-7: no live gain from the delay alone, where the
     simulator said 87.6 -> 94.0%. Step 1d is why.
1d. **The twin's troops were not the game's (found 2026-12-03 13:10).** The live lookahead forks the twin, a replay
   of the plays seen, and its fights are not the game's: over 6 recorded matches its troops were the game's (same
   cards, same counts) in 1 frame of 4, 17% of the game's troops were not in it and a third as many were only in it
   (our Ice Wizard alive there in half the frames it was dead in the game), and a fork's forecast of the towers'
   damage 5 seconds on was worse than saying "none" (off by 642 hit points against 441). The network never saw this
   (`sim.cr_live.see` shows it the game's board); the lookahead planned on it. Also the twin's elixir: over 1 off
   the enemy's in 35% of frames, ours in 7% (`out/_twin_drift.py`).
   - Fix (`out/_patch_sync.py`, in `sim/cr_live.py` since 2026-12-03 14:32): `Twin._set_troops`, as the
     towers already follow the game's: at every frame a troop in both takes the game's hit points and point, one the
     game has had for two frames and the twin has not is placed, one the twin has had for two frames and the game
     has not dies; replayed with the frames on a rebuild. `fork_into` gives the copies the game's elixir.
     Measured (`out/_sync.py`): the troops the game's in 74% of frames, the forecast off by 193 hit points; a frame
     takes 11 ms (was 8), the worst 200 to 260.
     In the real code, 3 of those matches: 20.3 -> 71.5% of frames, the forecast off by 874 -> 264 (saying "none":
     555); the bot over a recorded match with the lookahead: 416 ms a frame with one (p95 547), as before.
   - **Live, 20 finished matches with it (the lookahead told of the delay as well): 17 won, 3 lost**
     (`out/live_c8sync_loop.log`, 14:33 to 16:24), against 12-8 and 13-7 without it (25 of 40). 764 lookaheads, none
     failed, the troops never stopped following, 368 ms each (p95 495, 37 over 500 ms), the pick changed in 496.
     **A second 20, the same bot: 18 won, 2 lost** (`out/live_c8sync2_loop.log`, 16:24 to 17:45; 809 lookaheads,
     none failed, 333 ms each, p95 454). Together **35 of 40 (87.5%) against 25 of 40 (62.5%)** without the
     troops followed: 1 chance in 53 of being luck (Fisher, two-sided, 0.019). The live bot from here on is the
     best network with this lookahead.
   - The loop lost 8 minutes on each of 5 matches that never began (`sim.rb_loop`): after a win the game opens the
     trophy road over the menu by itself, and the taps on Battle stopped at the first look that did not show the
     menu. Now, until our first play, Battle is tapped whenever the menu shows and the trophy road's OK when it
     does: the 12 matches after that all began. `out/chain_live.sh` started again under the same name goes on.
   - Not done: the lookahead is only asked when the network picks a play; when it picks a wait nothing checks it.
2. **20 live matches of the best on Null's** (`python -m sim.rb_loop --cr --bot <best> --matches 20`). It has only
   2 live matches so far (both won); the network before it was 11-6 live. Needs MuMu running. Never stop the loop
   during a battle.
3. **Candidate 9, the wide network.** Its all-replays training stage never started (`runs/cr/bc_wide_gy` is the
   Graveyard-games stage only; 9-11 over 20 live matches). Train it on `data/il_rows/all`, fine-tune on
   `data/il_rows/gy`, then the 1000-battle test. Worktree `BotSlayer-c9`, branch `c9-wide-memory`.
4. **Decision speed.** The game link sends the board every 10 ticks (twice a second) and takes a play at its next
   turn; `royalebot/link.py` has no rate setting and the rate is set in the app's build, which is not ours. Not
   changeable from here. What is ours: the lock (step 1c). The bot waits for a play to leave the hand because the
   twin does not know of it until then; a twin told of the play when it is sent could decide on.
5. **Win-chance output.** The networks' value output is untrained for judging positions; train it on self-play
   results so the lookahead can score a position instead of playing 24 decisions on.

Steps 1 and 2 need MuMu; 3 to 5 run in the simulator. The GPU takes one job at a time (12 GB).

## Not now

- Other decks (the user says when).
- The Clash AI free-model benchmark: only if our bot stalls (10 matches on Null's before any distilling).
