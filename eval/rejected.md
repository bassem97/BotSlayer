# Rejected candidates

One line a candidate that failed the gate (head-to-head against the best over 1000 battles above 50% with its 95%
interval entirely above 50%, and no scripted opponent down by more than its interval). The best stays as eval/best.json.

- 2026-12-02 **Candidate 7, plain self-play on to update 600** (the kept update 300 trained 300 more, same settings;
  runs/cr/candidates/c7_selfplay_u600.pt, sha 2d7ec444, with the spell-target rule; eval/c7_selfplay_u600.json):
  against the best 49.4% [46.3, 52.5] (493-2-505), not above 50%; ScriptedBot 98.1 -> 96.2% [95.1, 97.4], down 1.9,
  more than its interval; cycle 99.8 -> 99.2% [98.6, 99.8]; random 100.0 -> 100.0%. 300 more updates of the same
  self-play bought nothing: this is also the same-budget control for candidate 8.
- 2026-12-03 **Candidate 10, the field widened to Null's decks** (the best trained 300 updates of the same self-play,
  the 145 opponent decks recorded live added to the 12 field decks, sim/live_decks.json;
  runs/cr/candidates/c10_live_u300.pt, sha bb562eb3, with the spell-target rule; eval/c10_live_u300.json): against the
  best 45.7% [42.6, 48.8] (457-0-543), below 50%; ScriptedBot 97.5 -> 98.4%, cycle 99.3 -> 99.4%, random 100.0 ->
  99.9%, frozen 85.8 -> 85.8%. On the live decks, a measure of its own (eval/live_field_c10.json against
  eval/live_field_c8.json): ScriptedBot 98.5 -> 99.1%, the frozen network playing them 84.3 -> 86.5% [84.4, 88.6],
  inside the best's interval. Not played live.
