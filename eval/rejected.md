# Rejected candidates

One line a candidate that failed the gate (head-to-head against the best over 1000 battles above 50% with its 95%
interval entirely above 50%, and no scripted opponent down by more than its interval). The best stays as eval/best.json.

- 2026-12-02 **Candidate 7, plain self-play on to update 600** (the kept update 300 trained 300 more, same settings;
  runs/cr/candidates/c7_selfplay_u600.pt, sha 2d7ec444, with the spell-target rule; eval/c7_selfplay_u600.json):
  against the best 49.4% [46.3, 52.5] (493-2-505), not above 50%; ScriptedBot 98.1 -> 96.2% [95.1, 97.4], down 1.9,
  more than its interval; cycle 99.8 -> 99.2% [98.6, 99.8]; random 100.0 -> 100.0%. 300 more updates of the same
  self-play bought nothing: this is also the same-budget control for candidate 8.
