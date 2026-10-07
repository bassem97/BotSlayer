"""Unattended batches: the bot plays MATCHES matches, the bug hunter reads them, one line goes to the summary; again,
until --batches are done or the stop file (data/bot_matches/STOP) is there.

    python -m bot.batches --batches 3
    python -m bot.batches --batches 1 --arms .worktrees/v13 .   # two versions, one match each by turns
    python -m bot.batches --batches 1 --models models/brain/best.pt models/brain/wins.pt   # two learned brains

Each batch's log: data/bot_matches/run_batch_<date>_<n>.log; its hunter report: runs/review/bughunt_*.txt; the summary:
runs/review/batches.txt (time, each brain's wins-losses, the hunter's incidents by kind). Delete the stop file to play
again. --arms: checkouts of two versions (or more), a match from each by turns, MATCHES each a batch: both meet the
same opponents as the trophies move (v13's 16-14 and v14's 12-19 on 2026-10-03 were played at 1,100 and 1,300).
"""
import argparse
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from bot.loop import OUT, STOP_FILE, read_results

SUMMARY = Path("runs/review/batches.txt")


def summary_line(since, rows, report):
    """A batch's results.csv rows and its hunter report -> one line."""
    kinds = Counter(dict((k, int(n)) for k, n in re.findall(r"^== (.+?): (\d+) in", report, re.M)))
    found = ", ".join(f"{k} {n}" for k, n in kinds.most_common()) or "none"
    records = []
    for deck in sorted({r["deck"] for r in rows}):
        wins = sum(r["result"] == "win" for r in rows if r["deck"] == deck)
        records.append(f"{deck} {wins}-{sum(r['deck'] == deck for r in rows) - wins}")
    return f"{since}  {', '.join(records) or '-'}  hunter: {found}"


def arm_command(arm, model, python):
    """One match of an arm: a checkout (`arm`, its own .venv) or, in this checkout, a learned brain (`model`),
    its results labelled with the model's name."""
    if arm:
        return [str(Path(arm).resolve() / ".venv/Scripts/python.exe"), "-m", "bot.loop", "--matches", "1"]
    cmd = [python, "-m", "bot.loop", "--matches", "1"]
    return cmd + ["--model", model, "--tag", Path(model).stem] if model else cmd


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batches", type=int, default=3)
    ap.add_argument("--matches", type=int, default=10, help="matches a batch (with --arms: each arm's)")
    ap.add_argument("--arms", nargs="+", help="checkouts of the versions to alternate, a match each by turns")
    ap.add_argument("--models", nargs="+", help="learned brains to alternate in this checkout, a match each by turns")
    args = ap.parse_args()
    for n in range(1, args.batches + 1):
        if STOP_FILE.exists():
            print(f"{STOP_FILE} is there: stopped before batch {n}", flush=True)
            break
        since = f"{datetime.now():%Y-%m-%d %H:%M}"
        log = OUT / f"run_batch_{datetime.now():%m%d_%H%M}_{n}.log"
        print(f"batch {n}: {args.matches} matches -> {log}", flush=True)
        with open(log, "w", encoding="utf-8") as f:
            if args.arms or args.models:
                arms = [(a, None) for a in args.arms or ()] + [(None, m) for m in args.models or ()]
                for k in range(args.matches * len(arms)):
                    if STOP_FILE.exists():
                        break
                    arm, model = arms[k % len(arms)]
                    f.write(f"=== {arm or model}, match {k // len(arms) + 1}\n")
                    f.flush()
                    known = ["--known-levels"] if model and (n, k) != (1, 0) else []  # read once, before the first
                    subprocess.run(arm_command(arm, model, sys.executable) + known, cwd=arm or ".", stdout=f,
                                   stderr=subprocess.STDOUT)
            else:
                subprocess.run([sys.executable, "-m", "bot.loop", "--matches", str(args.matches)], stdout=f,
                               stderr=subprocess.STDOUT)
        hunt = subprocess.run([sys.executable, "-m", "bot.bughunt", "--since", since], capture_output=True,
                              text=True, encoding="utf-8", errors="replace")
        rows = [r for r in read_results() if r["time"] >= since]
        line = summary_line(since, rows, hunt.stdout)
        # The margin (their towers' HP lost less ours, -2 to 2) says more than 10 results (bot.scorecard)
        card = subprocess.run([sys.executable, "-m", "bot.scorecard", "--since", since], capture_output=True,
                              text=True, encoding="utf-8", errors="replace").stdout
        card = "\n".join("    " + s for s in card.splitlines() if s.strip() and not s.startswith("reading"))
        SUMMARY.parent.mkdir(parents=True, exist_ok=True)
        with open(SUMMARY, "a", encoding="utf-8") as f:
            f.write(line + "\n" + card + "\n")
        print(line + "\n" + card, flush=True)


if __name__ == "__main__":
    main()
