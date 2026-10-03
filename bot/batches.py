"""Unattended batches: the bot plays MATCHES matches, the bug hunter reads them, one line goes to the summary; again,
until --batches are done or the stop file (data/bot_matches/STOP) is there.

    python -m bot.batches --batches 3

Each batch's log: data/bot_matches/run_batch_<date>_<n>.log; its hunter report: runs/review/bughunt_*.txt; the summary:
runs/review/batches.txt (time, brain, wins-losses, the hunter's incidents by kind). Delete the stop file to play again.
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
    wins = sum(r["result"] == "win" for r in rows)
    kinds = Counter(dict((k, int(n)) for k, n in re.findall(r"^== (.+?): (\d+) in", report, re.M)))
    found = ", ".join(f"{k} {n}" for k, n in kinds.most_common()) or "none"
    decks = ", ".join(sorted({r["deck"] for r in rows})) or "-"
    return f"{since}  {decks}  {wins}-{len(rows) - wins}  hunter: {found}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--batches", type=int, default=3)
    ap.add_argument("--matches", type=int, default=10)
    args = ap.parse_args()
    for n in range(1, args.batches + 1):
        if STOP_FILE.exists():
            print(f"{STOP_FILE} is there: stopped before batch {n}", flush=True)
            break
        since = f"{datetime.now():%Y-%m-%d %H:%M}"
        log = OUT / f"run_batch_{datetime.now():%m%d_%H%M}_{n}.log"
        print(f"batch {n}: {args.matches} matches -> {log}", flush=True)
        with open(log, "w", encoding="utf-8") as f:
            subprocess.run([sys.executable, "-m", "bot.loop", "--matches", str(args.matches)], stdout=f,
                           stderr=subprocess.STDOUT)
        hunt = subprocess.run([sys.executable, "-m", "bot.bughunt", "--since", since], capture_output=True,
                              text=True, encoding="utf-8", errors="replace")
        rows = [r for r in read_results() if r["time"] >= since]
        line = summary_line(since, rows, hunt.stdout)
        SUMMARY.parent.mkdir(parents=True, exist_ok=True)
        with open(SUMMARY, "a", encoding="utf-8") as f:
            f.write(line + "\n")
        print(line, flush=True)


if __name__ == "__main__":
    main()
