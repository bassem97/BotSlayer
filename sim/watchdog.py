"""Run a resumable command (sim.ppo) and restart it when its log stops growing: royalelearn 0.5.26 runs have hung
three times with every process idle but the evaluation workers spinning (2026-11-28 twice, 2026-11-30 ppo_gyevo at
12M). The run resumes from its newest checkpoint with the same command.

    python -m sim.watchdog --log out/ppo_gyevo.log -- python -u -m sim.ppo --save runs/sim/ppo_gyevo ...
"""
import argparse
import os
import subprocess
import time


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--log", required=True, help="the command's output goes here (appended)")
    ap.add_argument("--idle", type=int, default=600, help="seconds without log growth that count as a hang")
    ap.add_argument("--restarts", type=int, default=20)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    args = ap.parse_args()
    cmd = args.cmd[1:] if args.cmd[:1] == ["--"] else args.cmd
    for n in range(args.restarts + 1):
        with open(args.log, "a", encoding="utf-8") as log:
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        size, still = -1, time.time()
        while proc.poll() is None:
            time.sleep(15)
            now = os.path.getsize(args.log)
            if now != size:
                size, still = now, time.time()
            elif time.time() - still > args.idle:
                print(f"{time.strftime('%H:%M:%S')} log idle {args.idle} s: restart {n + 1}", flush=True)
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], capture_output=True)
                proc.wait()
                break
        else:
            print(f"{time.strftime('%H:%M:%S')} exited with {proc.returncode}", flush=True)
            if proc.returncode == 0:
                return 0
            time.sleep(30)  # a crash: resume too (a real bug repeats and runs out of restarts)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
