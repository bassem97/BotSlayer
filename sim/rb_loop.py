"""RoyaleBot match after match on Null's, around a crash of rb-build 0.1.4's app: when a battle ends the game looks up
Google Play's review class (com/google/android/play/core/review/ReviewManagerFactory, in neither APK) and the patched
app aborts ("JNI DETECTED ERROR: java_class == null in call to GetStaticMethodID"); the game link closes with it.
Each round: (re)launch the app, close Null's crash dialog with Back (its only button sends a report), start
sim.rb_play, tap Battle, wait until the link closes (the match ended and the app crashed) or the time runs out.

    python -m sim.rb_loop --bot runs/sim/ppo_w4/bot99 --matches 5
"""
import argparse
import os
import subprocess
import sys
import time

import numpy as np

from bot.hands import ADB
from bot.screen import WindowCapture

PACKAGE = "nullsroyale.rel.free"
MUMU = r"C:\Program Files\Netease\MuMuPlayer\nx_main\MuMuManager.exe"
BATTLE = (0.50, 0.776)  # the menu's Battle button, frame-relative (measured on the 734x1305 MuMu window)
SCREEN = (1440, 2560)


def adb(serial, *args, timeout=60):
    return subprocess.run([ADB, "-s", serial, *args], capture_output=True, encoding="utf-8", errors="replace",
                          timeout=timeout).stdout


def battle_button(f):
    """The menu's yellow Battle button as (x, y) frame fractions, or None (a dialog, the exit popup or loading darkens
    it). Searched for, not fixed: the instance's 900x2000 screen (2026-11-30) moved it from 0.776 to 0.825 of the height,
    the fixed box missed it and the loop pressed Back on the menu forever (Null's "exit?" popup, 2026-12-01)."""
    h, w = f.shape[:2]
    y0, x0 = int(0.6 * h), int(0.3 * w)
    box = f[y0:int(0.95 * h), x0:int(0.7 * w)].astype(int)
    ys, xs = np.nonzero((box[..., 2] > 200) & (box[..., 1] > 150) & (box[..., 0] < 90))
    if len(ys) < 0.06 * box.shape[0] * box.shape[1]:  # the button is ~15% of this box; the timer's gold rim ~1%
        return None
    ya, yb, xa, xb = *np.percentile(ys, [5, 95]), *np.percentile(xs, [5, 95])
    if len(ys) < 0.6 * (yb - ya + 1) * (xb - xa + 1):  # one solid block, not yellow scattered over a battle's hand
        return None
    return (x0 + np.median(xs)) / w, (y0 + np.median(ys)) / h


OK = (0.50, 0.968)  # the trophy road's OK button, frame-relative


def ok_button(f):
    """The trophy road's blue OK button fills the bottom middle (80% of this box blue on it, 0 to 3% on the menu and
    while searching: out/live_c8sync_1_noresult_*.png)."""
    h, w = f.shape[:2]
    box = f[int(0.945 * h):int(0.99 * h), int(0.39 * w):int(0.61 * w)].astype(int)  # BGR, as battle_button's
    return ((box[..., 0] > 200) & (box[..., 2] < 110) & (box[..., 1] > 110) & (box[..., 1] < 200)).mean() > 0.5


def on_menu(cap):
    """The menu's Battle button is showing -> its (x, y) frame fractions, else None."""
    f = cap.grab()
    return None if f is None else battle_button(f)  # a grab can come back empty (2026-11-30): the caller looks again


def relaunch(serial, cap):
    """Restart the app until its menu shows (the post-crash start can hang at 100% loading): -> True on the menu."""
    for _ in range(3):
        adb(serial, "shell", "am", "force-stop", PACKAGE)
        adb(serial, "shell", "monkey", "-p", PACKAGE, "-c", "android.intent.category.LAUNCHER", "1")
        for _ in range(30):
            time.sleep(3)
            if on_menu(cap):  # look before Back: Back on the menu opens Null's "exit?" popup
                return True
            adb(serial, "shell", "input", "keyevent", "4")  # Back: closes the crash dialog without sending it
            time.sleep(1)
    return False


def tap_battle(serial, at=BATTLE):
    # the screen size comes from the device: ClashAI's setup switched the instance to 900x2000 (2026-11-30)
    size = adb(serial, "shell", "wm", "size").split()[-1]
    w, h = (int(v) for v in size.split("x")) if "x" in size else SCREEN
    adb(serial, "shell", "input", "tap", str(round(at[0] * w)), str(round(at[1] * h)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bot", required=True)
    ap.add_argument("--serial", default="127.0.0.1:16416")
    ap.add_argument("--matches", type=int, default=5)
    ap.add_argument("--log", default="out/royalebot_loop.log")
    ap.add_argument("--look", action="store_true", help="sim.rb_play --look: each play checked in a twin battle")
    ap.add_argument("--cr", action="store_true", help="a crforge bot (sim.cr_play; --bot a .pt checkpoint)")
    ap.add_argument("--dump", default="", help="sim.rb_play --dump: each match's raw frames to <this>_<n>.jsonl")
    args = ap.parse_args()
    env = dict(os.environ, ANDROID_HOME=os.environ.get("ANDROID_HOME", r"C:\Users\basse\AppData\Local\Android\Sdk"),
               PYTHONUNBUFFERED="1")
    # MuMu's Null's instance (1) not running: start it and wait for Android to boot (its window can outlive the
    # instance: 2026-12-01 the capture found it, then the first grab said it had closed)
    info = subprocess.run([MUMU, "info", "-v", "1"], capture_output=True, encoding="utf-8", timeout=60).stdout
    if '"is_android_started": true' not in info:
        subprocess.run([MUMU, "control", "-v", "1", "launch"], capture_output=True, timeout=60)
        for _ in range(60):
            time.sleep(3)
            subprocess.run([ADB, "connect", args.serial], capture_output=True, timeout=30)
            if adb(args.serial, "shell", "getprop", "sys.boot_completed").strip() == "1":
                break
        time.sleep(5)
    cap = WindowCapture("NullsRoyale")
    with open(args.log, "a", encoding="utf-8") as log:
        for n in range(1, args.matches + 1):
            if not relaunch(args.serial, cap):
                print(f"match {n}: the menu never showed after 3 restarts; stopping", flush=True)
                return 1
            log.write(f"\n=== match {n} {time.strftime('%H:%M:%S')}\n")
            log.flush()
            bot = subprocess.Popen([sys.executable, "-m", "sim.cr_play" if args.cr else "sim.rb_play", "--bot", args.bot, "--serial", args.serial]
                                   + ["--look"] * args.look + (["--dump", f"{args.dump}_{n}.jsonl"] if args.dump else []),
                                   stdout=log, stderr=subprocess.STDOUT, env=env)
            time.sleep(10)  # model load + handshake
            for _ in range(60):  # tap while the menu still shows (a fresh MuMu boot ignored a minute of taps)
                at = on_menu(cap)
                if not at:
                    break
                tap_battle(args.serial, at)
                time.sleep(3)
            # royalebot-play keeps waiting for the next battle after "battle over" while the app crashes and its own
            # restart can hang at 100% loading: the round ends at that line (or when the link closes, or after 8 min).
            start, result = time.time(), "no result"
            while time.time() - start < 8 * 60 and bot.poll() is None:
                time.sleep(3)
                with open(args.log, encoding="utf-8", errors="replace") as f:
                    lines = f.read().split(f"=== match {n} ")[-1].splitlines()
                if not any(line.startswith("t=") for line in lines):  # no play yet: still before the battle
                    # 2026-12-03, 3 of 11 matches lost 8 minutes each: after a win the game opens the trophy road by
                    # itself over the menu (a blue OK at the bottom), the taps above stopped and nothing closed it
                    shot = cap.grab()
                    at = None if shot is None else battle_button(shot)
                    if at:
                        tap_battle(args.serial, at)
                    elif shot is not None and ok_button(shot):
                        tap_battle(args.serial, OK)
                over = [line for line in lines if line.startswith("battle over")]
                if over:
                    result = over[-1]
                    time.sleep(3)
                    break
            if result == "no result":  # what the screen showed when no battle came (3 of 10 on 2026-12-02, unexplained)
                shot = f"{args.log[:-4]}_noresult_{n}.png"
                with open(shot, "wb") as png:
                    subprocess.run([ADB, "-s", args.serial, "exec-out", "screencap", "-p"], stdout=png, timeout=60)
                print(f"match {n}: screen saved to {shot}", flush=True)
            if bot.poll() is None:
                bot.kill()
            print(f"match {n}: {result}", flush=True)


if __name__ == "__main__":
    main()
