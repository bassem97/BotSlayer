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

from bot.hands import ADB
from bot.screen import WindowCapture

PACKAGE = "nullsroyale.rel.free"
MUMU = r"C:\Program Files\Netease\MuMuPlayer\nx_main\MuMuManager.exe"
BATTLE = (0.50, 0.776)  # the menu's Battle button, frame-relative (measured on the 734x1305 MuMu window)
SCREEN = (1440, 2560)


def adb(serial, *args, timeout=60):
    return subprocess.run([ADB, "-s", serial, *args], capture_output=True, encoding="utf-8", errors="replace",
                          timeout=timeout).stdout


def on_menu(cap):
    """The menu's yellow Battle button is showing (measured 0.78 of its box yellow; dialogs and loading darken it)."""
    f = cap.grab()
    if f is None:  # a grab can come back empty (2026-11-30, after match 2): not the menu, the caller looks again
        return False
    h, w = f.shape[:2]
    box = f[int(0.74 * h):int(0.82 * h), int(0.36 * w):int(0.64 * w)].reshape(-1, 3).astype(int)
    return ((box[:, 2] > 200) & (box[:, 1] > 150) & (box[:, 0] < 90)).mean() > 0.5


def relaunch(serial, cap):
    """Restart the app until its menu shows (the post-crash start can hang at 100% loading): -> True on the menu."""
    for _ in range(3):
        adb(serial, "shell", "am", "force-stop", PACKAGE)
        adb(serial, "shell", "monkey", "-p", PACKAGE, "-c", "android.intent.category.LAUNCHER", "1")
        for _ in range(30):
            time.sleep(3)
            adb(serial, "shell", "input", "keyevent", "4")  # Back: closes the crash dialog without sending it
            time.sleep(1)
            if on_menu(cap):
                return True
    return False


def tap_battle(serial):
    # the screen size comes from the device: ClashAI's setup switched the instance to 900x2000 (2026-11-30)
    size = adb(serial, "shell", "wm", "size").split()[-1]
    w, h = (int(v) for v in size.split("x")) if "x" in size else SCREEN
    adb(serial, "shell", "input", "tap", str(round(BATTLE[0] * w)), str(round(BATTLE[1] * h)))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bot", required=True)
    ap.add_argument("--serial", default="127.0.0.1:16416")
    ap.add_argument("--matches", type=int, default=5)
    ap.add_argument("--log", default="out/royalebot_loop.log")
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
            bot = subprocess.Popen([sys.executable, "-m", "sim.rb_play", "--bot", args.bot, "--serial", args.serial],
                                   stdout=log, stderr=subprocess.STDOUT, env=env)
            time.sleep(10)  # model load + handshake
            tap_battle(args.serial)
            for _ in range(60):  # tap again while the menu still shows (a fresh MuMu boot ignored a minute of taps)
                time.sleep(3)
                if not on_menu(cap):
                    break
                tap_battle(args.serial)
            # royalebot-play keeps waiting for the next battle after "battle over" while the app crashes and its own
            # restart can hang at 100% loading: the round ends at that line (or when the link closes, or after 8 min).
            start, result = time.time(), "no result"
            while time.time() - start < 8 * 60 and bot.poll() is None:
                time.sleep(3)
                with open(args.log, encoding="utf-8", errors="replace") as f:
                    lines = f.read().split(f"=== match {n} ")[-1].splitlines()
                over = [line for line in lines if line.startswith("battle over")]
                if over:
                    result = over[-1]
                    time.sleep(3)
                    break
            if bot.poll() is None:
                bot.kill()
            print(f"match {n}: {result}", flush=True)


if __name__ == "__main__":
    main()
