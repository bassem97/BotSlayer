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
BATTLE = (0.50, 0.776)  # the menu's Battle button, frame-relative (measured on the 734x1305 MuMu window)
SCREEN = (1440, 2560)


def adb(serial, *args, timeout=60):
    return subprocess.run([ADB, "-s", serial, *args], capture_output=True, encoding="utf-8", errors="replace",
                          timeout=timeout).stdout


def relaunch(serial):
    adb(serial, "shell", "am", "force-stop", PACKAGE)
    adb(serial, "shell", "monkey", "-p", PACKAGE, "-c", "android.intent.category.LAUNCHER", "1")
    time.sleep(30)  # loading; the crash dialog shows on the menu
    adb(serial, "shell", "input", "keyevent", "4")  # Back: close the crash dialog without sending it
    time.sleep(3)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--bot", required=True)
    ap.add_argument("--serial", default="127.0.0.1:16416")
    ap.add_argument("--matches", type=int, default=5)
    ap.add_argument("--log", default="out/royalebot_loop.log")
    args = ap.parse_args()
    env = dict(os.environ, ANDROID_HOME=os.environ.get("ANDROID_HOME", r"C:\Users\basse\AppData\Local\Android\Sdk"),
               PYTHONUNBUFFERED="1")
    WindowCapture("NullsRoyale")  # fails early if the emulator window isn't open
    with open(args.log, "a", encoding="utf-8") as log:
        for n in range(1, args.matches + 1):
            relaunch(args.serial)
            log.write(f"\n=== match {n} {time.strftime('%H:%M:%S')}\n")
            log.flush()
            bot = subprocess.Popen([sys.executable, "-m", "sim.rb_play", "--bot", args.bot, "--serial", args.serial],
                                   stdout=log, stderr=subprocess.STDOUT, env=env)
            time.sleep(8)  # model load + handshake
            adb(args.serial, "shell", "input", "tap", str(round(BATTLE[0] * SCREEN[0])), str(round(BATTLE[1] * SCREEN[1])))
            try:
                bot.wait(timeout=8 * 60)  # matchmaking + 3 min + overtime; the link closes when the app crashes
            except subprocess.TimeoutExpired:
                bot.kill()
            print(f"match {n} done", flush=True)


if __name__ == "__main__":
    main()
