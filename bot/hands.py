"""Taps on the emulator through adb: a card, then a spot in the arena (tap-tap placement)."""
import subprocess
import time

from bot.brain import COLS, ROWS
from src.vision.ui_regions import ArenaCalibration

ADB = "C:/Users/basse/Desktop/swipesnap/platform-tools/adb.exe"


class AdbShell:
    """One long-lived `adb shell`: a tap is a line on its stdin instead of a new adb process per tap.
    ponytail: `input tap` still starts Android's input tool (~0.2 s a tap); sendevent if that proves too slow."""

    def __init__(self, device, adb=ADB):
        self.proc = subprocess.Popen([adb, "-s", device, "shell"], stdin=subprocess.PIPE, text=True)
        self.device, self.adb = device, adb

    def foreground(self):
        """The package of the app in front (`dumpsys activity`'s first topResumedActivity), or None if unreadable."""
        out = subprocess.run([self.adb, "-s", self.device, "shell", "dumpsys", "activity", "activities"],
                             capture_output=True, encoding="utf-8", errors="replace", timeout=15).stdout
        for line in (out or "").splitlines():  # utf-8: Windows' cp1252 fails on dumpsys bytes, leaving stdout None
            if "topResumedActivity=" in line and " u0 " in line:
                return line.split(" u0 ", 1)[1].split("/", 1)[0]
        return None

    def launch(self, package):
        """Bring an app to the front (its launcher activity), as tapping its icon would."""
        self.run(f"monkey -p {package} -c android.intent.category.LAUNCHER 1")

    def run(self, cmd):
        if self.proc.poll() is not None:
            raise ConnectionError("adb shell ended: is the emulator still running?")
        try:
            self.proc.stdin.write(cmd + "\n")
            self.proc.stdin.flush()
        except OSError as e:
            raise ConnectionError(f"adb shell ended: {e}") from e


def connect(device, adb=ADB):
    """`adb connect` for a network device (MuMu's 127.0.0.1:16384, BlueStacks' 127.0.0.1:5555: dropped when the
    emulator restarts). Harmless when already connected. A USB or Android Studio device (no ':') needs none."""
    if ":" not in device:
        return
    out = subprocess.run([adb, "connect", device], capture_output=True, text=True).stdout
    if "connected" not in out:  # "connected to" / "already connected to"; failures say "cannot connect"
        raise ConnectionError(f"adb could not reach {device}: {out.strip()} (is BlueStacks open with ADB on?)")


def parse_size(text):
    """`wm size` output -> (width, height); an override size wins over the physical one."""
    sizes = dict(line.split(": ", 1) for line in text.strip().splitlines() if ": " in line)
    w, h = (sizes.get("Override size") or sizes["Physical size"]).strip().split("x")
    return int(w), int(h)


def screen_size(device, adb=ADB):
    out = subprocess.run([adb, "-s", device, "shell", "wm", "size"], capture_output=True, text=True, check=True).stdout
    return parse_size(out)


class Hands:
    def __init__(self, shell, cfg, size):
        self.shell, self.size = shell, size
        self.hand = cfg["ui"]["friendly"]["hand"]
        self.arena = ArenaCalibration(cfg["arena"])

    def card_norm(self, slot):
        x1, y1, x2, y2 = self.hand[slot]
        return (x1 + x2) / 2, (y1 + y2) / 2

    def tile_norm(self, tile):
        return self.arena.to_frame((tile[0] + 0.5) / COLS, (tile[1] + 0.5) / ROWS)

    def _pixels(self, point):
        return round(point[0] * self.size[0]), round(point[1] * self.size[1])

    def card_point(self, slot):
        return self._pixels(self.card_norm(slot))

    def tile_point(self, tile):
        return self._pixels(self.tile_norm(tile))

    def tap(self, x, y):
        self.shell.run(f"input tap {x} {y}")

    def play(self, play):
        self.tap(*self.card_point(play.slot))
        time.sleep(0.08)  # the game selects the card before the second tap places it
        self.tap(*self.tile_point(play.tile))

    def press(self, point):
        """Tap a frame-normalized point: a recognised button's centre."""
        self.tap(*self._pixels(point))
