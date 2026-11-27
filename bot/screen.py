"""Live frames from the game window: Win32 PrintWindow through ctypes (no extra package, ~15 ms a frame).

    python -m bot.screen      # self-check: 30 frames, frame rate, saves out/bot_screen.png

By default the MuMu Player instance "BotSlayer" (1440x2560, since 2026-11-27; the Android Studio emulator crashes the
game on start): its "MuMuNxDevice" child draws exactly the phone screen. BlueStacks still works: WindowCapture(*BLUESTACKS)
captures its "HD-Player" child. The window may sit behind other windows but not be minimised (a minimised window draws nothing).
"""
import ctypes
import time
from ctypes import wintypes
from pathlib import Path

import cv2
import numpy as np

user32, gdi32 = ctypes.windll.user32, ctypes.windll.gdi32
# Real pixels on every monitor. System-wide awareness is not enough: on a monitor scaled differently (150% beside a
# 100% one) the window reports its scaled size and PrintWindow fills that with the top-left of the real-size picture.
if not user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4)):  # PER_MONITOR_AWARE_V2 (Windows 10 1703+)
    user32.SetProcessDPIAware()
PW_CLIENT_FULL = 3  # PW_CLIENTONLY | PW_RENDERFULLCONTENT: includes GPU-drawn content


class _BitmapInfo(ctypes.Structure):
    _fields_ = [("biSize", ctypes.c_uint32), ("biWidth", ctypes.c_int32), ("biHeight", ctypes.c_int32),
                ("biPlanes", ctypes.c_uint16), ("biBitCount", ctypes.c_uint16), ("biCompression", ctypes.c_uint32),
                ("biSizeImage", ctypes.c_uint32), ("biXPelsPerMeter", ctypes.c_int32),
                ("biYPelsPerMeter", ctypes.c_int32), ("biClrUsed", ctypes.c_uint32), ("biClrImportant", ctypes.c_uint32)]


MUMU = ("BotSlayer", "MuMuNxDevice")  # MuMuManager rename -v 0 -n BotSlayer
BLUESTACKS = ("BlueStacks App Player", "HD-Player")
MIN_WIDTH = 540  # the eyes read a 540-wide frame: a smaller window would be upscaled, blurring digits and troops


class WindowCapture:
    def __init__(self, title=MUMU[0], child=MUMU[1]):
        self.main = user32.FindWindowW(None, title)
        self.hwnd = self.main and (user32.FindWindowExW(self.main, None, None, child) if child else self.main)
        if not self.hwnd:
            raise RuntimeError(f"no window '{title}'{f' with {child!r} inside' if child else ''}: is the emulator open?")
        self.fit()

    def fit(self):
        """A window shrunk below MIN_WIDTH (the Android Studio emulator opened at 411 px on 2560x1440): grow it until
        the game is MIN_WIDTH wide. Emulators keep the phone's shape themselves; the extra height is a 9:16 guess."""
        rect, win = wintypes.RECT(), wintypes.RECT()
        user32.GetClientRect(self.hwnd, ctypes.byref(rect))
        grow = MIN_WIDTH + 20 - rect.right
        if grow <= 20:
            return
        user32.GetWindowRect(self.main, ctypes.byref(win))
        user32.SetWindowPos(self.main, 0, win.left, 0, win.right - win.left + grow,
                            win.bottom - win.top + round(grow * 16 / 9), 0x0004)  # SWP_NOZORDER; top of the screen
        time.sleep(1)  # the emulator redraws at the new size

    def grab(self):
        """BGR frame of the game, or None when the window is minimised. ConnectionError once the window is gone
        (the emulator closed or restarting: its new window is a different one)."""
        if not user32.IsWindow(self.hwnd):
            raise ConnectionError("the game window closed")
        rect = wintypes.RECT()
        if user32.IsIconic(self.main) or not user32.GetClientRect(self.hwnd, ctypes.byref(rect)):
            return None
        w, h = rect.right, rect.bottom
        if w <= 0 or h <= 0:
            return None
        hdc = user32.GetDC(self.hwnd)
        mdc, bmp = gdi32.CreateCompatibleDC(hdc), gdi32.CreateCompatibleBitmap(hdc, w, h)
        try:
            gdi32.SelectObject(mdc, bmp)
            if not user32.PrintWindow(self.hwnd, mdc, PW_CLIENT_FULL):
                return None
            info = _BitmapInfo(ctypes.sizeof(_BitmapInfo), w, -h, 1, 32, 0, 0, 0, 0, 0, 0)  # top-down rows
            buf = ctypes.create_string_buffer(w * h * 4)
            gdi32.GetDIBits(mdc, bmp, 0, h, buf, ctypes.byref(info), 0)
            return np.frombuffer(buf, np.uint8).reshape(h, w, 4)[:, :, :3].copy()
        finally:
            gdi32.DeleteObject(bmp)
            gdi32.DeleteDC(mdc)
            user32.ReleaseDC(self.hwnd, hdc)


if __name__ == "__main__":
    cap = WindowCapture()
    start = time.time()
    frames = [cap.grab() for _ in range(30)]
    fps = 30 / (time.time() - start)
    assert all(f is not None for f in frames), "window minimised?"
    assert frames[-1].std() > 5, "blank frames: is the game on screen?"
    Path("out").mkdir(exist_ok=True)
    cv2.imwrite("out/bot_screen.png", frames[-1])
    print(f"{frames[-1].shape[1]}x{frames[-1].shape[0]} at {fps:.0f} fps -> out/bot_screen.png")
