"""Checks for crop_game on a synthetic landscape video. Run: python -m recording.test_crop_game"""
import tempfile
from pathlib import Path

import cv2
import numpy as np

from recording.crop_game import crop_video
from src.capture.video_reader import VideoReader

BOX = (0.0375, 0.0, 0.4625, 1.0)


def test_crop_landscape_to_game():
    """Only the game strip is kept, at 30 fps; the original moves to `keep`; a second run leaves the result alone."""
    with tempfile.TemporaryDirectory() as d:
        videos, keep = Path(d) / "videos", Path(d) / "uncropped"
        videos.mkdir()
        video = videos / "channel_abc.mp4"
        out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 60, (640, 360))
        for _ in range(60):
            f = np.zeros((360, 640, 3), np.uint8)
            f[:, 24:296] = (0, 200, 0)  # the game: x 0.0375-0.4625
            f[40:200, 400:600] = (0, 0, 255)  # facecam
            out.write(f)
        out.release()
        assert crop_video(video, [BOX], keep)
        with VideoReader(video) as r:
            f = r.get_frame()
            assert (round(r.fps), f.shape[:2]) == (30, (360, 272)), (r.fps, f.shape)
            assert f[:, :, 1].mean() > 150 and f[:, :, 2].mean() < 50, "facecam or border left in"
        assert (keep / video.name).exists()
        assert not crop_video(video, [BOX], keep)  # already cropped


def test_rebuild_screen_from_pieces():
    """Arena on the left, card panel moved under the facecam on the right: stacked back into a portrait screen."""
    with tempfile.TemporaryDirectory() as d:
        video = Path(d) / "channel_def.mp4"
        out = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"mp4v"), 30, (640, 360))
        for _ in range(30):
            f = np.zeros((360, 640, 3), np.uint8)
            f[:, :320] = (0, 200, 0)  # arena, with the opponent's name on top
            f[:252, 320:] = (0, 0, 255)  # facecam
            f[252:, 320:] = (200, 0, 0)  # card panel
            out.write(f)
        out.release()
        assert crop_video(video, [(0.0, 0.0, 0.5, 1.0), (0.5, 0.7, 1.0, 1.0)], Path(d) / "uncropped")
        with VideoReader(video) as r:
            f = r.get_frame()
        assert f.shape[:2] == (468, 320), f.shape  # 320x360 arena over the 320x108 panel
        assert f[:340, :, 1].mean() > 150 and f[-90:, :, 0].mean() > 150, "arena on top, panel at the bottom"
        assert f[:, :, 2].mean() < 50, "facecam left in"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print(f"ok  {name}")
