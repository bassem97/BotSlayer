"""Step through a video (e.g. an annotated output) frame by frame.

    python -m src.visualization.replay_viewer out/game_annotated.mp4

keys: space pause/play   . next frame   , previous frame   d / a  +/-5 s   q quit
"""
import sys

import cv2

from src.capture.video_reader import VideoReader


def view(path):
    with VideoReader(path) as reader:
        frame, paused = reader.get_frame(), False
        while frame is not None:
            cv2.imshow("replay", frame)
            key = cv2.waitKey(0 if paused else max(1, round(1000 / reader.fps))) & 0xFF
            if key == ord("q"):
                break
            if key == ord(" "):
                paused = not paused
                continue
            if key == ord(","):
                reader.seek(frame=max(0, reader.index - 1))
            elif key == ord("a"):
                reader.seek(t=max(0.0, reader.timestamp - 5))
            elif key == ord("d"):
                reader.seek(t=reader.timestamp + 5)
            elif paused and key != ord("."):
                continue
            frame = reader.get_frame()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    view(sys.argv[1])
