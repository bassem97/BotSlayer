"""Frame-by-frame access to a gameplay recording, with timestamps and optional resizing."""
import cv2


class VideoReader:
    def __init__(self, path, width=None):
        self.path = str(path)
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"cannot open video: {path}")
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_count = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.frame_count / self.fps
        self.width = width  # resize target width (aspect kept); None = native size
        self.index = -1  # index of the last frame returned
        self.timestamp = 0.0  # seconds, of the last frame returned

    def seek(self, t=None, frame=None):
        """Position so the next get_frame() returns the frame at time `t` (s) or index `frame`."""
        idx = frame if frame is not None else round(t * self.fps)
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        self.index = idx - 1

    def get_frame(self):
        ok, frame = self.cap.read()
        if not ok:
            return None
        self._advance()
        return self._resize(frame)

    def frames(self, step=1):
        """Yield (frame, timestamp) for every `step`-th frame. Skipped frames are grabbed, not decoded to BGR."""
        while (frame := self.get_frame()) is not None:
            yield frame, self.timestamp
            for _ in range(step - 1):
                if not self.cap.grab():
                    return
                self._advance()

    def count(self, step=1):
        """How many frames frames(step) yields."""
        return len(range(0, self.frame_count, step))

    def _advance(self):
        self.index += 1
        # Phone screen recordings are often variable frame rate: trust the container timestamp when there is one.
        ms = self.cap.get(cv2.CAP_PROP_POS_MSEC)
        self.timestamp = ms / 1000 if ms > 0 else self.index / self.fps

    def _resize(self, frame):
        if not self.width or frame.shape[1] == self.width:
            return frame
        h = round(frame.shape[0] * self.width / frame.shape[1])
        return cv2.resize(frame, (self.width, h), interpolation=cv2.INTER_AREA)

    def release(self):
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
