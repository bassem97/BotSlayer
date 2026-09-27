"""ByteTrack (Roboflow `trackers`): gives every detection a persistent track id across frames."""
from trackers import ByteTrackTracker


class ByteTrackWrapper:
    def __init__(self, fps, lost_seconds=1.0, min_conf=0.5):
        self.tracker = ByteTrackTracker(
            lost_track_buffer=max(1, round(30 * lost_seconds)),  # counted in 30 FPS frames
            frame_rate=fps,
            track_activation_threshold=min_conf,
            high_conf_det_threshold=min_conf,
        )

    def update(self, detections, t):
        """sv.Detections at time t (s) -> only the detections that belong to a confirmed track, .tracker_id set."""
        tracked = self.tracker.update(detections, timestamp=t)  # timestamps keep VFR recordings honest
        return tracked[tracked.tracker_id >= 0] if len(tracked) else tracked
