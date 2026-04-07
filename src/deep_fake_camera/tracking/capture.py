"""Frame source abstractions for realtime inputs.

These contracts keep camera/image/video capture separate from tracking so the
pipeline can evolve without coupling optional OpenCV runtime details into the
rest of the application.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator

from deep_fake_camera.core.config import CameraInputConfig
from deep_fake_camera.tracking.runtime import import_optional_cv2


@dataclass(slots=True)
class FrameSample:
    width: int
    height: int
    channels: int
    source: str
    data: object | None = None


@dataclass(slots=True)
class FrameSourceSummary:
    source: str
    target_size: tuple[int, int]
    fps: int
    notes: list[str]


class FrameSource:
    def __init__(self, config: CameraInputConfig) -> None:
        self.config = config

    def describe(self) -> FrameSourceSummary:
        notes = [
            f"configured target fps={self.config.fps}",
            f"configured target size={self.config.width}x{self.config.height}",
        ]
        if self.config.source == "webcam":
            notes.append(f"webcam device index={self.config.camera_index}")
        elif self.config.source == "video" and self.config.path is not None:
            notes.append(f"video path={self.config.path}")
        elif self.config.source == "image" and self.config.path is not None:
            notes.append(f"image path={self.config.path}")
        return FrameSourceSummary(
            source=self.config.source,
            target_size=(self.config.width, self.config.height),
            fps=self.config.fps,
            notes=notes,
        )

    def open(self) -> FrameSample:
        if self.config.source == "image":
            return self._open_image()
        if self.config.source == "video":
            return self._open_video_probe()
        return self._open_webcam_probe()

    def iter_samples(self, max_frames: int | None = None) -> Iterator[FrameSample]:
        if self.config.source == "image":
            yield self._open_image()
            return

        cv2 = import_optional_cv2()
        capture = self._open_capture()
        try:
            emitted = 0
            while True:
                if max_frames is not None and emitted >= max_frames:
                    break
                ok, frame = capture.read()
                if not ok or frame is None:
                    break
                height, width = frame.shape[:2]
                channels = 1 if frame.ndim == 2 else frame.shape[2]
                emitted += 1
                yield FrameSample(width=width, height=height, channels=channels, source=self.config.source, data=frame)
        finally:
            capture.release()

    def _open_image(self) -> FrameSample:
        cv2 = import_optional_cv2()
        if self.config.path is None:
            raise ValueError("CameraInputConfig.path is required for image sources")
        image = cv2.imread(str(self.config.path))
        if image is None:
            raise FileNotFoundError(f"Could not read image source: {self.config.path}")
        height, width = image.shape[:2]
        channels = 1 if image.ndim == 2 else image.shape[2]
        return FrameSample(width=width, height=height, channels=channels, source="image", data=image)

    def _open_video_probe(self) -> FrameSample:
        if self.config.path is None:
            raise ValueError("CameraInputConfig.path is required for video sources")
        capture = self._open_capture()
        ok, frame = capture.read()
        capture.release()
        if not ok or frame is None:
            raise RuntimeError(f"Could not read first frame from video source: {self.config.path}")
        height, width = frame.shape[:2]
        channels = 1 if frame.ndim == 2 else frame.shape[2]
        return FrameSample(width=width, height=height, channels=channels, source="video", data=frame)

    def _open_webcam_probe(self) -> FrameSample:
        capture = self._open_capture()
        ok, frame = capture.read()
        capture.release()
        if not ok or frame is None:
            raise RuntimeError(f"Could not read first frame from webcam device index {self.config.camera_index}")
        height, width = frame.shape[:2]
        channels = 1 if frame.ndim == 2 else frame.shape[2]
        return FrameSample(width=width, height=height, channels=channels, source="webcam", data=frame)

    def _open_capture(self):
        cv2 = import_optional_cv2()
        if self.config.source == "video":
            if self.config.path is None:
                raise ValueError("CameraInputConfig.path is required for video sources")
            capture = cv2.VideoCapture(str(self.config.path))
            if not capture.isOpened():
                raise FileNotFoundError(f"Could not open video source: {self.config.path}")
        else:
            capture = cv2.VideoCapture(self.config.camera_index)
            if not capture.isOpened():
                raise RuntimeError(f"Could not open webcam device index {self.config.camera_index}")
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.width)
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.height)
            capture.set(cv2.CAP_PROP_FPS, self.config.fps)
        return capture