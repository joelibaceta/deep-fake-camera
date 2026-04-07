"""Optional runtime dependency detection for tracking backends."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
import os
from pathlib import Path


def import_optional_cv2():
    _prepare_qt_runtime_environment()
    try:
        import cv2  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on optional runtime deps
        raise RuntimeError(
            "OpenCV is required for live tracking. Install with `pip install -e .[cv]`."
        ) from exc
    return cv2


def import_optional_mediapipe():
    try:
        import mediapipe as mp  # type: ignore
    except ImportError as exc:  # pragma: no cover - depends on optional runtime deps
        raise RuntimeError(
            "MediaPipe is required for live tracking. Install with `pip install -e .[cv]`."
        ) from exc
    return mp


@dataclass(slots=True)
class TrackingRuntimeStatus:
    cv2_available: bool
    mediapipe_available: bool
    mediapipe_solutions_available: bool = False
    cv2_cascade_available: bool = False

    @property
    def ready_for_live_tracking(self) -> bool:
        return self.cv2_available and (self.mediapipe_solutions_available or self.cv2_cascade_available)

    @property
    def backend_name(self) -> str:
        if self.mediapipe_solutions_available:
            return "mediapipe-solutions"
        if self.cv2_cascade_available:
            return "opencv-cascade-fallback"
        return "unavailable"

    def notes(self) -> list[str]:
        messages: list[str] = []
        if not self.cv2_available:
            messages.append("opencv-python is not installed")
        if not self.mediapipe_available:
            messages.append("mediapipe is not installed")
        elif self.mediapipe_available and not self.mediapipe_solutions_available:
            messages.append("mediapipe is installed but does not expose the legacy `solutions` API")
        if self.cv2_available and self.cv2_cascade_available and not self.mediapipe_solutions_available:
            messages.append("using OpenCV Haar cascade fallback for live face tracking")
        if not messages:
            messages.append(f"live tracking runtime dependencies look available via {self.backend_name}")
        return messages


def detect_tracking_runtime() -> TrackingRuntimeStatus:
    cv2_available = find_spec("cv2") is not None
    mediapipe_available = find_spec("mediapipe") is not None
    return TrackingRuntimeStatus(
        cv2_available=cv2_available,
        mediapipe_available=mediapipe_available,
        mediapipe_solutions_available=_detect_mediapipe_solutions() if mediapipe_available else False,
        cv2_cascade_available=_detect_cv2_haarcascade() if cv2_available else False,
    )


def _detect_mediapipe_solutions() -> bool:
    try:
        mp = import_optional_mediapipe()
    except RuntimeError:
        return False
    return hasattr(mp, "solutions")


def _detect_cv2_haarcascade() -> bool:
    try:
        cv2 = import_optional_cv2()
    except RuntimeError:
        return False
    cascade_dir = getattr(getattr(cv2, "data", None), "haarcascades", None)
    if not cascade_dir:
        return False
    return Path(cascade_dir, "haarcascade_frontalface_default.xml").exists()


def _prepare_qt_runtime_environment() -> None:
    if not os.name == "posix":
        return
    if os.environ.get("QT_QPA_FONTDIR"):
        return

    font_candidates = (
        "/usr/share/fonts/truetype/dejavu",
        "/usr/share/fonts/dejavu",
        "/usr/share/fonts/truetype/liberation2",
        "/usr/share/fonts/truetype/freefont",
        "/usr/share/fonts",
    )
    for candidate in font_candidates:
        if Path(candidate).exists():
            os.environ["QT_QPA_FONTDIR"] = candidate
            return