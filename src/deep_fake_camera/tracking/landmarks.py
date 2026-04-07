"""Tracking contracts for face and upper-body landmarks."""

from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from pathlib import Path
from statistics import fmean

from deep_fake_camera.core.config import TrackingConfig
from deep_fake_camera.tracking.runtime import (
    TrackingRuntimeStatus,
    detect_tracking_runtime,
    import_optional_cv2,
    import_optional_mediapipe,
)

@dataclass(slots=True)
class LandmarkPoint:
    x: float
    y: float
    z: float = 0.0
    visibility: float = 1.0


@dataclass(slots=True)
class TrackingSnapshot:
    face_confidence: float
    torso_confidence: float
    dominant_side_light: float
    smoothed: bool
    used_fallback: bool
    face_landmarks: tuple[LandmarkPoint, ...]
    torso_landmarks: tuple[LandmarkPoint, ...]
    notes: list[str]


@dataclass(slots=True)
class TrackerDiagnostics:
    tracker_description: str
    runtime_ready: bool
    notes: list[str]


@dataclass(slots=True)
class TrackerState:
    last_snapshot: TrackingSnapshot | None = None
    face_mesh: object | None = None
    pose_tracker: object | None = None
    face_detector: object | None = None
    eye_detector: object | None = None


class LandmarkTracker:
    def __init__(
        self,
        config: TrackingConfig,
        runtime: TrackingRuntimeStatus | None = None,
    ) -> None:
        self.config = config
        self.runtime = runtime or detect_tracking_runtime()
        self.state = TrackerState()

    def describe(self) -> str:
        return (
            "landmark tracker configured for "
            f"{self.config.focus_region} with min_confidence={self.config.min_confidence}"
        )

    def diagnostics(self) -> TrackerDiagnostics:
        notes = self.runtime.notes()
        notes.append(f"smoothing factor={self.config.smoothing}")
        notes.append(f"minimum confidence={self.config.min_confidence}")
        return TrackerDiagnostics(
            tracker_description=self.describe(),
            runtime_ready=self.runtime.ready_for_live_tracking,
            notes=notes,
        )

    def process_frame(self, frame: object) -> TrackingSnapshot:
        if not self.runtime.ready_for_live_tracking:
            snapshot = self.dry_run()
            snapshot.notes.append(
                "live frame processing unavailable because optional runtime dependencies are missing"
            )
            return snapshot

        cv2 = import_optional_cv2()
        if self.runtime.mediapipe_solutions_available:
            mp = import_optional_mediapipe()
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_mesh, pose_tracker = self._ensure_backends(mp)

            face_result = face_mesh.process(rgb_frame)
            pose_result = pose_tracker.process(rgb_frame)

            face_landmarks = self._extract_face_landmarks(face_result)
            torso_landmarks = self._extract_torso_landmarks(pose_result)
            face_confidence = 0.0 if not face_landmarks else self._mean_visibility(face_landmarks)
            torso_confidence = 0.0 if not torso_landmarks else self._mean_visibility(torso_landmarks)
            left_luma, right_luma = self._estimate_face_luma(frame)
            snapshot = self.process_measurement(
                face_landmarks=face_landmarks,
                torso_landmarks=torso_landmarks,
                face_confidence=face_confidence,
                torso_confidence=torso_confidence,
                left_luma=left_luma,
                right_luma=right_luma,
            )
            snapshot.notes.append("live frame processed with MediaPipe solutions backend")
            return snapshot

        snapshot = self._process_frame_with_cv2_fallback(frame)
        snapshot.notes.append("live frame processed with OpenCV Haar cascade fallback backend")
        return snapshot

    def process_measurement(
        self,
        *,
        face_landmarks: tuple[LandmarkPoint, ...],
        torso_landmarks: tuple[LandmarkPoint, ...],
        face_confidence: float,
        torso_confidence: float,
        left_luma: float | None = None,
        right_luma: float | None = None,
    ) -> TrackingSnapshot:
        notes: list[str] = []
        used_fallback = False

        if not self.runtime.ready_for_live_tracking:
            notes.extend(self.runtime.notes())

        previous = self.state.last_snapshot
        if face_confidence < self.config.min_confidence and previous is not None:
            face_landmarks = previous.face_landmarks
            used_fallback = True
            notes.append("reused previous face landmarks because confidence dropped below threshold")

        if torso_confidence < self.config.min_confidence and previous is not None:
            torso_landmarks = previous.torso_landmarks
            used_fallback = True
            notes.append("reused previous torso landmarks because confidence dropped below threshold")

        smoothed_face = self._smooth_landmarks(face_landmarks, previous.face_landmarks if previous else None)
        smoothed_torso = self._smooth_landmarks(
            torso_landmarks,
            previous.torso_landmarks if previous else None,
        )

        side_light = self._estimate_split_face_light(left_luma=left_luma, right_luma=right_luma)
        snapshot = TrackingSnapshot(
            face_confidence=face_confidence,
            torso_confidence=torso_confidence,
            dominant_side_light=side_light,
            smoothed=previous is not None,
            used_fallback=used_fallback,
            face_landmarks=smoothed_face,
            torso_landmarks=smoothed_torso,
            notes=notes,
        )
        self.state.last_snapshot = snapshot
        return snapshot

    def dry_run(self) -> TrackingSnapshot:
        return self.process_measurement(
            face_confidence=0.92,
            torso_confidence=0.87,
            face_landmarks=(
                LandmarkPoint(0.40, 0.28),
                LandmarkPoint(0.60, 0.28),
                LandmarkPoint(0.50, 0.44),
                LandmarkPoint(0.43, 0.60),
                LandmarkPoint(0.57, 0.60),
                LandmarkPoint(0.50, 0.78),
                LandmarkPoint(0.40, 0.26),
                LandmarkPoint(0.40, 0.30),
                LandmarkPoint(0.60, 0.26),
                LandmarkPoint(0.60, 0.30),
                LandmarkPoint(0.50, 0.57),
                LandmarkPoint(0.50, 0.64),
            ),
            torso_landmarks=(
                LandmarkPoint(0.35, 0.74),
                LandmarkPoint(0.65, 0.74),
                LandmarkPoint(0.50, 0.92),
            ),
            left_luma=0.72,
            right_luma=0.37,
        )

    def _smooth_landmarks(
        self,
        current: tuple[LandmarkPoint, ...],
        previous: tuple[LandmarkPoint, ...] | None,
    ) -> tuple[LandmarkPoint, ...]:
        if previous is None or len(previous) != len(current):
            return current

        alpha = self.config.smoothing
        keep = 1.0 - alpha
        smoothed = []
        for current_point, previous_point in zip(current, previous, strict=True):
            smoothed.append(
                LandmarkPoint(
                    x=(previous_point.x * alpha) + (current_point.x * keep),
                    y=(previous_point.y * alpha) + (current_point.y * keep),
                    z=(previous_point.z * alpha) + (current_point.z * keep),
                    visibility=(previous_point.visibility * alpha)  
                    + (current_point.visibility * keep),
                )
            )
        return tuple(smoothed)

    def _estimate_split_face_light(
        self,
        *,
        left_luma: float | None,
        right_luma: float | None,
    ) -> float:
        if left_luma is None or right_luma is None:
            if self.state.last_snapshot is not None:
                return self.state.last_snapshot.dominant_side_light
            return 0.0
        mean_luma = fmean([left_luma, right_luma])
        if mean_luma <= 0:
            return 0.0
        return (right_luma - left_luma) / mean_luma

    def _ensure_backends(self, mp):
        if self.state.face_mesh is None:
            self.state.face_mesh = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=False,
                max_num_faces=1,
                refine_landmarks=True,
                min_detection_confidence=self.config.min_confidence,
                min_tracking_confidence=self.config.min_confidence,
            )
        if self.state.pose_tracker is None:
            self.state.pose_tracker = mp.solutions.pose.Pose(
                static_image_mode=False,
                model_complexity=1,
                min_detection_confidence=self.config.min_confidence,
                min_tracking_confidence=self.config.min_confidence,
            )
        return self.state.face_mesh, self.state.pose_tracker

    def _ensure_face_detector(self):
        if self.state.face_detector is None:
            cv2 = import_optional_cv2()
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            detector = cv2.CascadeClassifier(str(cascade_path))
            if detector.empty():
                raise RuntimeError(f"Could not load Haar cascade from {cascade_path}")
            self.state.face_detector = detector
        return self.state.face_detector

    def _ensure_eye_detector(self):
        if self.state.eye_detector is None:
            cv2 = import_optional_cv2()
            cascade_path = Path(cv2.data.haarcascades) / "haarcascade_eye.xml"
            if not cascade_path.exists():
                return None
            detector = cv2.CascadeClassifier(str(cascade_path))
            if detector.empty():
                return None
            self.state.eye_detector = detector
        return self.state.eye_detector

    def _process_frame_with_cv2_fallback(self, frame: object) -> TrackingSnapshot:
        cv2 = import_optional_cv2()
        detector = self._ensure_face_detector()
        grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        detections = detector.detectMultiScale(grayscale, scaleFactor=1.1, minNeighbors=5, minSize=(80, 80))
        left_luma, right_luma = self._estimate_face_luma(frame)
        if len(detections) == 0:
            snapshot = self.process_measurement(
                face_landmarks=(),
                torso_landmarks=(),
                face_confidence=0.0,
                torso_confidence=0.0,
                left_luma=left_luma,
                right_luma=right_luma,
            )
            snapshot.notes.append("no face detected by OpenCV fallback; reused previous landmarks if available")
            return snapshot

        x, y, w, h = max(detections, key=lambda rect: rect[2] * rect[3])
        frame_height, frame_width = grayscale.shape[:2]
        face_landmarks, fallback_notes, face_confidence = self._face_bbox_to_landmarks(
            grayscale,
            x,
            y,
            w,
            h,
            frame_width,
            frame_height,
        )
        torso_landmarks = self._torso_from_face_bbox(x, y, w, h, frame_width, frame_height)
        snapshot = self.process_measurement(
            face_landmarks=face_landmarks,
            torso_landmarks=torso_landmarks,
            face_confidence=face_confidence,
            torso_confidence=0.55,
            left_luma=left_luma,
            right_luma=right_luma,
        )
        snapshot.notes.extend(fallback_notes)
        snapshot.notes.append("approximate landmarks were inferred from the detected face bounding box")
        return snapshot

    def _face_bbox_to_landmarks(
        self,
        grayscale: object,
        x: int,
        y: int,
        w: int,
        h: int,
        frame_width: int,
        frame_height: int,
    ) -> tuple[tuple[LandmarkPoint, ...], list[str], float]:
        notes: list[str] = []
        eye_features, eye_detected = self._detect_eye_features(grayscale, x, y, w, h)
        mouth_features, mouth_strength = self._estimate_mouth_region(
            grayscale,
            x,
            y,
            w,
            h,
        )

        if eye_detected:
            notes.append("fallback eye pair detected from Haar cascade")
            left_eye_px = eye_features["left_center"]
            right_eye_px = eye_features["right_center"]
        else:
            left_eye_px = (x + (w * 0.32), y + (h * 0.38))
            right_eye_px = (x + (w * 0.68), y + (h * 0.38))
            notes.append("fallback eye detector missed; using canonical eye anchors inside the face box")

        left_eye_upper_px = eye_features["left_upper"]
        left_eye_lower_px = eye_features["left_lower"]
        right_eye_upper_px = eye_features["right_upper"]
        right_eye_lower_px = eye_features["right_lower"]
        mouth_left_px = mouth_features["left_corner"]
        mouth_right_px = mouth_features["right_corner"]
        mouth_center_px = mouth_features["center"]
        mouth_upper_px = mouth_features["upper_lip"]
        mouth_lower_px = mouth_features["lower_lip"]

        nose_x = (left_eye_px[0] + right_eye_px[0]) / 2.0
        nose_y = ((left_eye_px[1] + right_eye_px[1]) / 2.0) + (h * 0.18)
        mouth_center_x = (mouth_left_px[0] + mouth_right_px[0]) / 2.0
        nose_x += (mouth_center_x - nose_x) * 0.18
        nose_y = min(y + (h * 0.72), max(y + (h * 0.48), nose_y))
        chin_y = min(y + (h * 0.96), mouth_center_px[1] + max(h * 0.10, mouth_strength * h * 0.16))

        left_eye = LandmarkPoint(left_eye_px[0] / frame_width, left_eye_px[1] / frame_height, visibility=0.74)
        right_eye = LandmarkPoint(right_eye_px[0] / frame_width, right_eye_px[1] / frame_height, visibility=0.74)
        nose = LandmarkPoint(nose_x / frame_width, nose_y / frame_height, visibility=0.68)
        mouth_left = LandmarkPoint(mouth_left_px[0] / frame_width, mouth_left_px[1] / frame_height, visibility=0.70)
        mouth_right = LandmarkPoint(mouth_right_px[0] / frame_width, mouth_right_px[1] / frame_height, visibility=0.70)
        chin = LandmarkPoint(mouth_center_x / frame_width, chin_y / frame_height, visibility=0.62)
        left_eye_upper = LandmarkPoint(left_eye_upper_px[0] / frame_width, left_eye_upper_px[1] / frame_height, visibility=0.70)
        left_eye_lower = LandmarkPoint(left_eye_lower_px[0] / frame_width, left_eye_lower_px[1] / frame_height, visibility=0.70)
        right_eye_upper = LandmarkPoint(right_eye_upper_px[0] / frame_width, right_eye_upper_px[1] / frame_height, visibility=0.70)
        right_eye_lower = LandmarkPoint(right_eye_lower_px[0] / frame_width, right_eye_lower_px[1] / frame_height, visibility=0.70)
        mouth_upper = LandmarkPoint(mouth_upper_px[0] / frame_width, mouth_upper_px[1] / frame_height, visibility=0.70)
        mouth_lower = LandmarkPoint(mouth_lower_px[0] / frame_width, mouth_lower_px[1] / frame_height, visibility=0.70)

        confidence = 0.58 + (0.10 if eye_detected else 0.0) + min(0.10, mouth_strength * 0.16)
        confidence = max(0.45, min(0.82, confidence))
        notes.append(f"fallback mouth activity strength={mouth_strength:.2f}")
        return (
            left_eye,
            right_eye,
            nose,
            mouth_left,
            mouth_right,
            chin,
            left_eye_upper,
            left_eye_lower,
            right_eye_upper,
            right_eye_lower,
            mouth_upper,
            mouth_lower,
        ), notes, confidence

    def _detect_eye_features(
        self,
        grayscale: object,
        x: int,
        y: int,
        w: int,
        h: int,
    ) -> tuple[dict[str, tuple[float, float]], bool]:
        detector = self._ensure_eye_detector()
        default_height = max(3.0, h * 0.04)
        default_features = {
            "left_center": (x + (w * 0.32), y + (h * 0.38)),
            "right_center": (x + (w * 0.68), y + (h * 0.38)),
            "left_upper": (x + (w * 0.32), y + (h * 0.38) - default_height),
            "left_lower": (x + (w * 0.32), y + (h * 0.38) + default_height),
            "right_upper": (x + (w * 0.68), y + (h * 0.38) - default_height),
            "right_lower": (x + (w * 0.68), y + (h * 0.38) + default_height),
        }
        if detector is None:
            return default_features, False

        upper_face = grayscale[y : y + max(1, int(h * 0.55)), x : x + w]
        min_size = max(14, int(min(w, h) * 0.10))
        detections = detector.detectMultiScale(
            upper_face,
            scaleFactor=1.05,
            minNeighbors=5,
            minSize=(min_size, min_size),
        )
        if len(detections) < 2:
            return default_features, False

        ranked = sorted(detections, key=lambda rect: rect[2] * rect[3], reverse=True)
        left_rect, right_rect = sorted(ranked[:2], key=lambda rect: rect[0])
        left_eye_x = x + left_rect[0] + (left_rect[2] / 2.0)
        left_eye_y = y + left_rect[1] + (left_rect[3] / 2.0)
        right_eye_x = x + right_rect[0] + (right_rect[2] / 2.0)
        right_eye_y = y + right_rect[1] + (right_rect[3] / 2.0)
        left_height = max(2.0, left_rect[3] * 0.34)
        right_height = max(2.0, right_rect[3] * 0.34)
        return {
            "left_center": (left_eye_x, left_eye_y),
            "right_center": (right_eye_x, right_eye_y),
            "left_upper": (left_eye_x, left_eye_y - left_height),
            "left_lower": (left_eye_x, left_eye_y + left_height),
            "right_upper": (right_eye_x, right_eye_y - right_height),
            "right_lower": (right_eye_x, right_eye_y + right_height),
        }, True

    def _estimate_mouth_region(
        self,
        grayscale: object,
        x: int,
        y: int,
        w: int,
        h: int,
    ) -> tuple[dict[str, tuple[float, float]], float]:
        np = __import__("numpy")

        top = y + int(h * 0.56)
        bottom = y + max(int(h * 0.76), int(h * 0.92))
        left = x + int(w * 0.18)
        right = x + int(w * 0.82)
        mouth_roi = grayscale[top:bottom, left:right]
        if getattr(mouth_roi, "size", 0) == 0:
            center_y = y + (h * 0.76)
            center_x = x + (w * 0.50)
            mouth_height = h * 0.07
            return {
                "left_corner": (x + (w * 0.38), center_y),
                "right_corner": (x + (w * 0.62), center_y),
                "center": (center_x, center_y),
                "upper_lip": (center_x, center_y - mouth_height),
                "lower_lip": (center_x, center_y + mouth_height),
            }, 0.2

        darkness = 255.0 - mouth_roi.astype(np.float32)
        column_weights = darkness.mean(axis=0) + 1e-3
        row_weights = darkness.mean(axis=1) + 1e-3
        x_axis = np.arange(column_weights.shape[0], dtype=np.float32)
        y_axis = np.arange(row_weights.shape[0], dtype=np.float32)

        center_x = float((x_axis * column_weights).sum() / column_weights.sum())
        center_y = float((y_axis * row_weights).sum() / row_weights.sum())
        variance = float((((x_axis - center_x) ** 2) * column_weights).sum() / column_weights.sum())
        spread = max(2.0, sqrt(max(variance, 1.0)))
        width_px = max(w * 0.16, min(w * 0.34, spread * 2.8))
        strength = float(np.clip(darkness.max() / 255.0, 0.1, 1.0))
        openness = max(h * 0.03, min(h * 0.16, (strength * h * 0.12) + (darkness.std() / 255.0) * h * 0.04))

        mouth_center_x = left + center_x
        mouth_center_y = top + center_y + ((strength - 0.5) * h * 0.04)
        mouth_left = (mouth_center_x - (width_px / 2.0), mouth_center_y)
        mouth_right = (mouth_center_x + (width_px / 2.0), mouth_center_y)
        return {
            "left_corner": mouth_left,
            "right_corner": mouth_right,
            "center": (mouth_center_x, mouth_center_y),
            "upper_lip": (mouth_center_x, mouth_center_y - (openness / 2.0)),
            "lower_lip": (mouth_center_x, mouth_center_y + (openness / 2.0)),
        }, strength

    def _torso_from_face_bbox(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        frame_width: int,
        frame_height: int,
    ) -> tuple[LandmarkPoint, ...]:
        shoulder_y = min(frame_height - 1, y + int(h * 1.65))
        hip_y = min(frame_height - 1, y + int(h * 2.55))
        left_shoulder = LandmarkPoint(max(0, x - int(w * 0.15)) / frame_width, shoulder_y / frame_height, visibility=0.65)
        right_shoulder = LandmarkPoint(min(frame_width - 1, x + int(w * 1.15)) / frame_width, shoulder_y / frame_height, visibility=0.65)
        left_hip = LandmarkPoint(max(0, x + int(w * 0.10)) / frame_width, hip_y / frame_height, visibility=0.45)
        right_hip = LandmarkPoint(min(frame_width - 1, x + int(w * 0.90)) / frame_width, hip_y / frame_height, visibility=0.45)
        return (left_shoulder, right_shoulder, left_hip, right_hip)

    def _extract_face_landmarks(self, face_result) -> tuple[LandmarkPoint, ...]:
        if not getattr(face_result, "multi_face_landmarks", None):
            return ()
        face_landmarks = face_result.multi_face_landmarks[0].landmark
        selected_indices = (33, 263, 1, 61, 291, 199, 159, 145, 386, 374, 13, 14)
        return tuple(
            LandmarkPoint(
                x=face_landmarks[index].x,
                y=face_landmarks[index].y,
                z=face_landmarks[index].z,
                visibility=1.0,
            )
            for index in selected_indices
        )

    def _extract_torso_landmarks(self, pose_result) -> tuple[LandmarkPoint, ...]:
        pose_landmarks = getattr(pose_result, "pose_landmarks", None)
        if pose_landmarks is None:
            return ()
        landmarks = pose_landmarks.landmark
        selected_indices = (11, 12, 23, 24)
        return tuple(
            LandmarkPoint(
                x=landmarks[index].x,
                y=landmarks[index].y,
                z=landmarks[index].z,
                visibility=getattr(landmarks[index], "visibility", 1.0),
            )
            for index in selected_indices
        )

    def _estimate_face_luma(self, frame: object) -> tuple[float, float]:
        cv2 = import_optional_cv2()
        grayscale = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        height, width = grayscale.shape[:2]
        left_region = grayscale[:, : width // 2]
        right_region = grayscale[:, width // 2 :]
        left_luma = float(left_region.mean()) / 255.0 if left_region.size else 0.0
        right_luma = float(right_region.mean()) / 255.0 if right_region.size else 0.0
        return left_luma, right_luma

    def _mean_visibility(self, points: tuple[LandmarkPoint, ...]) -> float:
        return fmean(point.visibility for point in points)
