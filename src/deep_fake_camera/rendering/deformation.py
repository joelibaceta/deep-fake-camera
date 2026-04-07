"""Deterministic deformation planning for the phase 2 renderer."""

from __future__ import annotations

from dataclasses import dataclass
from math import atan2, degrees

from deep_fake_camera.rendering.avatar_rig import AnchorPoint, AvatarRig
from deep_fake_camera.tracking.landmarks import LandmarkPoint, TrackingSnapshot


@dataclass(slots=True)
class DeformationProfile:
    eye_warp: str = "bezier-mesh"
    eyebrow_warp: str = "anchor-curve"
    mouth_warp: str = "mesh-plus-mask"
    torso_motion: str = "affine-tilt"


@dataclass(slots=True)
class DeformationControls:
    head_tilt_degrees: float
    shoulder_tilt_degrees: float
    face_scale: float
    left_eye_open_scale: float
    right_eye_open_scale: float
    mouth_width_scale: float
    mouth_open_scale: float
    mouth_smile_scale: float
    mouth_center_offset_y: float
    face_center_offset_x: float
    face_center_offset_y: float
    notes: list[str]


def default_profile() -> DeformationProfile:
    return DeformationProfile()


class DeterministicDeformer:
    def __init__(self, profile: DeformationProfile | None = None) -> None:
        self.profile = profile or default_profile()

    def plan(self, snapshot: TrackingSnapshot, rig: AvatarRig) -> DeformationControls:
        left_eye = self._point(snapshot.face_landmarks, 0)
        right_eye = self._point(snapshot.face_landmarks, 1)
        nose = self._point(snapshot.face_landmarks, 2)
        mouth_left = self._point(snapshot.face_landmarks, 3)
        mouth_right = self._point(snapshot.face_landmarks, 4)
        chin = self._point(snapshot.face_landmarks, 5)
        left_eye_upper = self._point(snapshot.face_landmarks, 6)
        left_eye_lower = self._point(snapshot.face_landmarks, 7)
        right_eye_upper = self._point(snapshot.face_landmarks, 8)
        right_eye_lower = self._point(snapshot.face_landmarks, 9)
        mouth_upper = self._point(snapshot.face_landmarks, 10)
        mouth_lower = self._point(snapshot.face_landmarks, 11)
        left_shoulder = self._point(snapshot.torso_landmarks, 0)
        right_shoulder = self._point(snapshot.torso_landmarks, 1)

        rig_left_eye = rig.get_anchor("eyes", "left")
        rig_right_eye = rig.get_anchor("eyes", "right")
        rig_nose = rig.get_anchor("nose", "center")
        rig_mouth_left = rig.get_anchor("mouth", "left")
        rig_mouth_right = rig.get_anchor("mouth", "right")
        rig_mouth_center = rig.get_anchor("mouth", "center")
        rig_left_eyebrow = rig.get_anchor("eyebrows", "left")
        rig_right_eyebrow = rig.get_anchor("eyebrows", "right")
        rig_left_shoulder = rig.get_anchor("shoulders", "left")
        rig_right_shoulder = rig.get_anchor("shoulders", "right")

        head_tilt = self._tilt_degrees(left_eye, right_eye, rig_left_eye, rig_right_eye)
        shoulder_tilt = self._tilt_degrees(
            left_shoulder,
            right_shoulder,
            rig_left_shoulder,
            rig_right_shoulder,
        )
        face_scale = self._ratio(
            self._distance_x(left_eye, right_eye),
            self._distance_x(rig_left_eye, rig_right_eye),
        )
        left_eye_open_scale = self._ratio(
            self._distance_y(left_eye_upper, left_eye_lower),
            self._distance_y(rig_left_eye, rig_left_eyebrow),
        )
        right_eye_open_scale = self._ratio(
            self._distance_y(right_eye_upper, right_eye_lower),
            self._distance_y(rig_right_eye, rig_right_eyebrow),
        )
        mouth_width_scale = self._ratio(
            self._distance_x(mouth_left, mouth_right),
            self._distance_x(rig_mouth_left, rig_mouth_right),
        )
        mouth_center_y = self._center_y(mouth_left, mouth_right)
        mouth_open_scale = self._ratio(
            self._distance_y(mouth_upper, mouth_lower),
            self._distance_y(rig_nose, rig_mouth_center),
        )
        mouth_smile_scale = self._smile_scale(
            mouth_left,
            mouth_right,
            rig_mouth_left,
            rig_mouth_right,
            rig_mouth_center,
        )
        face_center_offset_x = self._offset(nose.x if nose else None, rig_nose.x if rig_nose else None)
        face_center_offset_y = self._offset(nose.y if nose else None, rig_nose.y if rig_nose else None)
        mouth_center_offset_y = self._offset(mouth_center_y, rig_mouth_center.y if rig_mouth_center else None)

        notes = [
            f"eye warp profile={self.profile.eye_warp}",
            f"mouth warp profile={self.profile.mouth_warp}",
            f"torso profile={self.profile.torso_motion}",
        ]
        if snapshot.used_fallback:
            notes.append("tracking fallback was active for this frame")
        return DeformationControls(
            head_tilt_degrees=head_tilt,
            shoulder_tilt_degrees=shoulder_tilt,
            face_scale=face_scale,
            left_eye_open_scale=left_eye_open_scale,
            right_eye_open_scale=right_eye_open_scale,
            mouth_width_scale=mouth_width_scale,
            mouth_open_scale=mouth_open_scale,
            mouth_smile_scale=mouth_smile_scale,
            mouth_center_offset_y=mouth_center_offset_y,
            face_center_offset_x=face_center_offset_x,
            face_center_offset_y=face_center_offset_y,
            notes=notes,
        )

    def _point(self, points: tuple[LandmarkPoint, ...], index: int) -> LandmarkPoint | None:
        return points[index] if len(points) > index else None

    def _tilt_degrees(
        self,
        left: LandmarkPoint | AnchorPoint | None,
        right: LandmarkPoint | AnchorPoint | None,
        rig_left: AnchorPoint | None,
        rig_right: AnchorPoint | None,
    ) -> float:
        current = self._segment_angle(left, right)
        neutral = self._segment_angle(rig_left, rig_right)
        return current - neutral

    def _segment_angle(
        self,
        left: LandmarkPoint | AnchorPoint | None,
        right: LandmarkPoint | AnchorPoint | None,
    ) -> float:
        if left is None or right is None:
            return 0.0
        return degrees(atan2(right.y - left.y, right.x - left.x))

    def _distance_x(
        self,
        left: LandmarkPoint | AnchorPoint | None,
        right: LandmarkPoint | AnchorPoint | None,
    ) -> float | None:
        if left is None or right is None:
            return None
        return abs(right.x - left.x)

    def _center_y(self, left: LandmarkPoint | None, right: LandmarkPoint | None) -> float | None:
        if left is None or right is None:
            return None
        return (left.y + right.y) / 2.0

    def _distance_y(
        self,
        top: LandmarkPoint | AnchorPoint | None,
        bottom: LandmarkPoint | AnchorPoint | None,
    ) -> float | None:
        if top is None or bottom is None:
            return None
        return abs(bottom.y - top.y)

    def _ratio(self, current: float | None, neutral: float | None) -> float:
        if current is None or neutral in (None, 0.0):
            return 1.0
        return current / neutral

    def _offset(self, current: float | None, neutral: float | None) -> float:
        if current is None or neutral is None:
            return 0.0
        return current - neutral

    def _smile_scale(
        self,
        mouth_left: LandmarkPoint | None,
        mouth_right: LandmarkPoint | None,
        rig_mouth_left: AnchorPoint | None,
        rig_mouth_right: AnchorPoint | None,
        rig_mouth_center: AnchorPoint | None,
    ) -> float:
        if (
            mouth_left is None
            or mouth_right is None
            or rig_mouth_left is None
            or rig_mouth_right is None
            or rig_mouth_center is None
        ):
            return 1.0
        corners_y = (mouth_left.y + mouth_right.y) / 2.0
        neutral_corners_y = (rig_mouth_left.y + rig_mouth_right.y) / 2.0
        current_lift = rig_mouth_center.y - corners_y
        neutral_lift = rig_mouth_center.y - neutral_corners_y
        if abs(neutral_lift) < 1e-6:
            neutral_lift = 0.01
        return max(0.70, min(1.35, current_lift / neutral_lift))
