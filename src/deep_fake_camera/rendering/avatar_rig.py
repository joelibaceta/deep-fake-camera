"""Avatar rig loading and validation for phase 2."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass(frozen=True, slots=True)
class AnchorPoint:
    x: float
    y: float


@dataclass(frozen=True, slots=True)
class AvatarRig:
    name: str
    rig_path: Path
    base_image: Path
    notes: tuple[str, ...]
    anchors: dict[str, dict[str, AnchorPoint]]
    layers_enabled: bool
    rendering_mode: str
    deformation_profile: str

    @property
    def anchor_count(self) -> int:
        return sum(len(group) for group in self.anchors.values())

    def resolve_base_image(self) -> Path:
        return (self.rig_path.parent / self.base_image).resolve()

    def get_anchor(self, group: str, name: str) -> AnchorPoint | None:
        return self.anchors.get(group, {}).get(name)


def load_avatar_rig(rig_path: Path, fallback_base_image: Path | None = None) -> AvatarRig:
    with rig_path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}

    avatar = raw.get("avatar", {})
    rendering = raw.get("rendering", {})
    base_image = avatar.get("base_image")
    if base_image is None:
        if fallback_base_image is None:
            raise ValueError("Rig file does not define avatar.base_image and no fallback was provided")
        base_path = fallback_base_image
    else:
        base_path = Path(base_image)

    anchors = _parse_anchors(raw.get("anchors", {}))
    resolved_base_image = (rig_path.parent / base_path).resolve()
    auto_anchors, auto_notes = _estimate_avatar_anchors(resolved_base_image)
    if auto_anchors:
        anchors = _blend_anchor_maps(anchors, auto_anchors)
    return AvatarRig(
        name=avatar.get("name", rig_path.stem),
        rig_path=rig_path,
        base_image=base_path,
        notes=tuple([*avatar.get("notes", []), *auto_notes]),
        anchors=anchors,
        layers_enabled=bool(rendering.get("layers_enabled", False)),
        rendering_mode=str(rendering.get("mode", "single-image-placeholder")),
        deformation_profile=str(rendering.get("deformation_profile", "default")),
    )


def _parse_anchors(raw_anchors: dict[str, object]) -> dict[str, dict[str, AnchorPoint]]:
    parsed: dict[str, dict[str, AnchorPoint]] = {}
    for group_name, group_values in raw_anchors.items():
        if not isinstance(group_values, dict):
            continue
        parsed[group_name] = {}
        for anchor_name, coords in group_values.items():
            if not isinstance(coords, list | tuple) or len(coords) != 2:
                continue
            parsed[group_name][anchor_name] = AnchorPoint(float(coords[0]), float(coords[1]))
    return parsed


def _blend_anchor_maps(
    manual: dict[str, dict[str, AnchorPoint]],
    estimated: dict[str, dict[str, AnchorPoint]],
) -> dict[str, dict[str, AnchorPoint]]:
    blended: dict[str, dict[str, AnchorPoint]] = {group: dict(values) for group, values in manual.items()}
    weighted_groups = {"eyes", "eyebrows", "nose", "mouth", "neck", "shoulders"}
    for group_name, estimated_group in estimated.items():
        target_group = blended.setdefault(group_name, {})
        for anchor_name, estimated_anchor in estimated_group.items():
            manual_anchor = target_group.get(anchor_name)
            if manual_anchor is None or group_name not in weighted_groups:
                target_group[anchor_name] = estimated_anchor
                continue
            target_group[anchor_name] = AnchorPoint(
                x=(manual_anchor.x * 0.65) + (estimated_anchor.x * 0.35),
                y=(manual_anchor.y * 0.65) + (estimated_anchor.y * 0.35),
            )
    return blended


def _estimate_avatar_anchors(base_image: Path) -> tuple[dict[str, dict[str, AnchorPoint]], list[str]]:
    cv2 = _import_cv2_optional()
    if cv2 is None:
        return {}, []

    image = cv2.imread(str(base_image), cv2.IMREAD_COLOR)
    if image is None:
        return {}, [f"could not auto-estimate anchors from avatar image {base_image}"]

    grayscale = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    face_detector = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"))
    if face_detector.empty():
        return {}, []

    detections = face_detector.detectMultiScale(grayscale, scaleFactor=1.08, minNeighbors=5, minSize=(80, 80))
    if len(detections) == 0:
        return {}, ["avatar auto-anchor estimation skipped because no face was detected"]

    x, y, w, h = max(detections, key=lambda rect: rect[2] * rect[3])
    frame_height, frame_width = grayscale.shape[:2]
    eye_features = _estimate_eye_features(cv2, grayscale, x, y, w, h)
    mouth_features = _estimate_mouth_features(grayscale, x, y, w, h)

    def normalize(point: tuple[float, float]) -> AnchorPoint:
        return AnchorPoint(x=point[0] / frame_width, y=point[1] / frame_height)

    anchors = {
        "eyes": {
            "left": normalize(eye_features["left_center"]),
            "right": normalize(eye_features["right_center"]),
        },
        "eyebrows": {
            "left": normalize(eye_features["left_brow"]),
            "right": normalize(eye_features["right_brow"]),
        },
        "nose": {
            "center": normalize((x + (w * 0.50), y + (h * 0.56))),
        },
        "mouth": {
            "left": normalize(mouth_features["left_corner"]),
            "right": normalize(mouth_features["right_corner"]),
            "center": normalize(mouth_features["center"]),
        },
        "neck": {
            "base": normalize((x + (w * 0.50), y + (h * 1.25))),
        },
        "shoulders": {
            "left": normalize((x - (w * 0.18), y + (h * 1.68))),
            "right": normalize((x + (w * 1.18), y + (h * 1.68))),
        },
    }
    return anchors, ["blended manual rig anchors with OpenCV-estimated avatar anchors"]


def _estimate_eye_features(cv2, grayscale, x: int, y: int, w: int, h: int) -> dict[str, tuple[float, float]]:
    eye_detector = cv2.CascadeClassifier(str(Path(cv2.data.haarcascades) / "haarcascade_eye.xml"))
    default_height = max(3.0, h * 0.05)
    default = {
        "left_center": (x + (w * 0.32), y + (h * 0.38)),
        "right_center": (x + (w * 0.68), y + (h * 0.38)),
    }
    default["left_brow"] = (default["left_center"][0], default["left_center"][1] - (default_height * 1.5))
    default["right_brow"] = (default["right_center"][0], default["right_center"][1] - (default_height * 1.5))
    if eye_detector.empty():
        return default

    upper_face = grayscale[y : y + max(1, int(h * 0.56)), x : x + w]
    detections = eye_detector.detectMultiScale(
        upper_face,
        scaleFactor=1.05,
        minNeighbors=5,
        minSize=(max(14, int(min(w, h) * 0.10)), max(14, int(min(w, h) * 0.10))),
    )
    if len(detections) < 2:
        return default

    left_rect, right_rect = sorted(sorted(detections, key=lambda rect: rect[2] * rect[3], reverse=True)[:2], key=lambda rect: rect[0])
    left_center = (x + left_rect[0] + (left_rect[2] / 2.0), y + left_rect[1] + (left_rect[3] / 2.0))
    right_center = (x + right_rect[0] + (right_rect[2] / 2.0), y + right_rect[1] + (right_rect[3] / 2.0))
    return {
        "left_center": left_center,
        "right_center": right_center,
        "left_brow": (left_center[0], left_center[1] - max(3.0, left_rect[3] * 0.55)),
        "right_brow": (right_center[0], right_center[1] - max(3.0, right_rect[3] * 0.55)),
    }


def _estimate_mouth_features(grayscale, x: int, y: int, w: int, h: int) -> dict[str, tuple[float, float]]:
    np = __import__("numpy")
    top = y + int(h * 0.56)
    bottom = y + max(int(h * 0.76), int(h * 0.92))
    left = x + int(w * 0.18)
    right = x + int(w * 0.82)
    mouth_roi = grayscale[top:bottom, left:right]
    if getattr(mouth_roi, "size", 0) == 0:
        center_x = x + (w * 0.50)
        center_y = y + (h * 0.76)
        return {
            "left_corner": (x + (w * 0.38), center_y),
            "right_corner": (x + (w * 0.62), center_y),
            "center": (center_x, center_y),
        }

    darkness = 255.0 - mouth_roi.astype(np.float32)
    column_weights = darkness.mean(axis=0) + 1e-3
    row_weights = darkness.mean(axis=1) + 1e-3
    x_axis = np.arange(column_weights.shape[0], dtype=np.float32)
    y_axis = np.arange(row_weights.shape[0], dtype=np.float32)
    center_x = float((x_axis * column_weights).sum() / column_weights.sum())
    center_y = float((y_axis * row_weights).sum() / row_weights.sum())
    width_px = max(w * 0.16, min(w * 0.34, float(column_weights.argmax() - column_weights.argmin()) + (w * 0.16)))
    mouth_center_x = left + center_x
    mouth_center_y = top + center_y
    return {
        "left_corner": (mouth_center_x - (width_px / 2.0), mouth_center_y),
        "right_corner": (mouth_center_x + (width_px / 2.0), mouth_center_y),
        "center": (mouth_center_x, mouth_center_y),
    }


def _import_cv2_optional():
    try:
        import cv2  # type: ignore
    except ImportError:
        return None
    return cv2