"""Layer-based avatar renderer scaffold."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from deep_fake_camera.core.config import AvatarAssetConfig
from deep_fake_camera.rendering.avatar_rig import AvatarRig, load_avatar_rig
from deep_fake_camera.rendering.deformation import DeformationControls, DeterministicDeformer
from deep_fake_camera.tracking.runtime import import_optional_cv2
from deep_fake_camera.tracking.landmarks import TrackingSnapshot

if TYPE_CHECKING:
    from deep_fake_camera.rendering.relighting import RelightingPlan


@dataclass(slots=True)
class RenderPlan:
    rig_name: str
    source_image: str
    layers_enabled: bool
    anchor_count: int
    deformation: DeformationControls
    notes: list[str]


@dataclass(slots=True)
class PreviewRender:
    frame: object
    width: int
    height: int
    notes: list[str]


class LayeredAvatarRenderer:
    def __init__(self, config: AvatarAssetConfig) -> None:
        self.config = config
        self._rig: AvatarRig | None = None
        self.deformer = DeterministicDeformer()

    def rig(self) -> AvatarRig:
        if self.config.rig_file is None:
            raise ValueError("AvatarAssetConfig.rig_file is required for phase 2 rendering")
        if self._rig is None:
            self._rig = load_avatar_rig(self.config.rig_file, fallback_base_image=self.config.base_image)
        return self._rig

    def plan(self, snapshot: TrackingSnapshot) -> RenderPlan:
        rig = self.rig()
        deformation = self.deformer.plan(snapshot, rig)
        return RenderPlan(
            rig_name=rig.name,
            source_image=str(rig.resolve_base_image()),
            layers_enabled=rig.layers_enabled,
            anchor_count=rig.anchor_count,
            deformation=deformation,
            notes=[
                "base renderer targets eyes, eyebrows, mouth, head tilt, and upper torso offset",
                f"rendering mode={rig.rendering_mode}",
                f"deformation profile={rig.deformation_profile}",
            ],
        )

    def render_preview(
        self,
        snapshot: TrackingSnapshot,
        relighting_plan: RelightingPlan,
        target_size: tuple[int, int] = (1280, 720),
    ) -> PreviewRender:
        cv2 = _import_cv2()
        np = _import_numpy()

        rig = self.rig()
        plan = self.plan(snapshot)
        avatar = cv2.imread(plan.source_image, cv2.IMREAD_COLOR)
        if avatar is None:
            raise FileNotFoundError(f"Could not load avatar image: {plan.source_image}")

        target_width, target_height = target_size
        canvas = np.full((target_height, target_width, 3), 26, dtype=np.uint8)
        avatar = self._fit_avatar(avatar, target_width, target_height)
        avatar = self._apply_expression_warp(cv2, np, avatar, rig, plan.deformation)
        avatar = self._apply_expression_overlays(cv2, np, avatar, rig, plan.deformation)
        avatar = self._transform_avatar(cv2, avatar, plan, target_width, target_height)
        avatar = self._apply_relighting(cv2, np, avatar, relighting_plan)
        frame = self._composite_center(np, canvas, avatar)

        cv2.putText(
            frame,
            "deep-fake-camera phase 4 demo",
            (24, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1.0,
            (245, 245, 245),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"rig={plan.rig_name} | light={relighting_plan.bright_side} | hue={relighting_plan.dominant_hue:.0f}",
            (24, 78),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.72,
            (220, 220, 220),
            2,
            cv2.LINE_AA,
        )

        notes = list(plan.notes) + list(plan.deformation.notes) + list(relighting_plan.notes)
        notes.append(f"preview target size={target_width}x{target_height}")
        return PreviewRender(frame=frame, width=target_width, height=target_height, notes=notes)

    def _fit_avatar(self, avatar: object, target_width: int, target_height: int) -> object:
        cv2 = _import_cv2()
        height, width = avatar.shape[:2]
        max_width = int(target_width * 0.42)
        max_height = int(target_height * 0.78)
        scale = min(max_width / width, max_height / height)
        resized_size = (max(1, int(width * scale)), max(1, int(height * scale)))
        return cv2.resize(avatar, resized_size, interpolation=cv2.INTER_LINEAR)

    def _transform_avatar(
        self,
        cv2,
        avatar: object,
        plan: RenderPlan,
        target_width: int,
        target_height: int,
    ) -> object:
        height, width = avatar.shape[:2]
        rotation = (plan.deformation.head_tilt_degrees * 0.8) + (plan.deformation.shoulder_tilt_degrees * 0.2)
        scale = 1.0 + max(
            -0.10,
            min(
                0.12,
                ((plan.deformation.face_scale - 1.0) * 0.35)
                + ((plan.deformation.mouth_open_scale - 1.0) * 0.08),
            ),
        )
        center = (width / 2.0, height / 2.0)
        matrix = cv2.getRotationMatrix2D(center, rotation, scale)
        matrix[0, 2] += plan.deformation.face_center_offset_x * target_width * 0.18
        matrix[1, 2] += (
            (plan.deformation.face_center_offset_y * target_height * 0.12)
            + (plan.deformation.mouth_center_offset_y * target_height * 0.08)
        )
        return cv2.warpAffine(
            avatar,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

    def _apply_expression_warp(
        self,
        cv2,
        np,
        avatar: object,
        rig: AvatarRig,
        deformation: DeformationControls,
    ) -> object:
        height, width = avatar.shape[:2]
        grid_x, grid_y = np.meshgrid(
            np.arange(width, dtype=np.float32),
            np.arange(height, dtype=np.float32),
        )
        map_x = grid_x.copy()
        map_y = grid_y.copy()

        left_eye_anchor = rig.get_anchor("eyes", "left")
        right_eye_anchor = rig.get_anchor("eyes", "right")
        left_brow_anchor = rig.get_anchor("eyebrows", "left")
        right_brow_anchor = rig.get_anchor("eyebrows", "right")
        mouth_left_anchor = rig.get_anchor("mouth", "left")
        mouth_right_anchor = rig.get_anchor("mouth", "right")
        mouth_center_anchor = rig.get_anchor("mouth", "center")

        left_eye_center_x, left_eye_center_y = self._anchor_to_pixel(left_eye_anchor, width, height, 0.40, 0.28)
        right_eye_center_x, right_eye_center_y = self._anchor_to_pixel(right_eye_anchor, width, height, 0.60, 0.28)
        left_brow_x, left_brow_y = self._anchor_to_pixel(left_brow_anchor, width, height, 0.39, 0.22)
        right_brow_x, right_brow_y = self._anchor_to_pixel(right_brow_anchor, width, height, 0.61, 0.22)
        mouth_left_x, mouth_left_y = self._anchor_to_pixel(mouth_left_anchor, width, height, 0.43, 0.60)
        mouth_right_x, mouth_right_y = self._anchor_to_pixel(mouth_right_anchor, width, height, 0.57, 0.60)
        mouth_center_x, mouth_center_y = self._anchor_to_pixel(mouth_center_anchor, width, height, 0.50, 0.61)
        mouth_center_y += deformation.mouth_center_offset_y * height * 0.12

        eye_span = max(8.0, abs(right_eye_center_x - left_eye_center_x))
        mouth_span = max(10.0, abs(mouth_right_x - mouth_left_x))
        mouth_width_scale = self._clamp(deformation.mouth_width_scale, 0.86, 1.22)
        mouth_open_scale = self._clamp(deformation.mouth_open_scale, 0.82, 1.38)
        mouth_smile_scale = self._clamp(deformation.mouth_smile_scale, 0.88, 1.14)
        face_scale = self._clamp(deformation.face_scale, 0.94, 1.10)
        left_eye_open_scale = self._clamp(deformation.left_eye_open_scale, 0.45, 1.28)
        right_eye_open_scale = self._clamp(deformation.right_eye_open_scale, 0.45, 1.28)

        mouth_influence = self._gaussian_influence(
            np,
            grid_x,
            grid_y,
            mouth_center_x,
            mouth_center_y,
            max(width * 0.10, mouth_span * 0.72),
            max(height * 0.06, mouth_span * 0.28),
        )
        left_eye_influence = self._gaussian_influence(
            np,
            grid_x,
            grid_y,
            left_eye_center_x,
            left_eye_center_y,
            max(width * 0.045, eye_span * 0.15),
            max(height * 0.025, abs(left_eye_center_y - left_brow_y) * 1.3),
        )
        right_eye_influence = self._gaussian_influence(
            np,
            grid_x,
            grid_y,
            right_eye_center_x,
            right_eye_center_y,
            max(width * 0.045, eye_span * 0.15),
            max(height * 0.025, abs(right_eye_center_y - right_brow_y) * 1.3),
        )
        upper_face_influence = self._gaussian_influence(
            np,
            grid_x,
            grid_y,
            ((left_eye_center_x + right_eye_center_x) / 2.0) + (deformation.face_center_offset_x * width * 0.08),
            ((left_eye_center_y + right_eye_center_y) / 2.0) + (deformation.face_center_offset_y * height * 0.08),
            max(width * 0.16, eye_span * 0.68),
            height * 0.14,
        )
        shoulders_influence = self._gaussian_influence(
            np,
            grid_x,
            grid_y,
            width * 0.50,
            height * 0.86,
            width * 0.34,
            height * 0.10,
        )

        mouth_target_x = mouth_center_x + ((grid_x - mouth_center_x) / mouth_width_scale)
        mouth_target_y = mouth_center_y + ((grid_y - mouth_center_y) / mouth_open_scale)
        smile_curve = (grid_x - mouth_center_x) ** 2 / max(1.0, (mouth_span * 0.7) ** 2)
        mouth_target_y -= (mouth_smile_scale - 1.0) * height * 0.028 * (1.0 - smile_curve)
        map_x += (mouth_target_x - grid_x) * mouth_influence
        map_y += (mouth_target_y - grid_y) * mouth_influence * 0.95

        left_eye_target_y = left_eye_center_y + ((grid_y - left_eye_center_y) / left_eye_open_scale)
        right_eye_target_y = right_eye_center_y + ((grid_y - right_eye_center_y) / right_eye_open_scale)
        map_y += (left_eye_target_y - grid_y) * left_eye_influence * 1.05
        map_y += (right_eye_target_y - grid_y) * right_eye_influence * 1.05

        eye_focus_shift = self._clamp(
            deformation.face_center_offset_x * width * 0.10,
            -width * 0.012,
            width * 0.012,
        )
        map_x += eye_focus_shift * left_eye_influence * 0.16
        map_x += eye_focus_shift * right_eye_influence * 0.16

        upper_face_target_x = mouth_center_x + ((grid_x - mouth_center_x) / face_scale)
        upper_face_target_y = (height * 0.33) + ((grid_y - (height * 0.33)) / face_scale)
        map_x += (upper_face_target_x - grid_x) * upper_face_influence * 0.22
        map_y += (upper_face_target_y - grid_y) * upper_face_influence * 0.18

        shoulder_shear = self._clamp(deformation.shoulder_tilt_degrees * 0.008, -0.10, 0.10)
        map_x += ((grid_y - (height * 0.82)) * shoulder_shear) * shoulders_influence

        brow_shift = self._clamp(deformation.head_tilt_degrees * height * 0.0012, -height * 0.015, height * 0.015)
        map_y += brow_shift * upper_face_influence * 0.18

        map_x = np.clip(map_x, 0, width - 1).astype(np.float32)
        map_y = np.clip(map_y, 0, height - 1).astype(np.float32)
        return cv2.remap(
            avatar,
            map_x,
            map_y,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REFLECT,
        )

    def _apply_expression_overlays(
        self,
        cv2,
        np,
        avatar: object,
        rig: AvatarRig,
        deformation: DeformationControls,
    ) -> object:
        overlay = avatar.copy()
        height, width = avatar.shape[:2]

        left_eye_anchor = rig.get_anchor("eyes", "left")
        right_eye_anchor = rig.get_anchor("eyes", "right")
        left_brow_anchor = rig.get_anchor("eyebrows", "left")
        right_brow_anchor = rig.get_anchor("eyebrows", "right")
        mouth_left_anchor = rig.get_anchor("mouth", "left")
        mouth_right_anchor = rig.get_anchor("mouth", "right")
        mouth_center_anchor = rig.get_anchor("mouth", "center")

        left_eye_center = self._anchor_to_pixel(left_eye_anchor, width, height, 0.40, 0.28)
        right_eye_center = self._anchor_to_pixel(right_eye_anchor, width, height, 0.60, 0.28)
        left_brow = self._anchor_to_pixel(left_brow_anchor, width, height, 0.39, 0.22)
        right_brow = self._anchor_to_pixel(right_brow_anchor, width, height, 0.61, 0.22)
        mouth_left = self._anchor_to_pixel(mouth_left_anchor, width, height, 0.43, 0.60)
        mouth_right = self._anchor_to_pixel(mouth_right_anchor, width, height, 0.57, 0.60)
        mouth_center = self._anchor_to_pixel(mouth_center_anchor, width, height, 0.50, 0.61)
        mouth_center = (mouth_center[0], mouth_center[1] + (deformation.mouth_center_offset_y * height * 0.12))

        eye_span = max(8.0, abs(right_eye_center[0] - left_eye_center[0]))
        eye_half_width = max(5, int(eye_span * 0.16))
        mouth_span = max(10.0, abs(mouth_right[0] - mouth_left[0]))

        overlay = self._draw_eye_overlay(
            cv2,
            np,
            overlay,
            left_eye_center,
            left_brow,
            deformation.left_eye_open_scale,
            eye_half_width,
        )
        overlay = self._draw_eye_overlay(
            cv2,
            np,
            overlay,
            right_eye_center,
            right_brow,
            deformation.right_eye_open_scale,
            eye_half_width,
        )
        overlay = self._draw_mouth_overlay(
            cv2,
            overlay,
            mouth_center,
            mouth_span,
            deformation.mouth_open_scale,
            deformation.mouth_smile_scale,
        )
        return overlay

    def _draw_eye_overlay(self, cv2, np, avatar: object, eye_center, brow_point, eye_open_scale: float, eye_half_width: int):
        height, width = avatar.shape[:2]
        cx, cy = int(eye_center[0]), int(eye_center[1])
        brow_y = int(brow_point[1])
        eye_open_scale = self._clamp(eye_open_scale, 0.35, 1.35)
        lid_height = max(1, int(abs(cy - brow_y) * 0.75))
        region_top = max(0, cy - lid_height * 2)
        region_bottom = min(height, cy + lid_height * 2)
        region_left = max(0, cx - eye_half_width)
        region_right = min(width, cx + eye_half_width)
        if region_bottom <= region_top or region_right <= region_left:
            return avatar

        sample = avatar[region_top:region_bottom, region_left:region_right]
        skin_color = tuple(int(value) for value in sample.mean(axis=(0, 1))) if sample.size else (180, 180, 180)
        line_color = tuple(max(0, channel - 55) for channel in skin_color)
        if eye_open_scale < 0.92:
            closedness = (0.92 - eye_open_scale) / 0.77
            overlay = avatar.copy()
            ellipse_height = max(1, int(lid_height * (0.25 + (closedness * 0.75))))
            cv2.ellipse(overlay, (cx, cy), (eye_half_width, ellipse_height), 0, 0, 360, skin_color, -1)
            cv2.line(overlay, (cx - eye_half_width, cy), (cx + eye_half_width, cy), line_color, max(1, ellipse_height // 2))
            alpha = 0.16 + (closedness * 0.24)
            return cv2.addWeighted(overlay, alpha, avatar, 1.0 - alpha, 0)

        if eye_open_scale > 1.05:
            openness = min(0.18, (eye_open_scale - 1.05) * 0.22)
            overlay = avatar.copy()
            sclera = tuple(min(255, channel + 35) for channel in skin_color)
            cv2.ellipse(overlay, (cx, cy), (eye_half_width - 1, max(1, lid_height // 2)), 0, 0, 360, sclera, -1)
            return cv2.addWeighted(overlay, openness, avatar, 1.0 - openness, 0)

        return avatar

    def _draw_mouth_overlay(self, cv2, avatar: object, mouth_center, mouth_span: float, mouth_open_scale: float, mouth_smile_scale: float):
        mouth_open_scale = self._clamp(mouth_open_scale, 0.82, 1.38)
        mouth_smile_scale = self._clamp(mouth_smile_scale, 0.86, 1.14)
        if mouth_open_scale <= 1.02 and abs(mouth_smile_scale - 1.0) <= 0.06:
            return avatar

        overlay = avatar.copy()
        cx, cy = int(mouth_center[0]), int(mouth_center[1])
        mouth_half_width = max(5, int((mouth_span * 0.44) * self._clamp((mouth_open_scale * 0.72), 0.90, 1.12)))
        mouth_half_height = max(1, int((mouth_open_scale - 0.90) * mouth_span * 0.12))
        smile_lift = int((mouth_smile_scale - 1.0) * mouth_span * 0.04)
        center = (cx, cy - smile_lift)
        cavity_color = (28, 18, 54)
        lip_color = (70, 48, 110)
        cv2.ellipse(overlay, center, (mouth_half_width, mouth_half_height), 0, 0, 360, cavity_color, -1)
        cv2.ellipse(overlay, center, (mouth_half_width, max(1, mouth_half_height // 2)), 0, 0, 360, lip_color, max(1, mouth_half_height // 3))
        alpha = 0.08 + min(0.20, max(0.0, mouth_open_scale - 1.0) * 0.32)
        return cv2.addWeighted(overlay, alpha, avatar, 1.0 - alpha, 0)

    def _anchor_to_pixel(
        self,
        anchor,
        width: int,
        height: int,
        fallback_x: float,
        fallback_y: float,
    ) -> tuple[float, float]:
        if anchor is None:
            return fallback_x * width, fallback_y * height
        return anchor.x * width, anchor.y * height

    def _gaussian_influence(self, np, grid_x, grid_y, center_x: float, center_y: float, radius_x: float, radius_y: float):
        radius_x = max(1.0, radius_x)
        radius_y = max(1.0, radius_y)
        normalized = (((grid_x - center_x) / radius_x) ** 2) + (((grid_y - center_y) / radius_y) ** 2)
        return np.exp(-normalized * 2.2).astype(np.float32)

    def _clamp(self, value: float, lower: float, upper: float) -> float:
        return max(lower, min(upper, value))

    def _apply_relighting(self, cv2, np, avatar: object, relighting_plan: RelightingPlan) -> object:
        if not relighting_plan.enabled:
            return avatar

        height, width = avatar.shape[:2]
        face_gradient = np.linspace(
            relighting_plan.face_shadow_gradient[0],
            relighting_plan.face_shadow_gradient[1],
            width,
            dtype=np.float32,
        )
        torso_gradient = np.linspace(
            relighting_plan.torso_shadow_gradient[0],
            relighting_plan.torso_shadow_gradient[1],
            width,
            dtype=np.float32,
        )
        top_weight = np.linspace(1.0, 0.0, height, dtype=np.float32)[:, None]
        bottom_weight = 1.0 - top_weight
        lighting_mask = (top_weight * face_gradient[None, :]) + (bottom_weight * torso_gradient[None, :])

        lit = avatar.astype(np.float32) * lighting_mask[:, :, None]
        hue_color = self._hue_to_bgr(cv2, relighting_plan.dominant_hue)
        tint = np.full_like(lit, hue_color, dtype=np.float32)
        tint_strength = relighting_plan.color_strength * relighting_plan.intensity * 0.22
        lit = (lit * (1.0 - tint_strength)) + (tint * tint_strength)
        return np.clip(lit, 0, 255).astype(np.uint8)

    def _hue_to_bgr(self, cv2, hue: float) -> tuple[float, float, float]:
        hsv = [[[max(0, min(179, int((hue % 360) / 2))), 180, 255]]]
        bgr = cv2.cvtColor(_import_numpy().array(hsv, dtype=_import_numpy().uint8), cv2.COLOR_HSV2BGR)
        color = bgr[0, 0]
        return float(color[0]), float(color[1]), float(color[2])

    def _composite_center(self, np, canvas: object, avatar: object) -> object:
        canvas_height, canvas_width = canvas.shape[:2]
        avatar_height, avatar_width = avatar.shape[:2]
        x0 = max(0, (canvas_width - avatar_width) // 2)
        y0 = max(0, (canvas_height - avatar_height) // 2)
        x1 = min(canvas_width, x0 + avatar_width)
        y1 = min(canvas_height, y0 + avatar_height)
        canvas[y0:y1, x0:x1] = avatar[: y1 - y0, : x1 - x0]
        vignette = np.linspace(1.0, 0.88, canvas_width, dtype=np.float32)
        canvas[:] = np.clip(canvas.astype(np.float32) * vignette[None, :, None], 0, 255).astype(np.uint8)
        return canvas


def _import_cv2():
    return import_optional_cv2()


def _import_numpy():
    try:
        import numpy as np  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "NumPy is required for preview rendering. Install with `pip install -e .[cv]`."
        ) from exc
    return np
