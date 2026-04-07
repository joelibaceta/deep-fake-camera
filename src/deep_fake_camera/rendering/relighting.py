"""Relighting module for MVP Option A.

The first version treats lighting as a deterministic post-process. It should be
simple, inspectable, and replaceable by a future generative conditioning stage.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from deep_fake_camera.core.config import LightingConfig
from deep_fake_camera.tracking.landmarks import TrackingSnapshot

if TYPE_CHECKING:
    from deep_fake_camera.rendering.layered_avatar import RenderPlan


@dataclass(slots=True)
class LightingEstimate:
    dominant_hue: float
    intensity: float
    side_bias: float
    summary: str


@dataclass(slots=True)
class RelightingPlan:
    enabled: bool
    dominant_hue: float
    intensity: float
    side_bias: float
    shadow_strength: float
    color_strength: float
    bright_side: str
    face_shadow_gradient: tuple[float, float]
    torso_shadow_gradient: tuple[float, float]
    notes: list[str]


class RelightingEngine:
    def __init__(self, config: LightingConfig) -> None:
        self.config = config

    def describe(self) -> str:
        if not self.config.enabled:
            return "Relighting disabled"
        return (
            "Relighting postprocess enabled with split-face estimation, "
            f"color_strength={self.config.color_strength}, shadow_strength={self.config.shadow_strength}"
        )

    def estimate_example(self) -> LightingEstimate:
        return LightingEstimate(
            dominant_hue=12.0,
            intensity=0.68,
            side_bias=-0.42,
            summary="warm left-side light with medium contrast",
        )

    def plan(self, snapshot: TrackingSnapshot, render_plan: RenderPlan) -> RelightingPlan:
        if not self.config.enabled or self.config.mode == "disabled":
            return RelightingPlan(
                enabled=False,
                dominant_hue=0.0,
                intensity=0.0,
                side_bias=0.0,
                shadow_strength=0.0,
                color_strength=0.0,
                bright_side="neutral",
                face_shadow_gradient=(0.0, 0.0),
                torso_shadow_gradient=(0.0, 0.0),
                notes=["relighting disabled"],
            )

        estimate = self._estimate(snapshot, render_plan)
        bright_side = "left" if estimate.side_bias < 0 else "right"
        face_shadow_gradient = self._shadow_gradient(estimate.side_bias, self.config.shadow_strength)
        torso_shadow_gradient = self._shadow_gradient(estimate.side_bias * 0.6, self.config.shadow_strength * 0.7)

        notes = [
            estimate.summary,
            f"bright side={bright_side}",
            f"color strength={self.config.color_strength}",
            f"shadow strength={self.config.shadow_strength}",
            f"render plan layers enabled={render_plan.layers_enabled}",
        ]
        if snapshot.used_fallback:
            notes.append("lighting plan is based on fallback tracking data")

        return RelightingPlan(
            enabled=True,
            dominant_hue=estimate.dominant_hue,
            intensity=estimate.intensity,
            side_bias=estimate.side_bias,
            shadow_strength=self.config.shadow_strength,
            color_strength=self.config.color_strength,
            bright_side=bright_side,
            face_shadow_gradient=face_shadow_gradient,
            torso_shadow_gradient=torso_shadow_gradient,
            notes=notes,
        )

    def _estimate(self, snapshot: TrackingSnapshot, render_plan: RenderPlan) -> LightingEstimate:
        base_hue = 12.0 if snapshot.dominant_side_light < 0 else 210.0
        hue = base_hue if render_plan.layers_enabled else base_hue + 8.0
        intensity = min(1.0, 0.45 + abs(snapshot.dominant_side_light) * 0.35 + snapshot.face_confidence * 0.2)
        side_name = "left" if snapshot.dominant_side_light < 0 else "right"
        return LightingEstimate(
            dominant_hue=hue,
            intensity=intensity,
            side_bias=snapshot.dominant_side_light,
            summary=f"{side_name}-side lighting with estimated intensity {intensity:.2f}",
        )

    def _shadow_gradient(self, side_bias: float, strength: float) -> tuple[float, float]:
        bias = max(-1.0, min(1.0, side_bias))
        if bias < 0:
            return (max(0.0, 1.0 - strength * 0.25), max(0.0, 1.0 - strength * (1.0 + abs(bias))))
        return (max(0.0, 1.0 - strength * (1.0 + abs(bias))), max(0.0, 1.0 - strength * 0.25))
