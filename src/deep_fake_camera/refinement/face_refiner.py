"""Contracts for optional learned face refinement backends.

The current MVP renderer is deterministic and geometry-based. This module defines
the seam where a future transformer or image-to-image backend can refine local
facial regions such as eyes and mouth without replacing the rest of the pipeline.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class FaceRefinementRequest:
    frame: object
    left_eye_open_scale: float
    right_eye_open_scale: float
    mouth_open_scale: float
    mouth_smile_scale: float
    face_center_offset_x: float
    face_center_offset_y: float
    rig_name: str


@dataclass(slots=True)
class FaceRefinementResult:
    frame: object
    applied: bool
    backend_name: str
    notes: list[str]


class FaceRefiner:
    """Base interface for future learned face refinement backends."""

    backend_name = "abstract-face-refiner"

    def describe(self) -> str:
        return "optional face refiner contract"

    def refine(self, request: FaceRefinementRequest) -> FaceRefinementResult:
        raise NotImplementedError


class NoOpFaceRefiner(FaceRefiner):
    """Stable fallback that preserves the MVP while documenting its limits."""

    backend_name = "none"

    def describe(self) -> str:
        return (
            "no-op face refiner; deterministic single-image warps cannot synthesize "
            "new eyelid closure, teeth, or inner-mouth appearance"
        )

    def refine(self, request: FaceRefinementRequest) -> FaceRefinementResult:
        return FaceRefinementResult(
            frame=request.frame,
            applied=False,
            backend_name=self.backend_name,
            notes=[
                "face refiner backend is disabled",
                "single-image preview remains geometry-driven",
                "real wink and mouth-open synthesis requires layered art or a learned face refiner",
            ],
        )