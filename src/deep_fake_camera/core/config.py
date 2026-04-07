"""Configuration models for the VTuber pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field


class CameraInputConfig(BaseModel):
    source: Literal["webcam", "video", "image"] = "webcam"
    path: Path | None = None
    camera_index: int = Field(default=0, ge=0)
    width: int = Field(default=1280, ge=320)
    height: int = Field(default=720, ge=240)
    fps: int = Field(default=30, ge=1, le=120)


class AvatarAssetConfig(BaseModel):
    base_image: Path
    rig_file: Path | None = None
    layers_dir: Path | None = None


class TrackingConfig(BaseModel):
    focus_region: Literal["face", "upper_body"] = "upper_body"
    smoothing: float = Field(default=0.65, ge=0.0, le=1.0)
    min_confidence: float = Field(default=0.6, ge=0.0, le=1.0)


class LightingConfig(BaseModel):
    enabled: bool = True
    mode: Literal["postprocess", "disabled"] = "postprocess"
    estimate_split_face: bool = True
    color_strength: float = Field(default=0.4, ge=0.0, le=1.0)
    shadow_strength: float = Field(default=0.35, ge=0.0, le=1.0)


class OutputConfig(BaseModel):
    target: Literal["preview", "virtual_camera", "rtmp"] = "preview"
    background_path: Path | None = None
    stream_url: str | None = None


class ExperimentalConfig(BaseModel):
    pixel_refine_enabled: bool = False
    pixel_backend_name: str | None = None


class AppConfig(BaseModel):
    avatar: AvatarAssetConfig
    camera: CameraInputConfig = Field(default_factory=CameraInputConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)
    lighting: LightingConfig = Field(default_factory=LightingConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    experimental: ExperimentalConfig = Field(default_factory=ExperimentalConfig)

    @classmethod
    def example(cls) -> "AppConfig":
        return cls(
            avatar=AvatarAssetConfig(
                base_image=Path("thispersondoesnotexist.jpeg"),
                rig_file=Path("assets/avatar/example-rig.yaml"),
                layers_dir=None,
            )
        )
