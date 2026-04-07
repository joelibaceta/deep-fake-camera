"""Application pipeline orchestration.

This module keeps the contracts between capture, tracking, rendering, relighting,
and output backends explicit while the low-level integrations are still evolving.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from deep_fake_camera.core.config import AppConfig
from deep_fake_camera.output import LocalPreviewOutput, RtmpOutput, VirtualCameraOutput
from deep_fake_camera import FaceRefinementRequest, NoOpFaceRefiner
from deep_fake_camera.rendering.layered_avatar import LayeredAvatarRenderer
from deep_fake_camera.rendering.relighting import RelightingEngine
from deep_fake_camera.tracking.capture import FrameSource
from deep_fake_camera.tracking.landmarks import LandmarkTracker


@dataclass(slots=True)
class PipelineSummary:
    input_source: str
    tracker_runtime_ready: bool
    renderer: str
    lighting_mode: str
    output_target: str
    pixel_refine_enabled: bool
    face_refiner: str


@dataclass(slots=True)
class LivePreviewStats:
    frames_rendered: int
    average_fps: float
    last_output_path: Path | None
    notes: list[str]


class RealtimePipeline:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.frame_source = FrameSource(config.camera)
        self.tracker = LandmarkTracker(config.tracking)
        self.renderer = LayeredAvatarRenderer(config.avatar)
        self.relighting = RelightingEngine(config.lighting)
        self.face_refiner = NoOpFaceRefiner()
        self.preview_output = LocalPreviewOutput(config.output)
        self.virtual_camera = VirtualCameraOutput(config.output)
        self.rtmp_output = RtmpOutput(config.output)

    def summary(self) -> PipelineSummary:
        return PipelineSummary(
            input_source=self.config.camera.source,
            tracker_runtime_ready=self.tracker.diagnostics().runtime_ready,
            renderer="layered-avatar-v1",
            lighting_mode=self.config.lighting.mode,
            output_target=self.config.output.target,
            pixel_refine_enabled=self.config.experimental.pixel_refine_enabled,
            face_refiner=self.face_refiner.backend_name,
        )

    def build_run_plan(self) -> list[str]:
        tracker_diagnostics = self.tracker.diagnostics()
        steps = [
            f"capture frames from {self.config.camera.source}",
            f"track {self.config.tracking.focus_region} landmarks with smoothing={self.config.tracking.smoothing}",
            f"tracking runtime ready={tracker_diagnostics.runtime_ready}",
            "render layered avatar from tracked expressions and upper-body pose",
        ]
        if self.config.lighting.enabled:
            steps.append("apply relighting postprocess using split-face shading and color dominance")
        if self.config.experimental.pixel_refine_enabled:
            steps.append("refine output with optional pixel backend")
        else:
            steps.append("skip learned face refinement and keep deterministic geometry-only facial preview")
        if self.config.output.target == "virtual_camera":
            steps.append("publish frames to virtual camera backend")
        elif self.config.output.target == "rtmp":
            steps.append("publish frames to RTMP sink")
        else:
            steps.append("show local preview sink")
        return steps

    def phase1_report(self) -> dict[str, object]:
        return {
            "frame_source": self.frame_source.describe(),
            "tracker": self.tracker.diagnostics(),
            "dry_run_snapshot": self.tracker.dry_run(),
        }

    def phase2_report(self) -> dict[str, object]:
        snapshot = self.tracker.dry_run()
        return {
            "snapshot": snapshot,
            "render_plan": self.renderer.plan(snapshot),
        }

    def phase3_report(self) -> dict[str, object]:
        snapshot = self.tracker.dry_run()
        render_plan = self.renderer.plan(snapshot)
        return {
            "snapshot": snapshot,
            "render_plan": render_plan,
            "relighting_plan": self.relighting.plan(snapshot, render_plan),
        }

    def phase4_demo(self, output_path: Path, probe_source: bool = False) -> dict[str, object]:
        snapshot = self.tracker.dry_run()
        if probe_source:
            sample = self.frame_source.open()
            if sample.data is not None:
                try:
                    snapshot = self.tracker.process_frame(sample.data)
                except Exception as exc:
                    snapshot = self.tracker.dry_run()
                    snapshot.notes.append(f"probe-source live tracking failed; fell back to dry-run snapshot: {exc}")
        render_plan = self.renderer.plan(snapshot)
        relighting_plan = self.relighting.plan(snapshot, render_plan)
        preview = self.renderer.render_preview(snapshot, relighting_plan)
        refinement = self.face_refiner.refine(
            FaceRefinementRequest(
                frame=preview.frame,
                left_eye_open_scale=render_plan.deformation.left_eye_open_scale,
                right_eye_open_scale=render_plan.deformation.right_eye_open_scale,
                mouth_open_scale=render_plan.deformation.mouth_open_scale,
                mouth_smile_scale=render_plan.deformation.mouth_smile_scale,
                face_center_offset_x=render_plan.deformation.face_center_offset_x,
                face_center_offset_y=render_plan.deformation.face_center_offset_y,
                rig_name=render_plan.rig_name,
            )
        )
        preview.frame = refinement.frame
        preview.notes.extend(refinement.notes)
        artifact = self.preview_output.save_frame(preview.frame, output_path)
        return {
            "snapshot": snapshot,
            "render_plan": render_plan,
            "relighting_plan": relighting_plan,
            "preview": preview,
            "refinement": refinement,
            "artifact": artifact,
        }

    def live_preview(
        self,
        *,
        output_path: Path | None = None,
        max_frames: int | None = None,
        show_window: bool = True,
        window_title: str = "deep-fake-camera live preview",
        window_wait_ms: int = 1,
    ) -> LivePreviewStats:
        if show_window and not self.preview_output.window_supported():
            raise RuntimeError("A graphical display is required for live preview windows. Use --no-show-window instead.")

        frames_rendered = 0
        total_time = 0.0
        last_frame = None
        notes = ["press q or Esc in the preview window to stop the live loop"]

        try:
            for sample in self.frame_source.iter_samples(max_frames=max_frames):
                if sample.data is None:
                    continue
                frame_started = perf_counter()
                snapshot = self.tracker.process_frame(sample.data)
                render_plan = self.renderer.plan(snapshot)
                relighting_plan = self.relighting.plan(snapshot, render_plan)
                preview = self.renderer.render_preview(
                    snapshot,
                    relighting_plan,
                    target_size=(self.config.camera.width, self.config.camera.height),
                )
                refinement = self.face_refiner.refine(
                    FaceRefinementRequest(
                        frame=preview.frame,
                        left_eye_open_scale=render_plan.deformation.left_eye_open_scale,
                        right_eye_open_scale=render_plan.deformation.right_eye_open_scale,
                        mouth_open_scale=render_plan.deformation.mouth_open_scale,
                        mouth_smile_scale=render_plan.deformation.mouth_smile_scale,
                        face_center_offset_x=render_plan.deformation.face_center_offset_x,
                        face_center_offset_y=render_plan.deformation.face_center_offset_y,
                        rig_name=render_plan.rig_name,
                    )
                )
                preview.frame = refinement.frame
                if frames_rendered == 0:
                    notes.extend(refinement.notes)
                last_frame = preview.frame
                frames_rendered += 1
                total_time += perf_counter() - frame_started

                if show_window:
                    key = self.preview_output.show_frame(preview.frame, title=window_title, wait_ms=window_wait_ms)
                    if key in {27, ord('q'), ord('Q')}:
                        notes.append("live preview stopped by keyboard input")
                        break
        finally:
            if show_window:
                self.preview_output.close_window(window_title)

        artifact_path: Path | None = None
        if output_path is not None and last_frame is not None:
            artifact = self.preview_output.save_frame(last_frame, output_path)
            artifact_path = artifact.output_path
            notes.extend(artifact.notes)
        elif output_path is not None:
            notes.append("no frame was rendered, so no output image was written")

        average_fps = 0.0 if total_time <= 0 or frames_rendered == 0 else frames_rendered / total_time
        notes.append(f"frames rendered={frames_rendered}")
        notes.append(f"average fps={average_fps:.2f}")
        return LivePreviewStats(
            frames_rendered=frames_rendered,
            average_fps=average_fps,
            last_output_path=artifact_path,
            notes=notes,
        )

    def run(self) -> str:
        """Return a status string until the realtime backends are implemented."""
        steps = " -> ".join(self.build_run_plan())
        return f"Pipeline scaffold ready: {steps}"
