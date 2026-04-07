from pathlib import Path
import numpy as np

from deep_fake_camera import FaceRefinementRequest, NoOpFaceRefiner
from deep_fake_camera.core.config import AppConfig, AvatarAssetConfig
from deep_fake_camera.core.pipeline import RealtimePipeline
from deep_fake_camera.rendering.avatar_rig import load_avatar_rig
from deep_fake_camera.rendering.layered_avatar import LayeredAvatarRenderer
from deep_fake_camera.rendering.relighting import RelightingEngine
from deep_fake_camera.tracking.landmarks import LandmarkPoint, LandmarkTracker, TrackingSnapshot


def test_load_avatar_rig_reads_example_file() -> None:
    rig = load_avatar_rig(Path("assets/avatar/example-rig.yaml"), fallback_base_image=Path("thispersondoesnotexist.jpeg"))

    assert rig.name == "synthetic-example-avatar"
    assert rig.anchor_count >= 9
    assert rig.get_anchor("eyes", "left") is not None


def test_layered_avatar_renderer_generates_phase2_plan() -> None:
    config = AppConfig.example()
    renderer = LayeredAvatarRenderer(config.avatar)
    snapshot = LandmarkTracker(config.tracking).dry_run()

    plan = renderer.plan(snapshot)

    assert plan.rig_name == "synthetic-example-avatar"
    assert plan.source_image.endswith("thispersondoesnotexist.jpeg")
    assert plan.anchor_count >= 9
    assert plan.deformation.face_scale > 0
    assert plan.deformation.left_eye_open_scale > 0
    assert plan.deformation.right_eye_open_scale > 0
    assert plan.deformation.mouth_width_scale > 0
    assert plan.deformation.mouth_open_scale > 0
    assert plan.deformation.mouth_smile_scale > 0


def test_pipeline_phase2_report_contains_render_plan() -> None:
    pipeline = RealtimePipeline(AppConfig.example())

    report = pipeline.phase2_report()

    assert report["render_plan"].rig_name == "synthetic-example-avatar"
    assert report["snapshot"].face_confidence > 0


def test_relighting_plan_uses_snapshot_and_render_plan() -> None:
    config = AppConfig.example()
    tracker = LandmarkTracker(config.tracking)
    snapshot = tracker.dry_run()
    render_plan = LayeredAvatarRenderer(config.avatar).plan(snapshot)

    plan = RelightingEngine(config.lighting).plan(snapshot, render_plan)

    assert plan.enabled
    assert plan.bright_side == "left"
    assert len(plan.face_shadow_gradient) == 2
    assert plan.intensity > 0


def test_pipeline_phase3_report_contains_relighting_plan() -> None:
    pipeline = RealtimePipeline(AppConfig.example())

    report = pipeline.phase3_report()

    assert report["relighting_plan"].enabled is True
    assert report["relighting_plan"].bright_side in {"left", "right"}


def test_phase4_demo_writes_preview_artifact(tmp_path) -> None:
    pipeline = RealtimePipeline(AppConfig.example())

    report = pipeline.phase4_demo(tmp_path / "preview.png")

    assert report["artifact"].output_path.exists()
    assert report["artifact"].width == 1280
    assert report["artifact"].height == 720
    assert report["refinement"].applied is False
    assert any("learned face refiner" in note for note in report["preview"].notes)


def test_noop_face_refiner_reports_single_image_limitations() -> None:
    refiner = NoOpFaceRefiner()

    result = refiner.refine(
        FaceRefinementRequest(
            frame=object(),
            left_eye_open_scale=1.0,
            right_eye_open_scale=1.0,
            mouth_open_scale=1.0,
            mouth_smile_scale=1.0,
            face_center_offset_x=0.0,
            face_center_offset_y=0.0,
            rig_name="synthetic-example-avatar",
        )
    )

    assert result.applied is False
    assert any("single-image preview" in note for note in result.notes)


def test_expression_warp_changes_preview_without_face_translation() -> None:
    config = AppConfig.example()
    renderer = LayeredAvatarRenderer(config.avatar)
    relighting = RelightingEngine(config.lighting)
    neutral = LandmarkTracker(config.tracking).dry_run()
    expressive = TrackingSnapshot(
        face_confidence=neutral.face_confidence,
        torso_confidence=neutral.torso_confidence,
        dominant_side_light=neutral.dominant_side_light,
        smoothed=False,
        used_fallback=False,
        face_landmarks=(
            LandmarkPoint(0.40, 0.28),
            LandmarkPoint(0.60, 0.30),
            LandmarkPoint(0.50, 0.44),
            LandmarkPoint(0.36, 0.64),
            LandmarkPoint(0.64, 0.64),
            LandmarkPoint(0.50, 0.84),
            LandmarkPoint(0.40, 0.22),
            LandmarkPoint(0.40, 0.34),
            LandmarkPoint(0.60, 0.22),
            LandmarkPoint(0.60, 0.34),
            LandmarkPoint(0.50, 0.55),
            LandmarkPoint(0.50, 0.73),
        ),
        torso_landmarks=neutral.torso_landmarks,
        notes=[],
    )

    neutral_plan = renderer.plan(neutral)
    expressive_plan = renderer.plan(expressive)
    neutral_preview = renderer.render_preview(neutral, relighting.plan(neutral, neutral_plan))
    expressive_preview = renderer.render_preview(expressive, relighting.plan(expressive, expressive_plan))

    difference = np.abs(neutral_preview.frame.astype(np.int16) - expressive_preview.frame.astype(np.int16)).sum()
    assert difference > 220_000


def test_eye_and_mouth_controls_change_with_expression() -> None:
    config = AppConfig.example()
    renderer = LayeredAvatarRenderer(config.avatar)
    neutral = LandmarkTracker(config.tracking).dry_run()
    expressive = TrackingSnapshot(
        face_confidence=0.95,
        torso_confidence=0.87,
        dominant_side_light=neutral.dominant_side_light,
        smoothed=False,
        used_fallback=False,
        face_landmarks=(
            LandmarkPoint(0.40, 0.28),
            LandmarkPoint(0.60, 0.28),
            LandmarkPoint(0.53, 0.44),
            LandmarkPoint(0.35, 0.59),
            LandmarkPoint(0.65, 0.59),
            LandmarkPoint(0.50, 0.84),
            LandmarkPoint(0.40, 0.25),
            LandmarkPoint(0.40, 0.34),
            LandmarkPoint(0.60, 0.25),
            LandmarkPoint(0.60, 0.34),
            LandmarkPoint(0.50, 0.53),
            LandmarkPoint(0.50, 0.74),
        ),
        torso_landmarks=neutral.torso_landmarks,
        notes=[],
    )

    neutral_controls = renderer.plan(neutral).deformation
    expressive_controls = renderer.plan(expressive).deformation

    assert expressive_controls.left_eye_open_scale != neutral_controls.left_eye_open_scale
    assert expressive_controls.right_eye_open_scale != neutral_controls.right_eye_open_scale
    assert expressive_controls.mouth_open_scale != neutral_controls.mouth_open_scale
    assert expressive_controls.mouth_smile_scale > 0


def test_wink_and_mouth_open_create_visible_preview_difference() -> None:
    config = AppConfig.example()
    renderer = LayeredAvatarRenderer(config.avatar)
    relighting = RelightingEngine(config.lighting)
    neutral = LandmarkTracker(config.tracking).dry_run()
    wink_open = TrackingSnapshot(
        face_confidence=0.96,
        torso_confidence=0.87,
        dominant_side_light=neutral.dominant_side_light,
        smoothed=False,
        used_fallback=False,
        face_landmarks=(
            LandmarkPoint(0.40, 0.28),
            LandmarkPoint(0.60, 0.28),
            LandmarkPoint(0.50, 0.44),
            LandmarkPoint(0.35, 0.58),
            LandmarkPoint(0.65, 0.58),
            LandmarkPoint(0.50, 0.86),
            LandmarkPoint(0.40, 0.275),
            LandmarkPoint(0.40, 0.285),
            LandmarkPoint(0.60, 0.23),
            LandmarkPoint(0.60, 0.35),
            LandmarkPoint(0.50, 0.52),
            LandmarkPoint(0.50, 0.77),
        ),
        torso_landmarks=neutral.torso_landmarks,
        notes=[],
    )

    neutral_plan = renderer.plan(neutral)
    wink_plan = renderer.plan(wink_open)
    neutral_preview = renderer.render_preview(neutral, relighting.plan(neutral, neutral_plan))
    wink_preview = renderer.render_preview(wink_open, relighting.plan(wink_open, wink_plan))

    total_difference = np.abs(neutral_preview.frame.astype(np.int16) - wink_preview.frame.astype(np.int16)).sum()
    assert total_difference > 300_000


def test_live_preview_renders_frames_without_window(tmp_path, monkeypatch) -> None:
    pipeline = RealtimePipeline(AppConfig.example())
    dummy_frame = np.full((240, 320, 3), 128, dtype=np.uint8)

    from deep_fake_camera.tracking.capture import FrameSample

    def fake_samples(max_frames=None):
        count = max_frames or 2
        for _ in range(count):
            yield FrameSample(width=320, height=240, channels=3, source="webcam", data=dummy_frame.copy())

    monkeypatch.setattr(pipeline.frame_source, "iter_samples", fake_samples)

    stats = pipeline.live_preview(output_path=tmp_path / "live.png", max_frames=3, show_window=False)

    assert stats.frames_rendered == 3
    assert stats.last_output_path is not None
    assert stats.last_output_path.exists()
    assert stats.average_fps > 0