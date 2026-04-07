from deep_fake_camera.core.config import AppConfig
from deep_fake_camera.core.pipeline import RealtimePipeline
from deep_fake_camera.tracking.landmarks import LandmarkPoint, LandmarkTracker
from deep_fake_camera.tracking.runtime import TrackingRuntimeStatus


def test_tracker_uses_previous_landmarks_as_fallback() -> None:
    tracker = LandmarkTracker(
        AppConfig.example().tracking,
        runtime=TrackingRuntimeStatus(cv2_available=False, mediapipe_available=False),
    )

    first = tracker.process_measurement(
        face_landmarks=(LandmarkPoint(0.1, 0.2), LandmarkPoint(0.2, 0.2)),
        torso_landmarks=(LandmarkPoint(0.3, 0.8), LandmarkPoint(0.7, 0.8)),
        face_confidence=0.9,
        torso_confidence=0.9,
        left_luma=0.8,
        right_luma=0.2,
    )
    second = tracker.process_measurement(
        face_landmarks=(LandmarkPoint(0.9, 0.9), LandmarkPoint(0.8, 0.8)),
        torso_landmarks=(LandmarkPoint(0.1, 0.1), LandmarkPoint(0.2, 0.2)),
        face_confidence=0.2,
        torso_confidence=0.1,
        left_luma=None,
        right_luma=None,
    )

    assert not first.used_fallback
    assert second.used_fallback
    assert second.face_landmarks == first.face_landmarks
    assert second.torso_landmarks == first.torso_landmarks
    assert second.dominant_side_light == first.dominant_side_light


def test_tracker_smooths_landmarks_between_measurements() -> None:
    config = AppConfig.example().tracking.model_copy(update={"smoothing": 0.5})
    tracker = LandmarkTracker(
        config,
        runtime=TrackingRuntimeStatus(
            cv2_available=True,
            mediapipe_available=True,
            mediapipe_solutions_available=True,
        ),
    )

    tracker.process_measurement(
        face_landmarks=(LandmarkPoint(0.0, 0.0),),
        torso_landmarks=(LandmarkPoint(0.0, 1.0),),
        face_confidence=1.0,
        torso_confidence=1.0,
        left_luma=0.5,
        right_luma=0.5,
    )
    smoothed = tracker.process_measurement(
        face_landmarks=(LandmarkPoint(1.0, 1.0),),
        torso_landmarks=(LandmarkPoint(1.0, 0.0),),
        face_confidence=1.0,
        torso_confidence=1.0,
        left_luma=0.6,
        right_luma=0.6,
    )

    assert smoothed.smoothed
    assert smoothed.face_landmarks[0].x == 0.5
    assert smoothed.face_landmarks[0].y == 0.5
    assert smoothed.torso_landmarks[0].x == 0.5
    assert smoothed.torso_landmarks[0].y == 0.5


def test_pipeline_phase1_report_contains_capture_and_tracking_details() -> None:
    pipeline = RealtimePipeline(AppConfig.example())

    report = pipeline.phase1_report()

    assert report["frame_source"].source == "webcam"
    assert "dry_run_snapshot" in report
    assert report["tracker"].tracker_description.startswith("landmark tracker configured")


def test_runtime_fallback_backend_is_considered_ready() -> None:
    runtime = TrackingRuntimeStatus(
        cv2_available=True,
        mediapipe_available=True,
        mediapipe_solutions_available=False,
        cv2_cascade_available=True,
    )

    assert runtime.ready_for_live_tracking is True
    assert runtime.backend_name == "opencv-cascade-fallback"
    assert any("OpenCV Haar cascade fallback" in note for note in runtime.notes())