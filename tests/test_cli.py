from typer.testing import CliRunner
import numpy as np

from deep_fake_camera.cli.main import app
from deep_fake_camera.tracking.capture import FrameSample
from deep_fake_camera.tracking.landmarks import LandmarkTracker

runner = CliRunner()


def test_inspect_command_runs() -> None:
    result = runner.invoke(app, ["inspect"])

    assert result.exit_code == 0
    assert "deep-fake-camera scaffold" in result.stdout
    assert "face refiner" in result.stdout


def test_init_config_creates_file(tmp_path) -> None:
    config_path = tmp_path / "sample.yaml"

    result = runner.invoke(app, ["init-config", str(config_path)])

    assert result.exit_code == 0
    assert config_path.exists()


def test_phase1_check_runs() -> None:
    result = runner.invoke(app, ["phase1-check"])

    assert result.exit_code == 0
    assert "phase 1 diagnostics" in result.stdout
    assert "tracking runtime" in result.stdout


def test_phase2_check_runs() -> None:
    result = runner.invoke(app, ["phase2-check"])

    assert result.exit_code == 0
    assert "phase 2 diagnostics" in result.stdout
    assert "mouth width scale" in result.stdout


def test_phase3_check_runs() -> None:
    result = runner.invoke(app, ["phase3-check"])

    assert result.exit_code == 0
    assert "phase 3 diagnostics" in result.stdout
    assert "bright side" in result.stdout


def test_phase4_preview_writes_file(tmp_path) -> None:
    output_path = tmp_path / "preview.png"

    result = runner.invoke(app, ["phase4-preview", "--output", str(output_path)])

    assert result.exit_code == 0
    assert output_path.exists()
    assert "phase 4 preview" in result.stdout
    assert "saved to disk only" in result.stdout


def test_phase4_preview_probe_source_falls_back_without_crashing(tmp_path, monkeypatch) -> None:
    output_path = tmp_path / "preview-probe.png"
    original_process_frame = LandmarkTracker.process_frame

    def fake_open(self):
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        return FrameSample(width=320, height=240, channels=3, source="webcam", data=frame)

    def patched_process_frame(self, frame):
        raise RuntimeError("simulated live backend failure")

    monkeypatch.setattr(LandmarkTracker, "process_frame", patched_process_frame)
    monkeypatch.setattr("deep_fake_camera.core.pipeline.FrameSource.open", fake_open)

    result = runner.invoke(app, ["phase4-preview", "--output", str(output_path), "--probe-source"])

    assert result.exit_code == 0
    assert output_path.exists()
    assert "phase 4 preview" in result.stdout

    monkeypatch.setattr(LandmarkTracker, "process_frame", original_process_frame)


def test_live_preview_command_runs_headless(tmp_path, monkeypatch) -> None:
    output_path = tmp_path / "live-preview.png"

    def fake_iter_samples(self, max_frames=None):
        count = max_frames or 2
        for _ in range(count):
            yield FrameSample(
                width=320,
                height=240,
                channels=3,
                source="webcam",
                data=np.full((240, 320, 3), 128, dtype=np.uint8),
            )

    monkeypatch.setattr("deep_fake_camera.core.pipeline.FrameSource.iter_samples", fake_iter_samples)

    result = runner.invoke(
        app,
        ["live-preview", "--no-show-window", "--max-frames", "2", "--output", str(output_path)],
    )

    assert result.exit_code == 0
    assert output_path.exists()
    assert "live preview" in result.stdout
