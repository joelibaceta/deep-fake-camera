"""Typer CLI for project bootstrapping and future realtime operations."""

from __future__ import annotations

from pathlib import Path

import typer
import yaml
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from deep_fake_camera.core.config import AppConfig
from deep_fake_camera.core.pipeline import RealtimePipeline

app = typer.Typer(help="VTuber avatar pipeline toolkit.", no_args_is_help=True)
console = Console()


@app.command()
def inspect() -> None:
    """Print the current architecture summary for the scaffolded pipeline."""
    config = AppConfig.example()
    pipeline = RealtimePipeline(config)
    summary = pipeline.summary()

    table = Table(title="deep-fake-camera scaffold")
    table.add_column("area")
    table.add_column("value")
    table.add_row("input", summary.input_source)
    table.add_row("tracking runtime", str(summary.tracker_runtime_ready))
    table.add_row("renderer", summary.renderer)
    table.add_row("lighting", summary.lighting_mode)
    table.add_row("output", summary.output_target)
    table.add_row("pixel refine", str(summary.pixel_refine_enabled))
    table.add_row("face refiner", summary.face_refiner)
    console.print(table)


@app.command("phase1-check")
def phase1_check(
    config_path: Path | None = typer.Option(None, help="Optional YAML config path."),
    probe_source: bool = typer.Option(False, help="Attempt to open the configured input source."),
) -> None:
    """Inspect capture and tracking readiness for phase 1."""
    config = _load_config(config_path) if config_path is not None else AppConfig.example()
    pipeline = RealtimePipeline(config)
    report = pipeline.phase1_report()

    source = report["frame_source"]
    tracker = report["tracker"]
    snapshot = report["dry_run_snapshot"]

    table = Table(title="phase 1 diagnostics")
    table.add_column("area")
    table.add_column("value")
    table.add_row("source", source.source)
    table.add_row("target size", f"{source.target_size[0]}x{source.target_size[1]}")
    table.add_row("fps", str(source.fps))
    table.add_row("tracking runtime", str(tracker.runtime_ready))
    table.add_row("face confidence", f"{snapshot.face_confidence:.2f}")
    table.add_row("torso confidence", f"{snapshot.torso_confidence:.2f}")
    table.add_row("side light bias", f"{snapshot.dominant_side_light:.2f}")
    console.print(table)

    notes = list(source.notes) + list(tracker.notes) + list(snapshot.notes)
    console.print(Panel.fit("\n".join(f"- {note}" for note in notes), title="Notes", border_style="green"))

    if probe_source:
        try:
            sample = pipeline.frame_source.open()
        except Exception as exc:
            console.print(
                Panel.fit(
                    f"Could not probe source: {exc}",
                    title="Probe result",
                    border_style="red",
                )
            )
            raise typer.Exit(code=1) from exc

        console.print(
            Panel.fit(
                f"Opened {sample.source} sample: {sample.width}x{sample.height} channels={sample.channels}",
                title="Probe result",
                border_style="cyan",
            )
        )


@app.command("phase2-check")
def phase2_check(config_path: Path | None = typer.Option(None, help="Optional YAML config path.")) -> None:
    """Inspect avatar rig loading and deterministic deformation planning for phase 2."""
    config = _load_config(config_path) if config_path is not None else AppConfig.example()
    pipeline = RealtimePipeline(config)
    report = pipeline.phase2_report()
    plan = report["render_plan"]

    table = Table(title="phase 2 diagnostics")
    table.add_column("area")
    table.add_column("value")
    table.add_row("rig", plan.rig_name)
    table.add_row("source image", plan.source_image)
    table.add_row("layers enabled", str(plan.layers_enabled))
    table.add_row("anchor count", str(plan.anchor_count))
    table.add_row("head tilt", f"{plan.deformation.head_tilt_degrees:.2f}°")
    table.add_row("shoulder tilt", f"{plan.deformation.shoulder_tilt_degrees:.2f}°")
    table.add_row("mouth width scale", f"{plan.deformation.mouth_width_scale:.2f}")
    console.print(table)

    notes = list(plan.notes) + list(plan.deformation.notes)
    console.print(
        Panel.fit("\n".join(f"- {note}" for note in notes), title="Render notes", border_style="blue")
    )


@app.command("phase3-check")
def phase3_check(config_path: Path | None = typer.Option(None, help="Optional YAML config path.")) -> None:
    """Inspect deterministic relighting planning for phase 3."""
    config = _load_config(config_path) if config_path is not None else AppConfig.example()
    pipeline = RealtimePipeline(config)
    report = pipeline.phase3_report()
    plan = report["relighting_plan"]

    table = Table(title="phase 3 diagnostics")
    table.add_column("area")
    table.add_column("value")
    table.add_row("enabled", str(plan.enabled))
    table.add_row("dominant hue", f"{plan.dominant_hue:.2f}")
    table.add_row("intensity", f"{plan.intensity:.2f}")
    table.add_row("bright side", plan.bright_side)
    table.add_row("side bias", f"{plan.side_bias:.2f}")
    table.add_row("face gradient", f"{plan.face_shadow_gradient[0]:.2f} -> {plan.face_shadow_gradient[1]:.2f}")
    table.add_row("torso gradient", f"{plan.torso_shadow_gradient[0]:.2f} -> {plan.torso_shadow_gradient[1]:.2f}")
    console.print(table)

    console.print(
        Panel.fit("\n".join(f"- {note}" for note in plan.notes), title="Lighting notes", border_style="yellow")
    )


@app.command("phase4-preview")
def phase4_preview(
    output: Path = typer.Option(Path("artifacts/phase4-preview.png"), help="Where to write the preview image."),
    config_path: Path | None = typer.Option(None, help="Optional YAML config path."),
    probe_source: bool = typer.Option(False, help="Use a live source probe to drive the preview if available."),
    show_window: bool = typer.Option(False, help="Open the rendered preview in a GUI window if possible."),
    window_ms: int = typer.Option(2500, min=1, help="How long to keep the preview window open in milliseconds."),
) -> None:
    """Render a small local preview image using the current avatar, deformation, and relighting plans."""
    config = _load_config(config_path) if config_path is not None else AppConfig.example()
    pipeline = RealtimePipeline(config)
    report = pipeline.phase4_demo(output, probe_source=probe_source)
    artifact = report["artifact"]
    render_plan = report["render_plan"]
    lighting_plan = report["relighting_plan"]

    table = Table(title="phase 4 preview")
    table.add_column("area")
    table.add_column("value")
    table.add_row("output", str(artifact.output_path))
    table.add_row("size", f"{artifact.width}x{artifact.height}")
    table.add_row("rig", render_plan.rig_name)
    table.add_row("bright side", lighting_plan.bright_side)
    table.add_row("intensity", f"{lighting_plan.intensity:.2f}")
    table.add_row("show window", str(show_window))
    console.print(table)
    notes = list(artifact.notes) + list(report["preview"].notes)
    if show_window:
        try:
            pipeline.preview_output.show_frame(report["preview"].frame, wait_ms=window_ms)
            notes.append(f"preview window displayed for {window_ms} ms")
        except RuntimeError as exc:
            notes.append(f"window preview unavailable: {exc}")
    else:
        notes.append("preview image was saved to disk only; use --show-window to display it in a GUI window")
    console.print(Panel.fit("\n".join(f"- {note}" for note in notes), title="Preview notes", border_style="cyan"))


@app.command("live-preview")
def live_preview(
    output: Path | None = typer.Option(None, help="Optional path to save the last rendered live frame."),
    config_path: Path | None = typer.Option(None, help="Optional YAML config path."),
    max_frames: int | None = typer.Option(None, min=1, help="Limit the live loop to a fixed number of frames."),
    show_window: bool = typer.Option(True, "--show-window/--no-show-window", help="Display a GUI preview window while rendering live frames."),
    window_ms: int = typer.Option(1, min=1, help="Per-frame GUI wait time in milliseconds."),
) -> None:
    """Run a continuous live preview loop driven by the configured input source."""
    config = _load_config(config_path) if config_path is not None else AppConfig.example()
    pipeline = RealtimePipeline(config)
    stats = pipeline.live_preview(
        output_path=output,
        max_frames=max_frames,
        show_window=show_window,
        window_wait_ms=window_ms,
    )

    table = Table(title="live preview")
    table.add_column("area")
    table.add_column("value")
    table.add_row("frames", str(stats.frames_rendered))
    table.add_row("average fps", f"{stats.average_fps:.2f}")
    table.add_row("show window", str(show_window))
    table.add_row("saved frame", str(stats.last_output_path) if stats.last_output_path else "<none>")
    console.print(table)
    console.print(Panel.fit("\n".join(f"- {note}" for note in stats.notes), title="Live notes", border_style="green"))


@app.command()
def init_config(
    output: Path = typer.Argument(Path("deep-fake-camera.yaml"), help="Where to write the YAML config.")
) -> None:
    """Write an example configuration file to disk."""
    config = AppConfig.example()
    with output.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(config.model_dump(mode="json"), handle, sort_keys=False)
    console.print(f"Wrote example config to [bold]{output}[/bold]")


@app.command()
def run(
    avatar: Path = typer.Option(..., help="Path to the base avatar image."),
    camera: int = typer.Option(0, min=0, help="Camera device index."),
    config_path: Path | None = typer.Option(None, help="Optional YAML config path."),
    virtual_camera: bool = typer.Option(False, help="Route frames to a virtual camera sink."),
) -> None:
    """Show the resolved run plan for the realtime pipeline."""
    if config_path is not None:
        config = _load_config(config_path)
    else:
        config = AppConfig.example()
        config.avatar.base_image = avatar
        config.camera.camera_index = camera
        config.output.target = "virtual_camera" if virtual_camera else "preview"

    pipeline = RealtimePipeline(config)
    plan = "\n".join(f"- {step}" for step in pipeline.build_run_plan())
    console.print(Panel.fit(plan, title="Run plan", border_style="cyan"))
    console.print(pipeline.run())


@app.command()
def calibrate(avatar: Path = typer.Option(..., help="Path to the base avatar image.")) -> None:
    """Describe the future calibration workflow for avatar anchors and layers."""
    console.print(
        Panel.fit(
            f"Calibration scaffold for {avatar}\n"
            "Next step: define anchor points for eyes, eyebrows, mouth, neck, and shoulders.",
            title="Calibration",
            border_style="magenta",
        )
    )


def _load_config(path: Path) -> AppConfig:
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle) or {}
    return AppConfig.model_validate(raw)


if __name__ == "__main__":
    app()
