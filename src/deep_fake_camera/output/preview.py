"""Local preview output for phase 4 demo frames."""

from __future__ import annotations

from dataclasses import dataclass
from importlib.util import find_spec
import os
from pathlib import Path
import sys

from deep_fake_camera.core.config import OutputConfig
from deep_fake_camera.tracking.runtime import import_optional_cv2


@dataclass(slots=True)
class PreviewArtifact:
    output_path: Path
    width: int
    height: int
    notes: list[str]


@dataclass(slots=True)
class PreviewWindowState:
    backend: str
    title: str
    root: object | None = None
    label: object | None = None
    photo: object | None = None
    last_key: int | None = None


class LocalPreviewOutput:
    def __init__(self, config: OutputConfig) -> None:
        self.config = config
        self._window_state: PreviewWindowState | None = None

    def describe(self) -> str:
        return "local preview sink writes rendered demo frames to image files"

    def save_frame(self, frame: object, output_path: Path) -> PreviewArtifact:
        cv2 = _import_cv2()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        success = cv2.imwrite(str(output_path), frame)
        if not success:
            raise RuntimeError(f"Could not write preview frame to {output_path}")
        height, width = frame.shape[:2]
        return PreviewArtifact(
            output_path=output_path,
            width=width,
            height=height,
            notes=["preview frame written successfully"],
        )

    def window_supported(self) -> bool:
        if sys.platform.startswith("linux"):
            return bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
        return True

    def show_frame(self, frame: object, title: str = "deep-fake-camera preview", wait_ms: int = 0) -> int:
        if not self.window_supported():
            raise RuntimeError(
                "No graphical display detected. Set DISPLAY/WAYLAND_DISPLAY or run without --show-window."
            )
        if self._should_use_tk_window():
            try:
                return self._show_frame_tk(frame, title=title)
            except Exception:
                self._window_state = None
        cv2 = _import_cv2()
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        cv2.imshow(title, frame)
        return int(cv2.waitKey(max(1, wait_ms)))

    def close_window(self, title: str = "deep-fake-camera preview") -> None:
        if self._window_state is not None and self._window_state.backend == "tk":
            root = self._window_state.root
            self._window_state = None
            if root is not None:
                try:
                    root.destroy()
                except Exception:
                    pass
            return
        cv2 = _import_cv2()
        try:
            cv2.destroyWindow(title)
        except Exception:
            pass

    def close_all_windows(self) -> None:
        if self._window_state is not None and self._window_state.backend == "tk":
            self.close_window(self._window_state.title)
            return
        cv2 = _import_cv2()
        cv2.destroyAllWindows()

    def _should_use_tk_window(self) -> bool:
        return sys.platform.startswith("linux") and find_spec("tkinter") is not None

    def _show_frame_tk(self, frame: object, title: str) -> int:
        tk = _import_tkinter()
        state = self._window_state
        if state is None or state.backend != "tk" or state.title != title:
            root = tk.Tk()
            root.title(title)
            label = tk.Label(root)
            label.pack(fill="both", expand=True)
            state = PreviewWindowState(backend="tk", title=title, root=root, label=label)

            def on_keypress(event) -> None:
                key = getattr(event, "keysym", "")
                if key == "Escape":
                    state.last_key = 27
                elif key.lower() == "q":
                    state.last_key = ord("q")

            def on_close() -> None:
                state.last_key = 27
                try:
                    root.destroy()
                except Exception:
                    pass

            root.bind("<KeyPress>", on_keypress)
            root.protocol("WM_DELETE_WINDOW", on_close)
            self._window_state = state

        np = _import_numpy()
        rgb_frame = np.ascontiguousarray(frame[:, :, ::-1])
        height, width = rgb_frame.shape[:2]
        ppm_bytes = f"P6\n{width} {height}\n255\n".encode("ascii") + rgb_frame.tobytes()
        photo = tk.PhotoImage(data=ppm_bytes, format="PPM")
        state.label.configure(image=photo)
        state.photo = photo
        state.root.update_idletasks()
        state.root.update()
        key = state.last_key if state.last_key is not None else -1
        state.last_key = None
        return key


def _import_cv2():
    return import_optional_cv2()


def _import_numpy():
    try:
        import numpy as np  # type: ignore
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "NumPy is required for preview output. Install with `pip install -e .[cv]`."
        ) from exc
    return np


def _import_tkinter():
    try:
        import tkinter as tk
    except ImportError as exc:  # pragma: no cover - depends on local python build
        raise RuntimeError(
            "Tkinter is not available in this Python installation; rerun without --show-window or install Tk support."
        ) from exc
    return tk