"""Virtual camera output contract."""

from deep_fake_camera.core.config import OutputConfig


class VirtualCameraOutput:
    def __init__(self, config: OutputConfig) -> None:
        self.config = config

    def describe(self) -> str:
        return "virtual camera sink planned for Linux via pyvirtualcam"
