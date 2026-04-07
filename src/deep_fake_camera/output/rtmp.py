"""RTMP output contract."""

from deep_fake_camera.core.config import OutputConfig


class RtmpOutput:
    def __init__(self, config: OutputConfig) -> None:
        self.config = config

    def describe(self) -> str:
        target = self.config.stream_url or "<unset>"
        return f"RTMP sink planned for future implementation (target={target})"
