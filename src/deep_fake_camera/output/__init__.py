"""Output package for preview, virtual camera, and streaming sinks."""

from .preview import LocalPreviewOutput, PreviewArtifact
from .rtmp import RtmpOutput
from .virtual_camera import VirtualCameraOutput

__all__ = [
	"LocalPreviewOutput",
	"PreviewArtifact",
	"RtmpOutput",
	"VirtualCameraOutput",
]
