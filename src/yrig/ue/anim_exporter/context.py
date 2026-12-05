from pathlib import Path

from maya import cmds

from . import config
from .models import FrameRange, PublishContext
from .utils import get_rig_namespaces


def get_timeline_frame_range() -> FrameRange:
    """Returns the visible playback range."""
    return FrameRange(
        start=int(cmds.playbackOptions(query=True, minTime=True)),
        end=int(cmds.playbackOptions(query=True, maxTime=True)),
    )


def get_pipeline_frame_range(
    publish_context: PublishContext | None = None,
) -> FrameRange:
    """Returns the frame range defined by the pipeline."""
    if publish_context is None:
        raise NotImplementedError(
            "No pipeline frame range is available."
        )

    return publish_context.frame_range


def get_default_frame_range(
    publish_context: PublishContext | None = None,
) -> FrameRange:
    """Determines the initial frame range for the tool."""
    if publish_context is not None:
        return get_pipeline_frame_range(publish_context)

    return get_timeline_frame_range()


def get_shot_name(
    publish_context: PublishContext | None = None,
) -> str:
    """Resolves the current shot name."""
    if publish_context is not None:
        return publish_context.shot_name

    scene = cmds.file(query=True, sceneName=True)

    if not isinstance(scene, str) or not scene:
        return ""

    return Path(scene).stem


def get_export_directory(
    publish_context: PublishContext | None = None,
) -> Path:
    """Resolves the animation publish directory."""
    if publish_context is not None:
        return publish_context.export_directory

    return config.EXPORT_DIRECTORY


def get_available_rigs() -> list[str]:
    """Returns valid rig asset names."""
    return config.AVAILABLE_RIGS


def get_available_rig_namespaces() -> list[str]:
    return get_rig_namespaces(get_available_rigs())