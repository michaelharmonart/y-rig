from pathlib import Path
import re

from maya import cmds

from . import config
from .models import (
    CharacterInfo,
    FrameRange,
    PublishContext,
)
from .naming import resolve_character_code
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
    """Return the animation range supplied by the pipeline."""

    if publish_context is None:
        raise ValueError(
            "No pipeline frame range is available."
        )

    frame_range = publish_context.frame_range
    frame_range.validate()

    return FrameRange(
        start=frame_range.start,
        end=frame_range.end,
    )


def get_default_frame_range(
    publish_context: PublishContext | None = None,
) -> FrameRange:
    """Prefer the production range over Maya's playback range."""

    if publish_context is not None:
        return get_pipeline_frame_range(publish_context)

    return get_timeline_frame_range()


def get_default_frame_range(
    publish_context: PublishContext | None = None,
) -> FrameRange:
    """Prefer the production range over Maya's playback range."""

    if publish_context is not None:
        if publish_context.frame_range is not None:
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


def get_available_rigs(
    publish_context: PublishContext | None = None,
) -> list[str]:
    """Returns valid rig asset names."""

    if publish_context is not None:
        if publish_context.characters:
            return list(publish_context.characters)

    return config.AVAILABLE_RIGS


def get_available_rig_namespaces(
    publish_context: PublishContext | None = None,
) -> list[str]:
    return get_rig_namespaces(
        get_available_rigs(publish_context)
    )


def get_character_info(
    namespace: str,
    publish_context: PublishContext | None = None,
) -> CharacterInfo:
    """Resolve character identity and character code."""

    from yrig.ue.anim_export import resolve_rig_name

    if not namespace:
        raise ValueError("No rig namespace selected.")

    rig = resolve_rig_name(
        namespace=namespace,
        rigs=get_available_rigs(publish_context),
    )

    supplied = (
        publish_context.characters.get(rig)
        if publish_context is not None
        else None
    )

    return CharacterInfo(
        name=rig,
        character_code=resolve_character_code(
            character=rig,
            character_code=(
                supplied.character_code
                if supplied is not None
                else None
            ),
        ),
    )

def get_character_instance(
    namespace: str,
    character: str,
) -> str | None:
    """Resolve a rig instance identifier from its namespace."""

    namespace = namespace.strip(":")
    character = character.strip()

    if namespace.casefold() == character.casefold():
        return None

    # Standard Maya numbered namespaces:
    # thiago1, thiago2, guard1, etc.
    match = re.fullmatch(
        rf"{re.escape(character)}_?(\d+)",
        namespace,
        flags=re.IGNORECASE,
    )

    if match is not None:
        return f"{int(match.group(1)):02d}"

    # Support custom and nested namespaces.
    instance = namespace

    if instance.casefold().startswith(character.casefold()):
        instance = instance[len(character):]

    instance = re.sub(
        r"[^A-Za-z0-9_-]",
        "_",
        instance,
    ).strip("_-")

    if not instance:
        raise ValueError(
            f"Cannot resolve rig instance: {namespace!r}"
        )

    return instance.lower()