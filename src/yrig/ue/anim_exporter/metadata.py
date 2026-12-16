
"""Metadata for published FBX animations."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .models import FrameRange


SCHEMA_VERSION = 1


@dataclass(frozen=True)
class AnimationMetadata:
    name: str
    character: str
    namespace: str
    shot: str
    frame_range: FrameRange

    export_start: int = 0
    export_model: bool = False
    schema_version: int = SCHEMA_VERSION

    character_code: str | None = None
    subshot: str | None = None
    instance: str | None = None

    @property
    def duration_frames(self) -> int:
        return self.frame_range.end - self.frame_range.start + 1


def get_metadata_path(fbx_path: Path) -> Path:
    """Return the metadata path associated with an FBX."""
    return fbx_path.with_suffix(".json")


def save_metadata(
    fbx_path: Path,
    metadata: AnimationMetadata,
) -> Path:
    """Save metadata alongside a published FBX."""

    metadata.frame_range.validate()

    path = get_metadata_path(fbx_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    temporary_path = path.with_suffix(".json.tmp")

    temporary_path.write_text(
        json.dumps(asdict(metadata), indent=4) + "\n",
        encoding="utf-8",
    )

    temporary_path.replace(path)

    return path


def load_metadata(fbx_path: Path) -> AnimationMetadata:
    """Load metadata associated with a published FBX."""

    path = get_metadata_path(fbx_path)

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported animation metadata version: {path}"
        )

    data["frame_range"] = FrameRange(
        **data["frame_range"]
    )

    metadata = AnimationMetadata(**data)
    metadata.frame_range.validate()

    return metadata
