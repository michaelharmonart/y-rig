"""Shot-level metadata for published FBX animations."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from tempfile import NamedTemporaryFile

from .models import FrameRange


SCHEMA_VERSION = 1
MANIFEST_FILENAME = "manifest.json"


@dataclass(frozen=True)
class AnimationMetadata:
    """Metadata describing an individual animation FBX."""

    name: str
    character: str
    namespace: str
    shot: str
    frame_range: FrameRange

    export_start: int = 0
    export_model: bool = False

    character_code: str | None = None
    subshot: str | None = None
    instance: str | None = None

    @property
    def filename(self) -> str:
        return f"{self.name}.fbx"

    @property
    def duration_frames(self) -> int:
        return self.frame_range.end - self.frame_range.start + 1


@dataclass
class ShotManifest:
    """All published animations belonging to a production shot."""

    shot: str

    animations: list[AnimationMetadata] = field(
        default_factory=list
    )

    schema_version: int = SCHEMA_VERSION

    def get_animation(
        self,
        name: str,
    ) -> AnimationMetadata | None:
        """Find an animation by its published name."""

        key = name.casefold()

        for animation in self.animations:
            if animation.name.casefold() == key:
                return animation

        return None

    def upsert_animation(
        self,
        metadata: AnimationMetadata,
    ) -> None:
        """Insert or replace an animation."""

        metadata.frame_range.validate()

        if metadata.shot != self.shot:
            raise ValueError(
                f"Animation belongs to shot {metadata.shot!r}, "
                f"not {self.shot!r}."
            )

        existing = self.get_animation(metadata.name)

        if existing is not None:
            if (
                existing.character != metadata.character
                or existing.namespace != metadata.namespace
                or existing.instance != metadata.instance
            ):
                raise ValueError(
                    f"Animation name collision: {metadata.name!r} "
                    "belongs to a different rig."
                )

            self.animations.remove(existing)

        self.animations.append(metadata)

        self.animations.sort(
            key=lambda animation: animation.name.casefold()
        )

    def remove_animation(self, name: str) -> None:
        """Remove an animation entry without deleting its FBX."""

        key = name.casefold()

        self.animations = [
            animation
            for animation in self.animations
            if animation.name.casefold() != key
        ]

    def validate(self) -> None:
        """Validate the manifest and all animation entries."""

        names: set[str] = set()

        for animation in self.animations:
            animation.frame_range.validate()

            if animation.shot != self.shot:
                raise ValueError(
                    f"Animation {animation.name!r} "
                    "belongs to a different shot."
                )

            key = animation.name.casefold()

            if key in names:
                raise ValueError(
                    f"Duplicate animation: {animation.name!r}"
                )

            names.add(key)


def get_manifest_path(export_directory: Path) -> Path:
    """Return the shot manifest path."""

    return export_directory / MANIFEST_FILENAME


def load_manifest(
    export_directory: Path,
    shot: str | None = None,
) -> ShotManifest:
    """Load a shot manifest or create an empty one."""

    path = get_manifest_path(export_directory)

    if not path.exists():
        if shot is None:
            raise FileNotFoundError(path)

        return ShotManifest(shot=shot)

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    if data.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported manifest version: {path}"
        )

    animations: list[AnimationMetadata] = []

    for entry in data["animations"]:
        entry = dict(entry)

        entry["frame_range"] = FrameRange(
            **entry["frame_range"]
        )

        animations.append(
            AnimationMetadata(**entry)
        )

    manifest = ShotManifest(
        shot=data["shot"],
        animations=animations,
        schema_version=data["schema_version"],
    )

    if shot is not None and manifest.shot != shot:
        raise ValueError(
            f"Manifest belongs to shot {manifest.shot!r}, "
            f"not {shot!r}."
        )

    manifest.validate()

    return manifest


def save_manifest(
    export_directory: Path,
    manifest: ShotManifest,
) -> Path:
    """Atomically save the shot manifest."""

    manifest.validate()

    path = get_manifest_path(export_directory)

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_path: Path | None = None

    try:
        with NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            suffix=".tmp",
            delete=False,
        ) as temporary_file:

            temporary_path = Path(temporary_file.name)

            json.dump(
                asdict(manifest),
                temporary_file,
                indent=4,
            )

            temporary_file.write("\n")

        temporary_path.replace(path)

    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)

    return path