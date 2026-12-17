
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path

from ..metadata import ShotManifest
from ..models import PublishContext
from ..publisher import ExportJob


class BatchMode(str, Enum):
    MANIFEST_ONLY = "manifest_only"
    VERIFY_SETTINGS = "verify_settings"
    SCENE_INSPECTION = "scene_inspection"


class ConflictResolution(str, Enum):
    MANIFEST = "manifest"
    SCENE = "scene"
    SKIP = "skip"
    CANCEL = "cancel"


@dataclass
class BatchShot:
    name: str
    sequence: str
    scene_path: Path | None
    publish_context: PublishContext

    manifest: ShotManifest | None = None
    manifest_error: str | None = None

    enabled: bool = True

    @property
    def export_directory(self) -> Path:
        return self.publish_context.export_directory

    @property
    def characters(self) -> list[str]:
        if self.manifest is None:
            return []

        return sorted({
            animation.character
            for animation in self.manifest.animations
        })

    @property
    def has_scene(self) -> bool:
        return (
            self.scene_path is not None
            and self.scene_path.is_file()
        )

    @property
    def has_manifest(self) -> bool:
        return self.manifest is not None


@dataclass
class SettingsConflict:
    shot: str
    namespace: str

    manifest_jobs: list[ExportJob]
    scene_jobs: list[ExportJob]

    differences: list[str] = field(
        default_factory=list
    )


@dataclass
class BatchSettings:
    mode: BatchMode = BatchMode.VERIFY_SETTINGS

    characters: set[str] = field(
        default_factory=set
    )

    sequences: set[str] = field(
        default_factory=set
    )

    overwrite: bool = False


@dataclass
class BatchResult:
    shot: str

    exported: list[Path] = field(
        default_factory=list
    )

    skipped: bool = False
    error: str | None = None

    planned: list[Path] = field(
        default_factory=list
    )