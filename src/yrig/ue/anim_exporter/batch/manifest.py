
"""Discover and reconstruct previously published animations."""

from dataclasses import replace
from pathlib import Path

from ..metadata import (
    AnimationMetadata,
    ShotManifest,
    load_manifest,
)
from ..models import PublishContext
from ..naming import validate_name
from ..publisher import ExportJob

from .models import BatchShot


def create_manifest_job(
    metadata: AnimationMetadata,
    export_directory: Path,
    publish_context: PublishContext,
) -> ExportJob:
    """Reconstruct a job without opening its Maya scene."""

    metadata.frame_range.validate()

    validate_name(metadata.name)

    if metadata.shot != publish_context.shot_name:
        raise ValueError(
            f"Metadata belongs to another shot: "
            f"{metadata.shot}"
        )

    character_code = metadata.character_code

    if character_code is None:
        character = publish_context.characters.get(
            metadata.character
        )

        if character is not None:
            character_code = character.character_code

    if character_code is None:
        raise ValueError(
            f"No character code for {metadata.character!r}"
        )

    if not metadata.namespace:
        raise ValueError(
            f"No namespace for {metadata.name!r}"
        )

    return ExportJob(
        name=metadata.name,
        path=export_directory / metadata.filename,
        frame_range=replace(metadata.frame_range),
        namespace=metadata.namespace,
        export_model=metadata.export_model,
        shot_name=metadata.shot,
        character=metadata.character,
        character_code=character_code,
        subshot=metadata.subshot,
        instance=metadata.instance,
        export_start=metadata.export_start,
    )


def get_manifest_jobs(
    manifest: ShotManifest,
    publish_context: PublishContext,
    characters: set[str] | None = None,
) -> list[ExportJob]:
    """Create export jobs for the requested characters."""

    character_filter = {
        character.casefold()
        for character in (characters or set())
    }

    jobs: list[ExportJob] = []

    for metadata in manifest.animations:

        if (
            character_filter
            and metadata.character.casefold()
            not in character_filter
        ):
            continue

        jobs.append(
            create_manifest_job(
                metadata=metadata,
                export_directory=(
                    publish_context.export_directory
                ),
                publish_context=publish_context,
            )
        )

    return jobs


def refresh_manifest(shot: BatchShot) -> None:
    """Read a shot manifest without loading Maya."""

    shot.manifest = None
    shot.manifest_error = None

    try:
        manifest = load_manifest(
            shot.export_directory
        )

        if manifest.shot != shot.name:
            raise ValueError(
                "Manifest belongs to a different shot."
            )

        shot.manifest = manifest

    except (
        OSError,
        ValueError,
        KeyError,
        TypeError,
        AttributeError,
    ) as error:
        shot.manifest_error = str(error)


def filter_shots(
    shots: list[BatchShot],
    characters: set[str] | None = None,
    sequences: set[str] | None = None,
    manifest_only: bool = False,
) -> list[BatchShot]:
    """Filter production shots without opening scenes."""

    character_filter = {
        name.casefold()
        for name in (characters or set())
    }

    sequence_filter = {
        name.casefold()
        for name in (sequences or set())
    }

    results: list[BatchShot] = []

    for shot in shots:

        if not shot.enabled:
            continue

        if (
            sequence_filter
            and shot.sequence.casefold()
            not in sequence_filter
        ):
            continue

        if manifest_only:

            if shot.manifest is None:
                continue

            if character_filter:

                published_characters = {
                    name.casefold()
                    for name in shot.characters
                }

                if not (
                    character_filter
                    & published_characters
                ):
                    continue

        results.append(shot)

    return results
