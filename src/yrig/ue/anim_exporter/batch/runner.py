
"""Execute batch animation publishes."""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path

from maya import cmds

from ..context import (
    get_available_rig_namespaces,
    get_character_info,
)
from ..publisher import ExportJob, publish_jobs

from .comparison import (
    compare_jobs,
    get_scene_jobs,
    group_jobs_by_namespace,
)
from .manifest import (
    filter_shots,
    get_manifest_jobs,
    refresh_manifest,
)
from .models import (
    BatchMode,
    BatchResult,
    BatchSettings,
    BatchShot,
    ConflictResolution,
    SettingsConflict,
)

log = logging.getLogger(__name__)


ConflictCallback = Callable[
    [SettingsConflict],
    ConflictResolution,
]

ProgressCallback = Callable[
    [int, int, str],
    None,
]

CancelCallback = Callable[[], bool]


class BatchCancelled(Exception):
    """Raised when the user cancels the batch."""



def resolve_shot_jobs(
    shot: BatchShot,
    settings: BatchSettings,
    resolve_conflict: ConflictCallback,
) -> list[ExportJob]:
    """Resolve which animation jobs should be published."""

    if shot.manifest is None and shot.manifest_error:
        manifest_path = (
            shot.export_directory / "manifest.json"
        )

        if manifest_path.exists():
            raise ValueError(
                f"Invalid manifest: {shot.manifest_error}"
            )

    manifest_jobs = (
        get_manifest_jobs(
            manifest=shot.manifest,
            publish_context=shot.publish_context,
            characters=settings.characters,
        )
        if shot.manifest is not None
        else []
    )

    if settings.mode == BatchMode.MANIFEST_ONLY:
        return manifest_jobs

    scene_jobs = get_scene_jobs(
        shot.publish_context
    ) or []

    character_filter = {
        name.casefold()
        for name in settings.characters
    }

    if character_filter:
        scene_jobs = [
            job
            for job in scene_jobs
            if job.character.casefold()
            in character_filter
        ]

    manifest_groups = group_jobs_by_namespace(
        manifest_jobs
    )

    scene_groups = group_jobs_by_namespace(
        scene_jobs
    )

    namespaces = sorted(
        manifest_groups.keys()
        | scene_groups.keys()
    )

    resolved_jobs: list[ExportJob] = []

    for namespace in namespaces:

        published = manifest_groups.get(
            namespace, []
        )

        saved = scene_groups.get(
            namespace, []
        )

        differences = compare_jobs(
            manifest_jobs=published,
            scene_jobs=saved,
        )

        if not differences:
            resolved_jobs.extend(published)
            continue

        if not saved:
            differences.insert(
                0,
                "No saved settings for this namespace.",
            )

        if not published:
            differences.insert(
                0,
                "No published settings for this namespace.",
            )

        conflict = SettingsConflict(
            shot=shot.name,
            namespace=namespace,
            manifest_jobs=published,
            scene_jobs=saved,
            differences=differences,
        )

        resolution = resolve_conflict(conflict)

        if resolution == ConflictResolution.CANCEL:
            raise BatchCancelled()

        if resolution == ConflictResolution.SKIP:
            continue

        if resolution == ConflictResolution.MANIFEST:

            if not published:
                raise ValueError(
                    "Manifest settings are unavailable."
                )

            resolved_jobs.extend(published)

        elif resolution == ConflictResolution.SCENE:

            if not saved:
                raise ValueError(
                    "Scene settings are unavailable."
                )

            resolved_jobs.extend(saved)

        else:
            raise ValueError(
                f"Invalid conflict resolution: {resolution}"
            )

    return resolved_jobs


def validate_scene_jobs(
    jobs: list[ExportJob],
    shot: BatchShot,
) -> None:
    """Verify that export jobs target valid scene rigs."""

    namespaces = {
        namespace.strip(":")
        for namespace in get_available_rig_namespaces(
            shot.publish_context
        )
    }

    checked: set[tuple[str, str]] = set()

    for job in jobs:

        namespace = job.namespace.strip(":")

        key = (job.character, namespace)

        if key in checked:
            continue

        if namespace not in namespaces:
            raise ValueError(
                f"Rig namespace not found: {namespace!r}"
            )

        character = get_character_info(
            namespace=job.namespace,
            publish_context=shot.publish_context,
        )

        if character.name != job.character:
            raise ValueError(
                f"Rig mismatch for {namespace!r}: "
                f"expected {job.character!r}, "
                f"found {character.name!r}"
            )

        checked.add(key)



def publish_shot(
    shot: BatchShot,
    settings: BatchSettings,
    resolve_conflict: ConflictCallback,
    dry_run: bool = True,
) -> BatchResult:
    """Open and process one animation scene."""

    result = BatchResult(shot=shot.name)

    if not shot.has_scene:
        result.skipped = True
        result.error = "Animation scene not found."
        return result

    refresh_manifest(shot)

    # Avoid opening scenes that cannot contain
    # eligible manifest jobs.
    if settings.mode == BatchMode.MANIFEST_ONLY:

        eligible = filter_shots(
            shots=[shot],
            characters=settings.characters,
            sequences=settings.sequences,
            manifest_only=True,
        )

        if not eligible:
            result.skipped = True
            result.error = (
                shot.manifest_error
                or "No matching manifest animations."
            )
            return result

    try:
        cmds.file(
            str(shot.scene_path),
            open=True,
            force=True,
        )

        jobs = resolve_shot_jobs(
            shot=shot,
            settings=settings,
            resolve_conflict=resolve_conflict,
        )

        if not jobs:
            result.skipped = True
            return result

        validate_scene_jobs(jobs, shot)
        result.planned = [job.path for job in jobs]

        if dry_run:
            for job in jobs:
                log.info(
                    "[DRY RUN] %s -> %s",
                    job.namespace,
                    job.path,
                )

            return result

        result.exported = publish_jobs(
            jobs=jobs,
            shot_name=shot.name,
            export_directory=shot.export_directory,
            overwrite=settings.overwrite,
        )

    except BatchCancelled:
        raise

    except Exception as error:
        log.exception(
            "Failed to publish shot %s",
            shot.name,
        )

        result.error = str(error)

    return result


def run_batch(
    shots: list[BatchShot],
    settings: BatchSettings,
    resolve_conflict: ConflictCallback,
    on_progress: ProgressCallback | None = None,
    is_cancelled: CancelCallback | None = None,
    dry_run: bool = True,
    allow_unsaved: bool = False,
) -> list[BatchResult]:
    """Process selected shots and restore the original scene."""

    if cmds.file(query=True, modified=True) and not allow_unsaved:
        raise RuntimeError(
            "The current Maya scene has unsaved changes. "
            "Save your work before running a batch."
        )

    original_scene = cmds.file(
        query=True,
        sceneName=True,
    )

    if original_scene and not Path(
        original_scene
    ).is_file():
        raise RuntimeError(
            "The original scene cannot be reopened."
        )

    selected = filter_shots(
        shots=shots,
        characters=settings.characters,
        sequences=settings.sequences,
        manifest_only=False,
    )

    results: list[BatchResult] = []

    total = len(selected)

    if not total:
        return results

    try:
        for index, shot in enumerate(selected):

            if is_cancelled and is_cancelled():
                break

            if on_progress:
                on_progress(
                    index,
                    total,
                    shot.name,
                )

            try:
                result = publish_shot(
                    shot=shot,
                    settings=settings,
                    resolve_conflict=resolve_conflict,
                    dry_run=dry_run,
                )

            except BatchCancelled:
                log.info("Batch publishing cancelled.")
                break

            results.append(result)

            if result.error:
                log.warning(
                    "[%s] %s: %s",
                    "SKIPPED" if result.skipped else "FAILED",
                    shot.name,
                    result.error,
                )

            elif result.skipped:
                log.info(
                    "[SKIPPED] %s",
                    shot.name,
                )

            else:
                log.info(
                    "[%s] %s",
                    "DRY RUN" if dry_run else "OK",
                    shot.name,
                )

    finally:
        if original_scene:
            cmds.file(
                original_scene,
                open=True,
                force=True,
            )
        else:
            cmds.file(
                new=True,
                force=True,
            )

    if on_progress:
        on_progress(
            len(results),
            total,
            "Finished",
        )
    

    return results
