
"""Compare published and saved animation export jobs."""

from collections import defaultdict

from ..models import PublishContext
from ..publisher import (
    ExportJob,
    create_export_jobs,
)
from ..storage import load_settings

from .models import SettingsConflict


def group_jobs_by_namespace(
    jobs: list[ExportJob],
) -> dict[str, list[ExportJob]]:
    groups: dict[str, list[ExportJob]] = defaultdict(list)

    for job in jobs:
        groups[job.namespace].append(job)

    return dict(groups)


def get_job_settings(job: ExportJob) -> dict:
    """Return the effective settings of an export job."""

    return {
        "name": job.name,
        "character": job.character,
        "character_code": job.character_code,
        "namespace": job.namespace,
        "instance": job.instance,
        "subshot": job.subshot,
        "frame_start": job.frame_range.start,
        "frame_end": job.frame_range.end,
        "export_model": job.export_model,
        "export_start": job.export_start,
    }


def compare_jobs(
    manifest_jobs: list[ExportJob],
    scene_jobs: list[ExportJob],
) -> list[str]:
    """Compare the effective settings of two job lists."""

    manifest = {
        job.name.casefold(): job
        for job in manifest_jobs
    }

    scene = {
        job.name.casefold(): job
        for job in scene_jobs
    }

    differences: list[str] = []

    for key in sorted(manifest.keys() - scene.keys()):
        differences.append(
            f"{manifest[key].name}: "
            "Only present in manifest"
        )

    for key in sorted(scene.keys() - manifest.keys()):
        differences.append(
            f"{scene[key].name}: "
            "Only present in saved scene settings"
        )

    for key in sorted(manifest.keys() & scene.keys()):

        published = get_job_settings(manifest[key])
        saved = get_job_settings(scene[key])

        for field, manifest_value in published.items():

            scene_value = saved[field]

            if manifest_value != scene_value:
                differences.append(
                    f"{manifest[key].name} | {field}: "
                    f"{manifest_value!r} -> "
                    f"{scene_value!r}"
                )

    return differences


def get_scene_jobs(
    publish_context: PublishContext,
) -> list[ExportJob] | None:
    """Read export settings from the currently open scene."""

    settings = load_settings()

    if settings is None:
        return None

    return create_export_jobs(
        settings=settings,
        shot_name=publish_context.shot_name,
        export_directory=(
            publish_context.export_directory
        ),
        publish_context=publish_context,
    )


def find_conflicts(
    manifest_jobs: list[ExportJob],
    scene_jobs: list[ExportJob],
    shot_name: str,
) -> list[SettingsConflict]:
    """Compare namespaces represented by scene settings."""

    manifest_groups = group_jobs_by_namespace(
        manifest_jobs
    )

    scene_groups = group_jobs_by_namespace(
        scene_jobs
    )

    conflicts: list[SettingsConflict] = []

    for namespace, saved_jobs in scene_groups.items():

        published_jobs = manifest_groups.get(
            namespace,
            [],
        )

        differences = compare_jobs(
            manifest_jobs=published_jobs,
            scene_jobs=saved_jobs,
        )

        if differences:
            conflicts.append(
                SettingsConflict(
                    shot=shot_name,
                    namespace=namespace,
                    manifest_jobs=published_jobs,
                    scene_jobs=saved_jobs,
                    differences=differences,
                )
            )

    return conflicts
