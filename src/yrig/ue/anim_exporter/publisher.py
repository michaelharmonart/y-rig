from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

from .context import (
    get_character_info,
    get_character_instance,
)
from .models import (
    AnimationSettings,
    FrameRange,
    PublishContext,
)
from .naming import (
    resolve_animation_name,
    resolve_base_name,
    validate_name,
)
from .storage import save_settings
from .locking import publish_lock
from .metadata import (
    AnimationMetadata,
    load_manifest,
    save_manifest,
)


@dataclass
class ExportJob:
    name: str
    path: Path
    frame_range: FrameRange
    namespace: str
    export_model: bool
    shot_name: str

    character: str
    character_code: str
    subshot: str | None = None
    instance: str | None = None

    export_start: int = 0

def create_animation_metadata(
    job: ExportJob,
) -> AnimationMetadata:
    """Create metadata describing an export job."""

    return AnimationMetadata(
        name=job.name,
        character=job.character,
        character_code=job.character_code,
        namespace=job.namespace,
        shot=job.shot_name,
        subshot=job.subshot,
        instance=job.instance,
        frame_range=job.frame_range,
        export_start=job.export_start,
        export_model=job.export_model,
    )

def create_export_jobs(
    settings: AnimationSettings,
    shot_name: str,
    export_directory: Path,
    publish_context: PublishContext | None = None,
) -> list[ExportJob]:

    if not settings.namespace:
        raise ValueError("No rig namespace selected.")

    character = get_character_info(
        namespace=settings.namespace,
        publish_context=publish_context,
    )

    character_code = character.character_code

    if character_code is None:
        raise ValueError("No character code resolved.")
    
    instance = get_character_instance(
        namespace=settings.namespace,
        character=character.name,
    )

    base_name = resolve_base_name(
        shot_name=shot_name,
        settings=settings,
    )

    jobs: list[ExportJob] = []

    def add_job(
        frame_range: FrameRange,
        suffix: str = "",
    ) -> None:

        frame_range.validate()

        name = resolve_animation_name(
            base_name=base_name,
            suffix=suffix,
            character_code=character_code,
            instance=instance,
        )

        jobs.append(
            ExportJob(
                name=name,
                path=export_directory / f"{name}.fbx",
                frame_range=frame_range,
                namespace=settings.namespace,
                export_model=settings.export_model,
                shot_name=shot_name,
                character=character.name,
                character_code=character_code,
                subshot=suffix or None,
                instance=instance,
            )
        )

    if settings.export_full:
        add_job(
            frame_range=settings.frame_range,
        )

    for sequence in settings.sequences:
        if not sequence.enabled:
            continue

        add_job(
            frame_range=sequence.frame_range,
            suffix=validate_name(sequence.suffix),
        )

    if not jobs:
        raise ValueError("No animations selected for export.")

    names = [job.name.casefold() for job in jobs]

    if len(names) != len(set(names)):
        raise ValueError("Duplicate animation export names.")

    return jobs



def export_animation(
    job: ExportJob,
    metadata: AnimationMetadata,
    destination: Path,
) -> None:
    """Export an individual animation FBX."""

    from yrig.ue.anim_export import publish_rig_animation

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    publish_rig_animation(
        path=destination,
        rig=job.character,
        namespace=job.namespace,
        frame_range=job.frame_range.as_tuple(),
        export_model=job.export_model,
        export_start=metadata.export_start,
    )

    if not destination.is_file():
        raise RuntimeError(
            f"Animation FBX was not created: {destination}"
        )

    if destination.stat().st_size == 0:
        raise RuntimeError(
            f"Animation FBX is empty: {destination}"
        )

def get_existing_exports(
    jobs: list[ExportJob],
    export_directory: Path,
    shot_name: str,
) -> list[Path]:
    """Find existing FBXs or registered animations."""

    manifest = load_manifest(
        export_directory,
        shot_name,
    )

    existing: list[Path] = []

    existing_files = {
        path.name.casefold(): path
        for path in export_directory.iterdir()
        if path.is_file()
    } if export_directory.is_dir() else {}

    for job in jobs:
        existing_path = existing_files.get(
            job.path.name.casefold()
        )

        if existing_path is not None:
            existing.append(existing_path)

        elif manifest.get_animation(job.name) is not None:
            existing.append(job.path)

    return existing



def publish_jobs(
    jobs: list[ExportJob],
    shot_name: str,
    export_directory: Path,
    overwrite: bool = False,
) -> list[Path]:

    if not jobs:
        return []

    names = set()

    for job in jobs:
        job.frame_range.validate()

        validate_name(job.name)

        if job.shot_name != shot_name:
            raise ValueError(
                f"Export job belongs to a different shot: "
                f"{job.shot_name}"
            )

        expected_path = export_directory / f"{job.name}.fbx"

        if job.path.resolve() != expected_path.resolve():
            raise ValueError(
                f"Invalid export destination: {job.path}"
            )

        key = job.name.casefold()

        if key in names:
            raise ValueError(
                f"Duplicate animation export: {job.name}"
            )

        names.add(key)

    exported_paths: list[Path] = []

    with publish_lock(export_directory):

        manifest = load_manifest(
            export_directory,
            shot_name,
        )

        existing = get_existing_exports(
            jobs,
            export_directory,
            shot_name,
        )

        if existing and not overwrite:
            raise FileExistsError(
                "The following animations already exist:\n"
                + "\n".join(str(path) for path in existing)
            )

        metadata_entries = [
            create_animation_metadata(job)
            for job in jobs
        ]

        # Validate ownership before exporting any animations.
        for job, metadata in zip(jobs, metadata_entries):

            previous = manifest.get_animation(
                metadata.name
            )

            if previous is not None:
                if (
                    previous.character != metadata.character
                    or previous.namespace != metadata.namespace
                    or previous.instance != metadata.instance
                ):
                    raise ValueError(
                        f"Animation name collision: "
                        f"{metadata.name!r} belongs to "
                        f"{previous.namespace!r}."
                    )

                if previous.name != metadata.name:
                    raise ValueError(
                        "Animation names differ only by case: "
                        f"{previous.name!r}, {metadata.name!r}"
                    )

            # Protect against case-only filesystem collisions.
            for path in existing:
                if (
                    path.name.casefold()
                    == job.path.name.casefold()
                    and path.name != job.path.name
                ):
                    raise ValueError(
                        f"Filename case collision: {path.name!r}"
                    )

        for job, metadata in zip(jobs, metadata_entries):

            # Stage the export before replacing a published FBX.
            with TemporaryDirectory(
                prefix=".export_",
                dir=export_directory,
            ) as temporary_directory:

                temporary_path = (
                    Path(temporary_directory)
                    / job.path.name
                )

                export_animation(
                    job=job,
                    metadata=metadata,
                    destination=temporary_path,
                )

                # Invalidate the previous entry before replacing
                # the FBX so stale metadata cannot survive a
                # failed finalization.
                if manifest.get_animation(job.name) is not None:
                    manifest.remove_animation(job.name)

                    save_manifest(
                        export_directory,
                        manifest,
                    )

                temporary_path.replace(job.path)

                manifest.upsert_animation(metadata)

                save_manifest(
                    export_directory,
                    manifest,
                )

            exported_paths.append(job.path)

    return exported_paths


def publish_animations(
    settings: AnimationSettings,
    shot_name: str,
    export_directory: Path,
    overwrite: bool = False,
    publish_context: PublishContext | None = None,
) -> list[Path]:
    """Publish animations from interactive scene settings."""

    jobs = create_export_jobs(
        settings=settings,
        shot_name=shot_name,
        export_directory=export_directory,
        publish_context=publish_context,
    )

    exported_paths = publish_jobs(
        jobs=jobs,
        shot_name=shot_name,
        export_directory=export_directory,
        overwrite=overwrite,
    )

    save_settings(settings)

    return exported_paths