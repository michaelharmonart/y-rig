from dataclasses import dataclass
from pathlib import Path

from .context import get_character_info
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

from .metadata import (
    AnimationMetadata,
    get_metadata_path,
    save_metadata,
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



def export_animation(job: ExportJob) -> None:
    """Export an animation and its accompanying metadata."""

    from yrig.ue.anim_export import publish_rig_animation

    job.path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    metadata = AnimationMetadata(
        name=job.name,
        character=job.character,
        character_code=job.character_code,
        namespace=job.namespace,
        shot=job.shot_name,
        subshot=job.subshot,
        frame_range=job.frame_range,
        export_start=0,
        export_model=job.export_model,
    )

    get_metadata_path(job.path).unlink(missing_ok=True)

    publish_rig_animation(
        path=job.path,
        rig=job.character,
        namespace=job.namespace,
        frame_range=job.frame_range.as_tuple(),
        export_model=job.export_model,
        export_start=metadata.export_start,
    )

    if not job.path.is_file():
        raise RuntimeError(
            f"Animation FBX was not created: {job.path}"
        )

    save_metadata(
        fbx_path=job.path,
        metadata=metadata,
    )



def publish_animations(
    settings: AnimationSettings,
    shot_name: str,
    export_directory: Path,
    overwrite: bool = False,
    publish_context: PublishContext | None = None,
) -> list[Path]:

    jobs = create_export_jobs(
        settings=settings,
        shot_name=shot_name,
        export_directory=export_directory,
        publish_context=publish_context,
    )

    if not overwrite:
        existing = [
            str(path)
            for job in jobs
            for path in (
                job.path,
                get_metadata_path(job.path),
            )
            if path.exists()
        ]

        if existing:
            raise FileExistsError(
                "The following publish files already exist:\n"
                + "\n".join(existing)
            )

    exported_paths: list[Path] = []

    for job in jobs:
        export_animation(job)
        exported_paths.append(job.path)

    save_settings(settings)

    return exported_paths