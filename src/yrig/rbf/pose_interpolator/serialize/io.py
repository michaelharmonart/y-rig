import logging
from collections.abc import Iterable
from pathlib import Path

from pxr import Sdf

from yrig.io import confirm_overwrite
from yrig.io.json import export_json, load_json
from yrig.maya_api.node import PoseInterpolatorNode
from yrig.usd import compose_layers
from yrig.usd.diff import generate_delta_layer

from .apply import (
    apply_pose_interpolator_directory_data,
    import_pose_interpolator_directory_contents_from_prim,
)
from .data import PoseInterpolatorFileData
from .get import (
    get_pose_interpolator_directory_data,
    get_pose_interpolators_layer_data,
)

log = logging.getLogger(__name__)


def export_pose_interpolator_layer(
    filepath: Path,
    base_layer_paths: Iterable[Path] | None = None,
    *,
    directories: Iterable[str] | None = None,
    pose_interpolators: Iterable[str] | None = None,
    force: bool = False,
) -> bool:
    """Export selected pose-interpolator data to a usd layer.

    Directory selections include all descendants. Interpolator selections accept
    shape or transform names. Ancestor directories are retained for both.
    Omit both filters to export everything, or pass empty lists for an empty root.
    Returns False if overwrite confirmation is declined.
    """

    pose_interpolators_data = get_pose_interpolators_layer_data(directories, pose_interpolators)
    to_export = pose_interpolators_data
    if base_layer_paths is not None:
        base_stage = compose_layers(base_layer_paths)
        base_layer = base_stage.Flatten()
        over_data = generate_delta_layer(base_layer, pose_interpolators_data)
        to_export = over_data
    if to_export.empty:
        log.info(
            f"No poseInterpolator changes to export. No file written to {filepath}",
        )
        return False
    if not confirm_overwrite(filepath, force):
        return False
    to_export.Export(str(filepath), args={"format": "usda"})
    log.info(f"poseInterpolator data exported to {filepath}")
    return True


def import_pose_interpolator_layers(
    layer_paths: Path | Iterable[Path],
    prim_paths: Iterable[str | Sdf.Path] | None = None,
    parent: str | None = None,
    create_folders: bool = True,
) -> list[tuple[str, PoseInterpolatorNode]]:
    stage = compose_layers(layer_paths, prim_paths)
    pose_interpolators = import_pose_interpolator_directory_contents_from_prim(
        None, stage.GetPrimAtPath("/pose_interpolators"), 0, parent, create_folders
    )
    log.info(f"poseInterpolator data imported from {layer_paths}")
    return pose_interpolators


def import_pose_file(
    filepath: Path,
    *,
    directories: Iterable[str] | None = None,
    pose_interpolators: Iterable[str] | None = None,
    parent_directory: str | None = None,
    create_folders: bool = True,
    parent: str | None = None,
) -> None:
    """
    Import poseInterpolator data from a `.ypose` file.

    Args:
        filepath: Source `.ypose` file containing serialized poseInterpolator data.
        directories: Specify poseInterpolator directories to import.
        pose_interpolators: Specify poseInterpolator names to import.
    """
    data = load_json(filepath, PoseInterpolatorFileData)
    apply_pose_interpolator_directory_data(
        data.directory,
        directories=directories,
        pose_interpolators=pose_interpolators,
        parent_directory=parent_directory,
        create_folders=create_folders,
        parent=parent,
    )
    log.info(f"Imported pose file from {filepath}")


def export_pose_file(
    filepath: Path,
    *,
    directories: Iterable[str] | None = None,
    pose_interpolators: Iterable[str] | None = None,
    force: bool = False,
) -> bool:
    """
    Export poseInterpolator data to a `.ypose` file.

    Args:
        filepath: Destination `.ypose` file.

        directories: Specify poseInterpolator directories to import.
        pose_interpolators: Specify poseInterpolator names to export.
        parent_directory: Parent directory for the specified directories and poseInterpolators,
            or the directory to parent the entire imported structure on if neither are specified.
        force: Whether to overwrite an existing file without confirmation.

    Returns:
        ``True`` if the file exported, or ``False``
        if the export was cancelled."""
    if filepath.suffix != ".ypose":
        raise ValueError("Pose Interpolator files should use the .ypose extension.")
    if not confirm_overwrite(filepath, force):
        return False
    directory_data = get_pose_interpolator_directory_data(
        directories=directories, pose_interpolators=pose_interpolators
    )
    file_data = PoseInterpolatorFileData(directory=directory_data)
    export_json(filepath, file_data, compact=False)
    log.info(f"Exported pose file to {filepath}")
    return True
