import logging
from collections.abc import Iterable
from pathlib import Path

from pxr import Sdf

from yrig.io import confirm_overwrite
from yrig.maya_api.node import PoseInterpolatorNode
from yrig.usd import compose_layers
from yrig.usd.compose import create_export_stage

from .apply import import_pose_interpolator_directory_contents_from_prim
from .get import define_prim_from_pose_interpolator_directory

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

    stage = create_export_stage(base_layer_paths)
    root = define_prim_from_pose_interpolator_directory(
        stage,
        "/pose_interpolators",
        directories=directories,
        pose_interpolators=pose_interpolators,
    )
    to_export = stage.GetEditTarget().GetLayer()
    if stage.GetDefaultPrim() != root:
        to_export.defaultPrim = root.GetName()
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
