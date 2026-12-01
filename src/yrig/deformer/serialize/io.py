import logging
from collections.abc import Callable, Iterable
from pathlib import Path

from maya import cmds
from pxr import Sdf, Usd

from yrig.deformer.serialize.apply import apply_deformer_weights_from_prim
from yrig.deformer.serialize.get import get_deformer_weights_data
from yrig.io import confirm_overwrite
from yrig.maya_api.node import WeightGeometryFilterNode
from yrig.usd import compose_layers
from yrig.usd.diff import generate_delta_layer

log = logging.getLogger(__name__)


def export_deformer_weights_layer(
    deformer: WeightGeometryFilterNode | str,
    filepath: Path,
    base_layer_paths: Iterable[Path] | None = None,
    *,
    force: bool = False,
) -> bool:

    deformer_weights_data = get_deformer_weights_data(deformer)
    to_export = deformer_weights_data
    if base_layer_paths is not None:
        base_stage = compose_layers(base_layer_paths)
        base_layer = base_stage.Flatten()
        over_data = generate_delta_layer(base_layer, deformer_weights_data)
        to_export = over_data
    if not confirm_overwrite(filepath, force):
        return False
    to_export.Export(str(filepath), args={"format": "usda"})
    log.info(f"Deformer weight data exported to {filepath}")
    return True


def _is_deformer_prim(prim: Usd.Prim) -> bool:
    return (prim.GetTypeName() == "Deformer") or prim.IsA("Deformer")


def import_deformer_weights_layer(
    layer_paths: Path | Iterable[Path],
    root_paths: Iterable[Sdf.Path] | Sdf.Path | None = None,
    *,
    map_path_to_deformer: Callable[[Sdf.Path], str] | None = None,
) -> None:
    if root_paths is None:
        resolved_root_paths = [Sdf.Path.absoluteRootPath]
    elif isinstance(root_paths, Sdf.Path):
        resolved_root_paths = [root_paths]
    else:
        resolved_root_paths = root_paths
    stage = compose_layers(layer_paths)
    root_prims = {stage.GetPrimAtPath(root) for root in resolved_root_paths}
    selected_prims = {prim for root in root_prims for prim in Usd.PrimRange(root)}
    deformer_prims = {prim for prim in selected_prims if _is_deformer_prim(prim)}
    for deformer_prim in deformer_prims:
        deformer = (
            map_path_to_deformer(deformer_prim.GetPath())
            if map_path_to_deformer is not None
            else deformer_prim.GetName()
        )
        if not cmds.objExists(deformer):
            raise RuntimeError(f"No deformer could be found in the scene for {deformer_prim}")
        apply_deformer_weights_from_prim(stage, deformer_prim, deformer)
    log.info(f"Deformer weight data imported from {layer_paths}")
