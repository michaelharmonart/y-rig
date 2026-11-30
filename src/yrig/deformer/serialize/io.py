import logging
from collections.abc import Iterable
from pathlib import Path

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


def import_deformer_weights_layer(deformer: str, layer_paths: Path | Iterable[Path]) -> None:
    stage = compose_layers(layer_paths)
    for prim in stage.Traverse():
        if (prim.GetTypeName() == "Deformer") or prim.IsA("Deformer"):
            apply_deformer_weights_from_prim(stage, prim, deformer)
    log.info(f"Deformer weight data imported from {layer_paths}")
