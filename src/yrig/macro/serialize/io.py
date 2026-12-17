import logging
from collections.abc import Iterable
from pathlib import Path

from yrig.io import confirm_overwrite
from yrig.maya_api.node.anim_curve import AnimCurveNode
from yrig.usd import compose_layers
from yrig.usd.compose import create_export_stage

from .apply import apply_scene_driven_keys_data
from .get import define_prim_from_scene_driven_keys

log = logging.getLogger(__name__)


def export_driven_key_layer(
    filepath: Path, base_layer_paths: Iterable[Path] | None = None, *, force: bool = False
) -> bool:

    stage = create_export_stage(base_layer_paths)
    root = define_prim_from_scene_driven_keys(stage, "/driven_keys")
    to_export = stage.GetEditTarget().GetLayer()
    if stage.GetDefaultPrim() != root:
        to_export.defaultPrim = root.GetName()
    if to_export.empty:
        log.info(
            f"No driven key changes to export. No file written to {filepath}",
        )
        return False
    if not confirm_overwrite(filepath, force):
        return False
    to_export.Export(str(filepath), args={"format": "usda"})
    log.info(f"Driven keys data exported to {filepath}")
    return True


def import_driven_key_layers(layer_paths: Path | Iterable[Path]) -> list[AnimCurveNode]:
    stage = compose_layers(layer_paths)
    anim_curves = apply_scene_driven_keys_data(stage)
    log.info(f"Driven keys data imported from {layer_paths}")
    return anim_curves
