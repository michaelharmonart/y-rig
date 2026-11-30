from pxr import Usd, Vt

from yrig.deformer.core import set_weights


def apply_weight_map_from_prim(prim: Usd.Prim, deformer: str, input: str | int) -> None:
    weights_attr = prim.GetAttribute("weights")
    weights_array: Vt.FloatArray = weights_attr.Get()
    set_weights(str(deformer), input, weights_array)


def apply_deformer_weights_from_prim(stage: Usd.Stage, prim: Usd.Prim, deformer: str) -> None:
    weight_maps_rel = prim.GetRelationship("weightMaps")
    weight_map_paths = weight_maps_rel.GetForwardedTargets()
    for index, path in enumerate(weight_map_paths):
        weight_map = stage.GetPrimAtPath(path)
        apply_weight_map_from_prim(weight_map, deformer, index)
