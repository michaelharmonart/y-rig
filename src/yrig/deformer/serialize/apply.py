import numpy as np
from pxr import Usd, Vt

from yrig.deformer.core import set_weights


def apply_weight_map_from_prim(prim: Usd.Prim, deformer: str, input: str | int) -> None:
    weights_attr = prim.GetAttribute("weights")
    weights: Vt.FloatArray = weights_attr.Get()

    point_indices_attr = prim.GetAttribute("pointIndices")
    if point_indices_attr and point_indices_attr.HasAuthoredValue():
        point_count_attr = prim.GetAttribute("pointCount")
        point_count: int = point_count_attr.Get()
        point_indices: Vt.IntArray = point_indices_attr.Get()
        point_indices_array = np.array(point_indices)

        weights_array = np.array(weights)
        dense_weights_array = np.zeros(point_count)
        dense_weights_array[point_indices_array] = weights_array
        dense_weights: Vt.FloatArray = Vt.FloatArray.FromNumpy(dense_weights_array)
    else:
        dense_weights = weights
    set_weights(str(deformer), input, dense_weights)


def apply_deformer_weights_from_prim(stage: Usd.Stage, prim: Usd.Prim, deformer: str) -> None:
    weight_maps_rel = prim.GetRelationship("weightMaps")
    weight_map_paths = weight_maps_rel.GetForwardedTargets()
    for index, path in enumerate(weight_map_paths):
        weight_map = stage.GetPrimAtPath(path)
        apply_weight_map_from_prim(weight_map, deformer, index)
