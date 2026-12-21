import numpy as np
from numpy.typing import NDArray
from pxr import Sdf, Usd, Vt

from yrig.deformer.core import get_path_at_index, get_weights
from yrig.maya_api.node import WeightGeometryFilterNode
from yrig.usd.author import create_attr_sparse, deactivate_missing_children, define_prim


def define_weight_map_prim_from_weights(
    stage: Usd.Stage,
    path: Sdf.Path,
    weights: NDArray[np.float32],
) -> Usd.Prim:
    weight_map_prim = define_prim(stage, path, "WeightMap")

    point_indices_array = np.flatnonzero(weights)
    sparse_array = weights[point_indices_array]
    sparse_weights: Vt.FloatArray = Vt.FloatArray.FromNumpy(sparse_array)
    point_indices: Vt.IntArray = Vt.IntArray.FromNumpy(point_indices_array)

    create_attr_sparse(weight_map_prim, "weights", Sdf.ValueTypeNames.FloatArray, sparse_weights)

    if point_indices is not None:
        create_attr_sparse(weight_map_prim, "pointCount", Sdf.ValueTypeNames.Int, len(weights))
        create_attr_sparse(
            weight_map_prim, "pointIndices", Sdf.ValueTypeNames.IntArray, point_indices
        )
    return weight_map_prim


def define_deformer_weights_prim_from_deformer(
    stage: Usd.Stage, path: Sdf.Path, deformer: WeightGeometryFilterNode | str
) -> Usd.Prim:
    deformer_node = (
        deformer
        if isinstance(deformer, WeightGeometryFilterNode)
        else WeightGeometryFilterNode.from_existing(deformer)
    )

    deformer_prim = define_prim(stage, path, "Deformer")

    input_geometries = [str(input.input_geometry.get_input()) for input in deformer_node.input]
    original_geometries = [str(input.get_input()) for input in deformer_node.original_geometry]

    create_attr_sparse(
        deformer_prim, "inputGeometries", Sdf.ValueTypeNames.StringArray, input_geometries
    )

    create_attr_sparse(
        deformer_prim, "originalGeometries", Sdf.ValueTypeNames.StringArray, original_geometries
    )

    weight_map_prims = []
    for index in deformer_node.weight_list.get_indices():
        output_geometry_path = get_path_at_index(str(deformer_node), index)
        weight_map_prim_path = path.AppendChild(output_geometry_path.partialPathName())
        weights_array = get_weights(str(deformer_node), index)
        weight_map_prim = define_weight_map_prim_from_weights(
            stage, weight_map_prim_path, weights_array
        )
        weight_map_prims.append(weight_map_prim)
    targets = [prim.GetPath() for prim in weight_map_prims]
    weight_maps_rel = deformer_prim.GetRelationship("weightMaps")
    if not weight_maps_rel:
        weight_maps_rel = deformer_prim.CreateRelationship("weightMaps", False)
    if weight_maps_rel.GetTargets() != targets:
        weight_maps_rel.SetTargets(targets)
    deactivate_missing_children(deformer_prim, [prim.GetName() for prim in weight_map_prims])
    return deformer_prim
