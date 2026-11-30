import numpy as np
from numpy.typing import NDArray
from pxr import Sdf, Tf, Vt
from pxr.Sdf import PrimSpec

from yrig.deformer.core import get_path_at_index, get_weights
from yrig.maya_api.node import WeightGeometryFilterNode
from yrig.usd.attribute import define_attr


def define_weight_map_prim_from_weights(
    layer: Sdf.Layer,
    path: Sdf.Path,
    weights: NDArray[np.float32],
) -> Sdf.PrimSpec:
    weight_map_prim = Sdf.CreatePrimInLayer(layer, path)
    weight_map_prim.specifier = Sdf.SpecifierDef
    weight_map_prim.typeName = "WeightMap"

    point_indices_array = np.flatnonzero(weights)
    sparse_array = weights[point_indices_array]
    sparse_weights: Vt.FloatArray = Vt.FloatArray.FromNumpy(sparse_array)
    point_indices: Vt.IntArray = Vt.IntArray.FromNumpy(point_indices_array)

    weights_attr = define_attr(weight_map_prim, "weights", Sdf.ValueTypeNames.FloatArray)
    weights_attr.default = sparse_weights

    if point_indices is not None:
        point_count_attr = define_attr(weight_map_prim, "pointCount", Sdf.ValueTypeNames.Int)
        point_count_attr.default = len(weights)
        point_indices_attr = define_attr(
            weight_map_prim, "pointIndices", Sdf.ValueTypeNames.IntArray
        )
        point_indices_attr.default = point_indices
    return weight_map_prim


def define_deformer_weights_prim_from_deformer(
    layer: Sdf.Layer, path: Sdf.Path, deformer: WeightGeometryFilterNode | str
) -> PrimSpec:
    deformer_node = (
        deformer
        if isinstance(deformer, WeightGeometryFilterNode)
        else WeightGeometryFilterNode.from_existing(deformer)
    )

    deformer_prim = Sdf.CreatePrimInLayer(layer, path)
    deformer_prim.specifier = Sdf.SpecifierDef
    deformer_prim.typeName = "Deformer"

    input_geometries = [str(input.input_geometry.get_input()) for input in deformer_node.input]
    original_geometries = [str(input.get_input()) for input in deformer_node.original_geometry]

    input_geometries_attr = define_attr(
        deformer_prim, "inputGeometries", Sdf.ValueTypeNames.StringArray
    )
    input_geometries_attr.default = input_geometries

    original_geometries_attr = define_attr(
        deformer_prim, "originalGeometries", Sdf.ValueTypeNames.StringArray
    )
    original_geometries_attr.default = original_geometries

    weight_map_prims = []
    for index in deformer_node.weight_list.get_indices():
        output_geometry_path = get_path_at_index(str(deformer_node), index)
        weight_map_prim_path = path.AppendChild(output_geometry_path.partialPathName())
        weights_array = get_weights(str(deformer_node), index)
        weight_map_prim = define_weight_map_prim_from_weights(
            layer, weight_map_prim_path, weights_array
        )
        weight_map_prims.append(weight_map_prim)
    weight_maps_rel = Sdf.RelationshipSpec(deformer_prim, "weightMaps", False)
    weight_maps_rel.targetPathList.explicitItems = [
        prim.path.MakeRelativePath(deformer_prim.path) for prim in weight_map_prims
    ]
    return deformer_prim


def get_deformer_weights_data(deformer: WeightGeometryFilterNode | str) -> Sdf.Layer:
    layer = Sdf.Layer.CreateAnonymous()
    deformer_path = Sdf.Path.absoluteRootPath.AppendChild(Tf.MakeValidIdentifier(str(deformer)))
    prim = define_deformer_weights_prim_from_deformer(layer, deformer_path, deformer)
    return layer
