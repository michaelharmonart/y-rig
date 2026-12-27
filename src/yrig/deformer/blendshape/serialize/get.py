from collections.abc import Collection, Iterable
from typing import Any, Literal

import numpy as np
from maya.api.OpenMaya import (
    MDagPath,
    MFnComponent,
    MFnComponentListData,
    MFnPointArrayData,
    MFnSingleIndexedComponent,
    MObject,
    MPlug,
    MPoint,
    MPointArray,
)
from numpy._typing._nbit_base import _32Bit
from pxr import Sdf, Usd, UsdSkel, Vt

from yrig.deformer.blendshape.core import (
    get_blendshape_input_shape,
)
from yrig.deformer.blendshape.target import (
    get_existing_target_group_indices,
    get_target_index_to_name_map,
    resolve_target_index,
)
from yrig.maya_api.attribute import (
    BlendShapeInputTargetAttribute,
    BlendShapeInputTargetGroupAttribute,
    BlendShapeInputTargetItemAttribute,
)
from yrig.maya_api.enum import BlendShapeInbetweenTargetType, BlendShapePostDeformationOrder
from yrig.maya_api.node import BlendShapeNode
from yrig.maya_api.utils import get_dag_path, get_plug
from yrig.shape import get_component_mfn_and_type_of_shape
from yrig.usd.author import set_attr_group_sparse

from .data import (
    BlendShapeData,
    BlendShapeInputData,
    BlendShapeInputTargetData,
    BlendShapeTargetDirectory,
    BlendShapeTargetGroupData,
    BlendShapeTargetItemData,
)
from .directory import (
    prune_blendshape_directory_dict,
    resolve_needed_group_indices,
)

ZERO_TOLERANCE = 1e-7  # About the precision needed for 32 bit floats


def _filtered_components_and_points(
    components: list[int | tuple[int, int]], points_array: MPointArray
) -> tuple[list[int | tuple[int, int]], list[tuple[float, float, float]]]:
    """Returns a tuple of a list of filtered component indices, and a list of point tuples."""
    filtered_components: list[int | tuple[int, int]] = []
    filtered_point_tuples: list[tuple[float, float, float]] = []
    for component, point in zip(components, points_array, strict=True):  # type: ignore
        if not point.isEquivalent(MPoint.kOrigin, ZERO_TOLERANCE):
            filtered_components.append(component)
            filtered_point_tuples.append((point.x, point.y, point.z))
    return filtered_components, filtered_point_tuples


def get_component_indices(
    plug: MPlug, mfn_component_type: type[MFnComponent]
) -> list[int | tuple[int, int]]:
    components_mob: MObject = plug.asMObject()
    fn_components: MFnComponentListData = MFnComponentListData(components_mob)
    component_ids: list[int | tuple[int, int]] = []
    for x in range(fn_components.length()):
        comp_mob = fn_components.get(x)
        fn_comp = mfn_component_type(comp_mob)
        component_ids.extend(
            tuple(element) if not isinstance(element, int) else element
            for element in fn_comp.getElements()
        )
    return component_ids


def get_blendshape_target_item_data(
    input_geometry: MDagPath,
    target_item: BlendShapeInputTargetItemAttribute,
) -> BlendShapeTargetItemData:
    components_plug = get_plug(target_item.input_components_target)
    component_ids = get_component_indices(
        components_plug, get_component_mfn_and_type_of_shape(input_geometry)[0]
    )

    points_plug: MPlug = get_plug(target_item.input_points_target)
    points_mob: MObject = points_plug.asMObject()
    fn_points: MFnPointArrayData = MFnPointArrayData(points_mob)
    points_array: MPointArray = fn_points.array()

    filtered_components, filtered_point_tuples = _filtered_components_and_points(
        component_ids, points_array
    )

    return BlendShapeTargetItemData(
        components=filtered_components,
        points=filtered_point_tuples,
    )


def get_blendshape_target_items_dict(
    input_geometry: MDagPath,
    target_group: BlendShapeInputTargetGroupAttribute,
) -> dict[int, BlendShapeTargetItemData]:
    items: dict[int, BlendShapeTargetItemData] = {}
    for index in target_group.input_target_item.get_indices():
        item = target_group.input_target_item[index]
        item_data = get_blendshape_target_item_data(input_geometry, item)
        items[index] = item_data
    return items


def get_blendshape_target_group_data(
    blendshape: BlendShapeNode,
    input_geometry: MDagPath,
    target_group: BlendShapeInputTargetGroupAttribute,
    target_index: int,
) -> BlendShapeTargetGroupData:
    target_name = blendshape.weight[target_index].get_alias()
    tagret_mode = target_group.post_deformers_mode.get()
    target_group_data = BlendShapeTargetGroupData(
        name=target_name,
        mode=tagret_mode,
        items=get_blendshape_target_items_dict(input_geometry, target_group),
    )
    return target_group_data


def get_blendshape_target_groups_dict(
    blendshape: BlendShapeNode,
    input_geometry: MDagPath,
    target: BlendShapeInputTargetAttribute,
    target_group_indices: Iterable[int] | None = None,
) -> dict[int, BlendShapeTargetGroupData]:
    target_groups: dict[int, BlendShapeTargetGroupData] = {}
    alias_map = get_target_index_to_name_map(str(blendshape))
    indices = (
        target_group_indices
        if target_group_indices is not None
        else target.input_target_group.get_indices()
    )
    for index in indices:
        target_group = target.input_target_group[index]
        target_group_data = get_blendshape_target_group_data(
            blendshape, input_geometry, target_group, index
        )
        target_groups[index] = target_group_data

    return target_groups


def get_blendshape_target_dict(
    blendshape: BlendShapeNode, target_group_indices: Iterable[int] | None = None
) -> dict[int, BlendShapeInputTargetData]:
    target_data_dict: dict[int, BlendShapeInputTargetData] = {}
    indices = blendshape.input.get_indices()
    for index in indices:
        input_geometry_node = get_blendshape_input_shape(blendshape, index)
        if input_geometry_node is None:
            raise RuntimeError(f"{blendshape.input[index]} had no input geometry.")
        input_geometry = get_dag_path(input_geometry_node)
        target = blendshape.input_target[index]
        group_data = get_blendshape_target_groups_dict(
            blendshape, input_geometry, target, target_group_indices
        )
        target_data = BlendShapeInputTargetData(groups=group_data)
        if target_data.groups:
            target_data_dict[index] = target_data
    return target_data_dict


def get_blendshape_input_data_list(blendshape: BlendShapeNode) -> list[BlendShapeInputData]:
    inputs: list[BlendShapeInputData] = []
    indices = blendshape.input.get_indices()
    for index in indices:
        input = blendshape.input[index]
        input_geometry_node = get_blendshape_input_shape(blendshape, index)
        original_geo = blendshape.original_geometry[index].get_input()
        if input_geometry_node:
            input_data = BlendShapeInputData(
                str(input_geometry_node),
                original_geometry=str(original_geo) if original_geo else None,
                group_id=input.group_id.get(),
                component_tag_expression=input.component_tag_expression.get(),
            )
            inputs.append(input_data)
    return inputs


def get_blendshape_directory_dict(
    blendshape: BlendShapeNode,
) -> dict[int, BlendShapeTargetDirectory]:
    indices = blendshape.target_directory.get_indices()
    existing_group_indices = get_existing_target_group_indices(blendshape)
    valid_indices = {-index for index in indices if index != 0} | existing_group_indices
    directory_dict: dict[int, BlendShapeTargetDirectory] = {}
    for index in indices:
        target_directory_attr = blendshape.target_directory[index]
        # Maya is stupid and sometimes creates child index lists that have duplicates...
        child_indices = list(dict.fromkeys(target_directory_attr.child_indices.get()))
        valid_child_indices = [
            child_index for child_index in child_indices if child_index in valid_indices
        ]
        directory = BlendShapeTargetDirectory(
            name=target_directory_attr.directory_name.get(),
            parent_index=target_directory_attr.parent_index.get(),
            child_indices=valid_child_indices,
        )
        directory_dict[index] = directory
    return directory_dict


def get_blendshape_data(
    blendshape: str | BlendShapeNode,
    directories: Collection[str] | None = None,
    targets: Iterable[str | int] | None = None,
) -> BlendShapeData:
    blendshape_node = (
        blendshape
        if isinstance(blendshape, BlendShapeNode)
        else BlendShapeNode.from_existing(blendshape)
    )
    target_groups_to_export = (
        {resolve_target_index(str(blendshape), target) for target in targets}
        if targets is not None
        else None
    )
    input_data = get_blendshape_input_data_list(blendshape_node)

    full_directory_data = get_blendshape_directory_dict(blendshape_node)
    needed_group_indices = resolve_needed_group_indices(
        full_directory_data, directories, target_groups_to_export
    )
    directory_data = (
        full_directory_data
        if needed_group_indices is None
        else prune_blendshape_directory_dict(
            full_directory_data,
            directories_to_keep=directories or set(),
            group_indices_to_keep=needed_group_indices,
        )
    )
    target_data = get_blendshape_target_dict(blendshape_node, needed_group_indices)

    return BlendShapeData(
        blendshape_node.name,
        inputs={index: data for index, data in enumerate(input_data)},
        directory=directory_data,
        targets=target_data,
    )


def _item_index_to_weight(index: int) -> float:
    return (index - 5000) % 1000


def _weight_to_item_index(weight: float) -> int:
    return round(weight * 1000 + 5000)


def _target_group_item_arrays(
    target_item: BlendShapeInputTargetItemAttribute,
) -> tuple[
    np.ndarray[tuple[Any, Literal[4]], np.dtype[np.float64]],
    np.ndarray[tuple[Any, Literal[1]], np.dtype[np.int32]],
]:
    deltas = target_item.input_points_target.get_numpy()[:, :3]
    components_plug = get_plug(target_item.input_components_target)
    component_indices = get_component_indices(
        components_plug, mfn_component_type=MFnSingleIndexedComponent
    )
    component_indices_array = np.array(component_indices, np.int32)
    nonzero = np.any(np.abs(deltas) > ZERO_TOLERANCE, axis=1)
    offsets = deltas[nonzero]
    point_indices = component_indices_array[nonzero]
    return offsets, point_indices


def define_blendshape_prim_from_target_group(
    stage: Usd.Stage,
    path: Sdf.Path | str,
    blendshape: BlendShapeNode,
    input_index: int,
    target_group_index: int,
) -> Usd.Prim:
    target_group = blendshape.input_target[input_index].input_target_group[target_group_index]
    item_indices = target_group.input_target_item.get_indices()
    if 6000 not in item_indices:
        raise RuntimeError("Malformed blendShape. No item at a weight of 1 (index 6000)")
    if target_group.post_deformers_mode.get() != BlendShapePostDeformationOrder.NONE:
        raise NotImplementedError(
            "There is currently no support for converting tangent or transform space blendShape targets to standard deltas "
            "(which are what the UsdSkel BlendShape schema stores them as)."
        )
    blendshape_object = UsdSkel.BlendShape.Define(stage, path)
    blendshape_prim = blendshape_object.GetPrim()
    main_item = target_group.input_target_item[6000]
    primary_offsets, primary_point_indices = _target_group_item_arrays(main_item)

    inbetween_weights = {}
    inbetween_offsets = {}
    inbetween_point_indices = {}
    for inbetween_index in item_indices:
        if inbetween_index == 6000:
            continue
        inbetween_item = target_group.input_target_item[inbetween_index]
        inbetween_weight = _item_index_to_weight(inbetween_index)
        inbetween_info = blendshape.inbetween_info_group[target_group_index].inbetween_info[
            inbetween_index
        ]
        inbetween_name = inbetween_info.inbetween_target_name.get()
        if inbetween_info.inbetween_target_type.get() != BlendShapeInbetweenTargetType.ABSOLUTE:
            raise NotImplementedError(
                "There is currently no support for converting relative blendShape inbetween targets to absolute "
                "(which are what the UsdSkel BlendShape schema stores them as)."
            )
        offsets, point_indices = _target_group_item_arrays(inbetween_item)
        if not inbetween_name:
            raise RuntimeError("Inbetweens must have a set name for USD serialization.")
        if inbetween_name in inbetween_weights:
            raise RuntimeError("Inbetweens must have unique names for USD serialization.")
        inbetween_weights[inbetween_name] = inbetween_weight
        inbetween_offsets[inbetween_name] = offsets
        inbetween_point_indices[inbetween_name] = point_indices

    if not inbetween_weights:
        offsets_vt = Vt.Vec3fArray.FromNumpy(primary_offsets)
        point_indices_vt = Vt.IntArray.FromNumpy(primary_point_indices)
        set_attr_group_sparse(
            (
                (blendshape_object.GetOffsetsAttr(), offsets_vt),
                (blendshape_object.GetPointIndicesAttr(), point_indices_vt),
            )
        )
        # TODO: remove inbetweens in existing composed stage
        return blendshape_prim

    union_point_indices = np.unique(np.concatenate(list(inbetween_point_indices.values())))
    aligned_inbetween_offsets = {}
    for inbetween_name in inbetween_weights:
        offsets = inbetween_offsets[inbetween_name]
        point_indices = inbetween_point_indices[inbetween_name]
        aligned_offsets: np.ndarray[tuple[int, int], np.dtype[np.floating[_32Bit]]] = np.zeros(
            (len(union_point_indices), 3), dtype=np.float32
        )
        positions = np.searchsorted(union_point_indices, point_indices)
        aligned_offsets[positions] = offsets
        aligned_inbetween_offsets[inbetween_name] = aligned_offsets
    # TODO: set the actual inbetweens
    return blendshape_prim
