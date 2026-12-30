from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from itertools import chain
from typing import Literal

import numpy as np
from maya.api.OpenMaya import (
    MDagPath,
    MFn,
    MFnComponent,
    MFnComponentListData,
    MFnPointArrayData,
    MObject,
    MPlug,
    MPoint,
    MPointArray,
)
from maya.OpenMaya import MFnNurbsSurface
from pxr import Sdf, Tf, Usd, UsdSkel, Vt

from yrig.deformer.blendshape.core import (
    get_blendshape_input_shape,
    get_shape_mfn_and_om_component_type_of_blendshape_input,
)
from yrig.deformer.blendshape.target import (
    get_existing_target_group_indices,
    get_target_index_to_name_map,
    resolve_target_index,
    target_item_index_to_weight,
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
from yrig.usd.author import (
    deactivate_missing_children,
    define_prim,
    set_attr_group_sparse,
    set_display_name_sparse,
)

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


def _component_array_to_point_indices(
    component_array: np.ndarray[tuple[int, Literal[1, 2, 3]], np.dtype[np.int32]],
    component_type: int,
    input_geometry: MDagPath,
) -> np.ndarray[tuple[int], np.dtype[np.int32]]:
    mfn_type, input_type = get_shape_mfn_and_om_component_type_of_blendshape_input(input_geometry)
    if component_type != input_type:
        raise RuntimeError(f"Shape was the type {input_type}, but components were {component_type}")
    if component_type in {MFn.kMeshVertComponent, MFn.kCurveKnotComponent}:
        return component_array[:, 0]  # Single indexed components need no translating
    elif component_type == MFn.kSurfaceCVComponent:
        mfn: MFnNurbsSurface = mfn_type(input_geometry)
        num_u: int = mfn.numCVsInU  # type: ignore
        flat_indices = (
            component_array[:, 0] + num_u * component_array[:, 1]
        )  # USD NURBS patches U varies fastest (see MayaUSD plugin nurbsSurfaceWriter.cpp)
        return flat_indices
    elif component_type == MFn.kLatticeComponent:
        mfn = mfn_type(input_geometry.node())
        num_s = mfn.findPlug("sDivisions", False).asInt()
        num_t = mfn.findPlug("tDivisions", False).asInt()
        flat_indices = component_array[:, 0] + num_s * (
            component_array[:, 1] + num_t * component_array[:, 2]
        )  # USD has no concept of lattices, so we're free to order these however we want.
        return flat_indices
    else:
        raise RuntimeError(f"Invalid component type for blendShape: {component_type}")


def _target_group_item_arrays(
    target_item: BlendShapeInputTargetItemAttribute,
    input_geometry: MDagPath,
) -> tuple[
    np.ndarray[tuple[int, Literal[3]], np.dtype[np.float64]],
    np.ndarray[tuple[int], np.dtype[np.int32]],
]:
    deltas = target_item.input_points_target.get_numpy()[:, :3]
    components_attr = target_item.input_components_target
    component_arrays, component_types = components_attr.get_numpy()
    if len(component_types) != 1:
        raise RuntimeError(
            f"Malformed blendShape data: {components_attr} had more than one type of component: {component_types}."
        )
    components_array = component_arrays[0]
    component_type = component_types[0]
    component_indices_array = _component_array_to_point_indices(
        components_array, component_type, input_geometry
    )
    nonzero = np.any(np.abs(deltas) > ZERO_TOLERANCE, axis=1)
    offsets = deltas[nonzero]
    point_indices = component_indices_array[nonzero]
    return offsets, point_indices


def _align_offsets(
    point_indices_arrays: Sequence[np.ndarray[tuple[int], np.dtype[np.int32]]],
    offsets_arrays: Sequence[np.ndarray[tuple[int, Literal[3]], np.dtype[np.float64]]],
) -> tuple[
    np.ndarray[tuple[int], np.dtype[np.int32]],
    list[np.ndarray[tuple[int, Literal[3]], np.dtype[np.float32]]],
]:
    union_point_indices = np.unique(np.concatenate(point_indices_arrays))

    aligned_offsets_arrays: list[np.ndarray[tuple[int, Literal[3]], np.dtype[np.float32]]] = []
    for point_indices, offsets in zip(point_indices_arrays, offsets_arrays, strict=True):
        aligned_offsets: np.ndarray[tuple[int, Literal[3]], np.dtype[np.float32]] = np.zeros(  # type: ignore
            (len(union_point_indices), 3), dtype=np.float32
        )
        positions = np.searchsorted(union_point_indices, point_indices)
        aligned_offsets[positions] = offsets
        aligned_offsets_arrays.append(aligned_offsets)
    return union_point_indices, aligned_offsets_arrays


def define_blendshape_prim_from_target_group(
    stage: Usd.Stage,
    path: Sdf.Path | str,
    blendshape: BlendShapeNode,
    input_index: int,
    target_group_index: int,
) -> Usd.Prim:
    input_geometry_node = get_blendshape_input_shape(blendshape, input_index)
    if input_geometry_node is None:
        raise RuntimeError(f"No input geometry connected to target {input_index}.")
    input_geometry = get_dag_path(input_geometry_node)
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
    primary_offsets, primary_point_indices = _target_group_item_arrays(main_item, input_geometry)

    inbetween_display_names = {}
    inbetween_weights = {}
    inbetween_offsets = {}
    inbetween_point_indices = {}
    for inbetween_index in item_indices:
        if inbetween_index == 6000:
            continue
        inbetween_item = target_group.input_target_item[inbetween_index]
        inbetween_weight = target_item_index_to_weight(inbetween_index)
        inbetween_info = blendshape.inbetween_info_group[target_group_index].inbetween_info[
            inbetween_index
        ]
        inbetween_name = inbetween_info.inbetween_target_name.get()
        inbetween_attr_name = Tf.MakeValidIdentifier(inbetween_name)
        if inbetween_info.inbetween_target_type.get() != BlendShapeInbetweenTargetType.ABSOLUTE:
            raise NotImplementedError(
                "There is currently no support for converting relative blendShape inbetween targets to absolute "
                "(which are what the UsdSkel BlendShape schema stores them as)."
            )
        offsets, point_indices = _target_group_item_arrays(inbetween_item, input_geometry)
        if not inbetween_attr_name:
            raise RuntimeError("Inbetweens must have a set name for USD serialization.")
        if inbetween_attr_name in inbetween_weights:
            raise RuntimeError(
                "Inbetweens must have unique names for USD serialization. "
                f"{inbetween_name} normalized to {inbetween_attr_name} is the normalized name of another inbetween on this blendshape."
            )
        inbetween_display_names[inbetween_attr_name] = inbetween_name
        inbetween_weights[inbetween_attr_name] = inbetween_weight
        inbetween_offsets[inbetween_attr_name] = offsets
        inbetween_point_indices[inbetween_attr_name] = point_indices

    point_indices_arrays = [primary_point_indices, *inbetween_point_indices.values()]
    offsets_arrays = [primary_offsets, *inbetween_offsets.values()]
    union_point_indices, aligned_offsets_arrays = _align_offsets(
        point_indices_arrays, offsets_arrays
    )
    aligned_primary_offsets = aligned_offsets_arrays[0]
    inbetween_aligned_offsets = {
        inbetween: offset_array
        for inbetween, offset_array in zip(
            inbetween_offsets.keys(), aligned_offsets_arrays[1:], strict=True
        )
    }
    point_indices_vt = Vt.IntArray.FromNumpy(union_point_indices)
    primary_offsets_vt = Vt.Vec3fArray.FromNumpy(aligned_primary_offsets)
    existing_inbetweens = blendshape_object.GetInbetweens()
    existing_inbetween_names = {
        inbetween.GetAttr().GetBaseName() for inbetween in existing_inbetweens
    }
    needed_inbetweens = set(inbetween_weights.keys())
    inbetweens_to_create = needed_inbetweens - existing_inbetween_names
    inbetweens_to_remove = existing_inbetween_names - needed_inbetweens
    inbetween_attrs_to_set: list[tuple[Usd.Attribute, Vt.Vec3fArray]] = []
    for inbetween_attr_name in inbetweens_to_create:
        inbetween = blendshape_object.CreateInbetween(inbetween_attr_name)
        set_display_name_sparse(inbetween.GetAttr(), inbetween_display_names[inbetween_attr_name])
        inbetween.SetWeight(inbetween_weights[inbetween_attr_name])
        inbetween_attrs_to_set.append(
            (
                inbetween.GetAttr(),
                Vt.Vec3fArray.FromNumpy(inbetween_aligned_offsets[inbetween_attr_name]),
            )
        )
    set_attr_group_sparse(
        chain(
            (
                (blendshape_object.GetPointIndicesAttr(), point_indices_vt),
                (blendshape_object.GetOffsetsAttr(), primary_offsets_vt),
            ),
            inbetween_attrs_to_set,
        )
    )
    for inbetween_attr_name in inbetweens_to_remove:
        inbetween = blendshape_object.GetInbetween(inbetween_attr_name)
        inbetween.GetAttr().Block()
        inbetween_normals = inbetween.GetNormalOffsetsAttr()
        if inbetween_normals and inbetween_normals.HasAuthoredValue():
            inbetween_normals.Block()
    return blendshape_prim


def _define_blendshape_directory_prim(
    stage: Usd.Stage, path: Sdf.Path, name: str | None = None
) -> Usd.Prim:
    prim = define_prim(stage, path, "Scope")
    if name is not None:
        set_display_name_sparse(prim, display_name=name)
    return prim


def should_export(path: Sdf.Path, include: Collection[Sdf.Path] | None) -> bool:
    if include is None:
        return True

    return any(
        path.HasPrefix(selected)  # Selected node or its descendants.
        or selected.HasPrefix(path)  # Ancestor of a selected node.
        for selected in include
    )


def define_prim_from_blendshape_target_group_directory(
    stage: Usd.Stage,
    path: Sdf.Path,
    blendshape: BlendShapeNode,
    input_index: int,
    directory_index: int,
    include: Collection[Sdf.Path] | None,
    directory_name: str | None = None,
) -> Usd.Prim | None:
    if not should_export(path, include):
        return None
    directory = blendshape.target_directory[directory_index]
    child_prims = []
    child_indices = list(
        dict.fromkeys(directory.child_indices.get())
    )  # Maya is stupid and sometimes creates child index lists that have duplicates...
    for child_index in child_indices:
        if child_index < 0:
            child_directory = blendshape.target_directory[-child_index]
            name = child_directory.directory_name.get()
        else:
            name = blendshape.weight[child_index].get_alias() or f"target_{child_index}"

        child_path = path.AppendChild(Tf.MakeValidIdentifier(name))
        if child_index < 0:
            child_prim = define_prim_from_blendshape_target_group_directory(
                stage,
                child_path,
                blendshape,
                input_index,
                -child_index,
                include,
            )
            if child_prim is not None:
                child_prims.append(child_prim)
        elif should_export(child_path, include):
            child_prim = define_blendshape_prim_from_target_group(
                stage,
                child_path,
                blendshape,
                input_index,
                child_index,
            )
            child_prims.append(child_prim)
    resolved_directory_name = (
        directory.directory_name.get() if directory_name is None else directory_name
    )
    if child_prims:
        directory_prim = _define_blendshape_directory_prim(stage, path, resolved_directory_name)
    else:
        directory_prim = stage.GetPrimAtPath(path)
    if directory_prim:
        deactivate_missing_children(directory_prim, [prim.GetName() for prim in child_prims])
    return directory_prim if child_prims else None
