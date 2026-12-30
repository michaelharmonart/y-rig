from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import TYPE_CHECKING, Literal

import numpy as np
from maya import cmds
from maya.api.OpenMaya import (
    MDagPath,
    MFn,
    MFnComponent,
    MFnComponentListData,
    MFnDoubleIndexedComponent,
    MFnNurbsSurface,
    MObject,
    MPlug,
    MPoint,
    MPointArray,
)
from pxr import Usd, UsdSkel, Vt
from pxr.Vt import Vec3fArray

from yrig.deformer.blendshape.core import (
    get_blendshape_input_shape,
    get_shape_mfn_and_om_component_type_of_blendshape_input,
)
from yrig.deformer.blendshape.target import weight_to_target_item_index
from yrig.maya_api.attribute import BlendShapeInbetweenInfoAttribute
from yrig.maya_api.enum import BlendShapeInbetweenTargetType, BlendShapePostDeformationOrder
from yrig.maya_api.node import BlendShapeNode
from yrig.maya_api.utils import get_dag_path, get_plug, set_point_array
from yrig.shape import get_component_mfn_and_type_of_shape

from .data import (
    BlendShapeTargetGroupData,
    BlendShapeTargetItemData,
)

if TYPE_CHECKING:
    from collections.abc import Generator

    from yrig.maya_api.attribute import (
        BlendShapeInputTargetGroupAttribute,
        BlendShapeInputTargetItemAttribute,
    )

from enum import StrEnum

log = logging.getLogger(__name__)


class ExistingPolicy(StrEnum):
    UPDATE = "update"
    SKIP = "skip"
    DUPLICATE = "duplicate"


@contextmanager
def preserve_root_target_directory(blendshape: BlendShapeNode) -> Generator[None, None, None]:
    """
    When initializing a new inputTargetGroup plug Maya adds it to the root directory.
    This screws up our manual handling of directories on import.

    This is an easy way to guarantee that Maya won't screw up directory data.
    """
    snapshot = blendshape.target_directory[0].child_indices.get()
    try:
        yield
    finally:
        blendshape.target_directory[0].child_indices.set(snapshot)


def set_component_list_indices(
    plug: MPlug,
    mfn_component_type: type[MFnComponent],
    component_type: int,
    indices: list[int | tuple[int, int]],
) -> list[int | tuple[int, int]]:
    """Write components and return their order as arranged by Maya."""
    fn_data: MFnComponentListData = MFnComponentListData()
    data_mob: MObject = fn_data.create()
    fn_comp = mfn_component_type()
    comp_mob: MObject = fn_comp.create(component_type)
    fn_comp.addElements(indices)
    ordered_indices = [
        element if isinstance(element, int) else tuple(element) for element in fn_comp.getElements()
    ]
    fn_data.add(comp_mob)
    plug.setMObject(data_mob)
    return ordered_indices


def find_child_blendshape_target(
    blendshape: BlendShapeNode,
    parent_directory_index: int,
    name: str,
) -> int | None:
    """Return the index of a target directly inside the directory, or None."""
    child_indices = blendshape.target_directory[parent_directory_index].child_indices.get()

    for child_index in child_indices:
        if child_index < 0:
            continue

        if blendshape.weight[child_index].get_alias() == name:
            return child_index

    return None


def merge_target_group(
    blendshape: BlendShapeNode,
    data: BlendShapeTargetGroupData,
    input_target_index: int,
    parent_directory_index: int,
    existing_policy: ExistingPolicy = ExistingPolicy.UPDATE,
) -> int | None:
    """Add a target group, or update an existing target with the same name."""
    if existing_policy != ExistingPolicy.DUPLICATE:
        if data.name is None:
            existing_index = None
        else:
            existing_index = find_child_blendshape_target(
                blendshape, parent_directory_index, data.name
            )
        if existing_index is not None:
            if existing_policy == ExistingPolicy.SKIP:
                return None

            input_geometry_node = get_blendshape_input_shape(blendshape, input_target_index)
            if input_geometry_node is None:
                raise RuntimeError(f"No input geometry connected to target {input_target_index}.")
            input_geometry = get_dag_path(input_geometry_node)
            target_group = blendshape.input_target[input_target_index].input_target_group[
                existing_index
            ]
            with preserve_root_target_directory(blendshape):
                target_group.input_target_item.clear()
                apply_blendshape_target_group_data(
                    blendshape,
                    data,
                    input_geometry,
                    input_target_index,
                    existing_index,
                )

            return existing_index

    return add_target_group(
        blendshape,
        data,
        input_target_index,
        parent_directory_index,
    )


def add_target_group(
    blendshape: BlendShapeNode,
    data: BlendShapeTargetGroupData,
    input_target_index: int,
    parent_directory_index: int = 0,
) -> int:
    """Add target group to blendshape and apply data. Returns the index at which the target was added."""
    target_group_index = blendshape.weight.next_available_index()

    parent_directory = blendshape.target_directory[parent_directory_index]
    original_child_indices = parent_directory.child_indices.get()
    input_geometry_node = get_blendshape_input_shape(blendshape, input_target_index)
    if input_geometry_node is None:
        raise RuntimeError(f"{blendshape.input[input_target_index]} had no input geometry.")
    input_geometry = get_dag_path(input_geometry_node)
    with preserve_root_target_directory(blendshape):
        apply_blendshape_target_group_data(
            blendshape,
            data,
            input_geometry,
            input_target_index,
            target_group_index,
            set_weight_to_zero=True,
        )
    parent_directory.child_indices.set([*original_child_indices, target_group_index])
    return target_group_index


def add_target_directory(blendshape: BlendShapeNode, name: str, parent_directory_index: int) -> int:
    """Add target directory to blendshape and apply data. Returns the index at which the target directory was added."""
    target_directory_index = blendshape.target_directory.next_available_index()
    target_directory = blendshape.target_directory[target_directory_index]

    target_directory.directory_name.set(name)
    target_directory.parent_index.set(parent_directory_index)
    parent_directory_child_indices = blendshape.target_directory[
        parent_directory_index
    ].child_indices.get()

    new_child_indices = [*parent_directory_child_indices, -target_directory_index]
    blendshape.target_directory[parent_directory_index].child_indices.set(new_child_indices)
    return target_directory_index


def get_existing_child_directories(
    blendshape: BlendShapeNode, target_directory_index: int
) -> dict[str, int]:
    directory = blendshape.target_directory[target_directory_index]
    # Get existing directories
    existing_directory_map: dict[str, int] = {}
    for child_index in directory.child_indices.get():
        # Indices < 0 are directories
        if child_index < 0:
            directory_index = -child_index
            directory_name = blendshape.target_directory[directory_index].directory_name.get()
            existing_directory_map[directory_name] = directory_index
    return existing_directory_map


def apply_blendshape_target_item_data(
    data: BlendShapeTargetItemData,
    input_geometry: MDagPath,
    target_item: BlendShapeInputTargetItemAttribute,
) -> None:
    component_mfn, component_type = get_component_mfn_and_type_of_shape(input_geometry)
    component_plug = get_plug(target_item.input_components_target)
    # Maya crashes if there are NO components
    components_to_apply: list[int | tuple[int, int]] = data.components or (
        [(0, 0)] if component_mfn is MFnDoubleIndexedComponent else [0]
    )
    points_to_apply = data.points or [(0, 0, 0)]  # Maya crashes if there are NO points
    component_points = dict(zip(components_to_apply, points_to_apply, strict=True))
    if len(component_points) != len(components_to_apply):
        raise ValueError("Cannot apply multiple deltas to the same component.")
    ordered_components = set_component_list_indices(
        component_plug, component_mfn, component_type, components_to_apply
    )

    points_plug = get_plug(target_item.input_points_target)
    point_array: MPointArray = MPointArray()
    point_array.setLength(len(ordered_components))
    for index, component in enumerate(ordered_components):
        point_array[index] = MPoint(*component_points[component])
    set_point_array(points_plug, point_array)


def apply_blendshape_target_items_dict(
    data: dict[int, BlendShapeTargetItemData],
    input_geometry: MDagPath,
    target_group: BlendShapeInputTargetGroupAttribute,
) -> None:
    for index, target_item in data.items():
        apply_blendshape_target_item_data(
            data=target_item,
            input_geometry=input_geometry,
            target_item=target_group.input_target_item[index],
        )


def apply_blendshape_target_group_data(
    blendshape: BlendShapeNode,
    data: BlendShapeTargetGroupData,
    input_geometry: MDagPath,
    input_target_index: int,
    target_group_index: int,
    apply_name: bool = True,
    set_weight_to_zero: bool = False,
) -> None:
    if (
        apply_name
        and data.name is not None
        and blendshape.weight[target_group_index].get_alias() != data.name
    ):
        blendshape.weight[target_group_index].set_alias(data.name)
    if set_weight_to_zero and blendshape.weight[target_group_index].is_settable():
        blendshape.weight[target_group_index].set(0)
    target_group = blendshape.input_target[input_target_index].input_target_group[
        target_group_index
    ]
    target_group.post_deformers_mode.set(data.mode)
    apply_blendshape_target_items_dict(data.items, input_geometry, target_group)


def _point_indices_to_component_array(
    point_indices: np.ndarray[tuple[int], np.dtype[np.integer]],
    input_geometry: MDagPath,
) -> tuple[np.ndarray[tuple[int, Literal[1, 2, 3]], np.dtype[np.integer]], int]:
    mfn_type, input_type = get_shape_mfn_and_om_component_type_of_blendshape_input(input_geometry)
    if input_type in {MFn.kMeshVertComponent, MFn.kCurveKnotComponent}:
        return point_indices[:, np.newaxis], input_type
    elif input_type == MFn.kSurfaceCVComponent:
        mfn: MFnNurbsSurface = mfn_type(input_geometry)
        num_u: int = mfn.numCVsInU
        components = np.column_stack(
            (
                point_indices % num_u,
                point_indices // num_u,
            )
        )
        return components, input_type
    elif input_type == MFn.kLatticeComponent:
        mfn = mfn_type(input_geometry.node())
        num_s = mfn.findPlug("sDivisions", False).asInt()
        num_t = mfn.findPlug("tDivisions", False).asInt()
        components = np.column_stack(
            (
                point_indices % num_s,
                (point_indices // num_s) % num_t,
                point_indices // (num_s * num_t),
            )
        )
        return components, input_type
    else:
        raise RuntimeError(f"Invalid component type for blendShape: {input_type}")


def _apply_target_group_item_from_arrays(
    target_item: BlendShapeInputTargetItemAttribute,
    offsets: np.ndarray[tuple[int, Literal[3]], np.dtype[np.floating]],
    point_indices: np.ndarray[tuple[int], np.dtype[np.integer]],
    input_geometry: MDagPath,
) -> None:
    deltas: np.ndarray[tuple[int, Literal[4]], np.dtype[np.float64]] = np.empty(
        (offsets.shape[0], 4), dtype=offsets.dtype
    )  # type: ignore
    deltas[:, :3] = offsets
    deltas[:, 3] = 1

    non_empty_point_indices: np.ndarray[tuple[int], np.dtype[np.integer]] = (
        point_indices if len(point_indices) > 0 else np.array([0], dtype=np.int32)
    )  # Maya crashes if there are NO components
    non_empty_deltas: np.ndarray[tuple[int, Literal[4]], np.dtype[np.float64]] = (
        deltas if len(deltas) > 0 else np.array([(0, 0, 0, 1)], dtype=np.float64)
    )  # Maya crashes if there are NO points

    non_empty_components, component_type = _point_indices_to_component_array(
        non_empty_point_indices, input_geometry
    )
    if component_type in {MFn.kMeshVertComponent, MFn.kCurveKnotComponent}:
        indices = non_empty_components[:, 0]
        order = np.argsort(indices)
        sorted_indices = indices[order]
        if np.any(sorted_indices[1:] == sorted_indices[:-1]):
            raise ValueError("Cannot apply multiple deltas to the same component.")
        sorted_deltas = non_empty_deltas[order]
        target_item.input_components_target.set_numpy([sorted_indices[:, None]], [component_type])
        target_item.input_points_target.set_numpy(array=sorted_deltas)
    else:
        target_item.input_components_target.set_numpy([non_empty_components], [component_type])
        target_item.input_points_target.set_numpy(array=non_empty_deltas)


def _set_inbetween_interpolation_curve(inbetween_info: BlendShapeInbetweenInfoAttribute) -> None:
    # Maya will crash when creating new inbetweens if the interpolation curve isn't set.
    curve_points = (0.0, 0.0, 0.2, 0.2, 0.5, 0.5, 1.0, 1.0)
    cmds.setAttr(
        f"{inbetween_info.interpolation_curve}[0:3]",
        *curve_points,  # type: ignore
        type="float2",
    )


def apply_blendshape_target_group_from_prim(
    prim: Usd.Prim,
    blendshape: BlendShapeNode,
    input_geometry: MDagPath,
    input_index: int,
    target_group_index: int,
    set_weight_to_zero: bool = False,
) -> None:
    target_group_name = prim.GetName()
    if blendshape.weight[target_group_index].get_alias() != target_group_name:
        blendshape.weight[target_group_index].set_alias(target_group_name)
    if set_weight_to_zero and blendshape.weight[target_group_index].is_settable():
        blendshape.weight[target_group_index].set(0)
    target_group = blendshape.input_target[input_index].input_target_group[target_group_index]
    target_group.post_deformers_mode.set(BlendShapePostDeformationOrder.NONE)

    blendshape_object = UsdSkel.BlendShape(prim)
    offsets_attr = blendshape_object.GetOffsetsAttr()
    primary_offsets: Vt.Vec3fArray = offsets_attr.Get()
    primary_offsets_numpy = np.asarray(primary_offsets)
    point_indices_attr = blendshape_object.GetPointIndicesAttr()

    primary_target_item = target_group.input_target_item[6000]
    target_group.input_target_item.clear()
    if point_indices_attr and point_indices_attr.HasAuthoredValue():
        point_indices: Vt.IntArray = point_indices_attr.Get()
        point_indices_numpy = np.array(point_indices)
        _apply_target_group_item_from_arrays(
            primary_target_item, primary_offsets_numpy, point_indices_numpy, input_geometry
        )
    else:
        non_zero_indices = np.flatnonzero(np.any(primary_offsets_numpy[:, :3] != 0, axis=1))
        _apply_target_group_item_from_arrays(
            primary_target_item,
            primary_offsets_numpy[non_zero_indices],
            non_zero_indices,
            input_geometry,
        )
        point_indices_numpy = None

    inbetweens = blendshape_object.GetInbetweens()
    inbetween_info_array = blendshape.inbetween_info_group[target_group_index].inbetween_info
    inbetween_info_array.clear()
    for inbetween in inbetweens:
        inbetween_attr = inbetween.GetAttr()
        inbetween_name = inbetween_attr.GetDisplayName() or inbetween_attr.GetBaseName()
        weight = inbetween.GetWeight()
        item_index = weight_to_target_item_index(weight)
        inbetween_item = target_group.input_target_item[item_index]
        inbetween_info = inbetween_info_array[item_index]
        offsets: Vec3fArray = inbetween.GetOffsets()
        offsets_numpy = np.asarray(offsets)
        if point_indices_numpy is None:
            inbetween_point_indices = np.flatnonzero(np.any(offsets_numpy[:, :3] != 0, axis=1))
            inbetween_offsets = offsets_numpy[inbetween_point_indices]

        else:
            inbetween_point_indices = point_indices_numpy
            inbetween_offsets = offsets_numpy
        _apply_target_group_item_from_arrays(
            inbetween_item, inbetween_offsets, inbetween_point_indices, input_geometry
        )
        inbetween_info.inbetween_target_name.set(inbetween_name)
        inbetween_info.inbetween_target_type.set(BlendShapeInbetweenTargetType.ABSOLUTE)
        _set_inbetween_interpolation_curve(inbetween_info)


def add_target_group_from_prim(
    prim: Usd.Prim,
    blendshape: BlendShapeNode,
    input_target_index: int,
    parent_directory_index: int = 0,
) -> int:
    """Add target group to blendshape and apply data. Returns the index at which the target was added."""
    target_group_index = blendshape.weight.next_available_index()
    parent_directory = blendshape.target_directory[parent_directory_index]
    original_child_indices = parent_directory.child_indices.get()
    input_geometry_node = get_blendshape_input_shape(blendshape, input_target_index)
    if input_geometry_node is None:
        raise RuntimeError(f"{blendshape.input[input_target_index]} had no input geometry.")
    input_geometry = get_dag_path(input_geometry_node)
    with preserve_root_target_directory(blendshape):
        apply_blendshape_target_group_from_prim(
            prim,
            blendshape,
            input_geometry,
            input_target_index,
            target_group_index,
            set_weight_to_zero=True,
        )
    parent_directory.child_indices.set([*original_child_indices, target_group_index])
    return target_group_index


def add_or_apply_target_group_from_prim(
    prim: Usd.Prim,
    blendshape: BlendShapeNode,
    input_target_index: int,
    parent_directory_index: int,
) -> int:
    """Add a target group, or update an existing target with the same name."""
    target_group_name = prim.GetName()
    existing_index = find_child_blendshape_target(
        blendshape, parent_directory_index, target_group_name
    )
    if existing_index is not None:
        input_geometry_node = get_blendshape_input_shape(blendshape, input_target_index)
        if input_geometry_node is None:
            raise RuntimeError(f"No input geometry connected to target {input_target_index}.")
        input_geometry = get_dag_path(input_geometry_node)
        target_group = blendshape.input_target[input_target_index].input_target_group[
            existing_index
        ]
        with preserve_root_target_directory(blendshape):
            target_group.input_target_item.clear()
            apply_blendshape_target_group_from_prim(
                prim,
                blendshape,
                input_geometry,
                input_target_index,
                existing_index,
            )

        return existing_index

    return add_target_group_from_prim(
        prim,
        blendshape,
        input_target_index,
        parent_directory_index,
    )


def import_blendshape_target_group_directory_contents_from_prim(
    prim: Usd.Prim,
    blendshape: BlendShapeNode,
    input_target_index: int,
    parent_directory_index: int,
) -> None:
    for child in prim.GetChildren():
        child: Usd.Prim = child  # noqa
        if child.IsA("Scope"):
            import_blendshape_target_group_directory_from_prim(
                child, blendshape, input_target_index, parent_directory_index
            )
        if child.IsA("BlendShape"):
            add_or_apply_target_group_from_prim(
                child, blendshape, input_target_index, parent_directory_index
            )


def import_blendshape_target_group_directory_from_prim(
    prim: Usd.Prim,
    blendshape: BlendShapeNode,
    input_target_index: int,
    parent_directory_index: int,
    merge_directories: bool = True,
) -> None:
    """Create a directory (and everything below it) under parent_directory_index."""
    directory_index = None
    name = prim.GetDisplayName() or prim.GetName()
    if merge_directories:
        directory_index = find_child_blendshape_target(blendshape, parent_directory_index, name)
    if directory_index is None:
        directory_index = add_target_directory(blendshape, name, parent_directory_index)

    return import_blendshape_target_group_directory_contents_from_prim(
        prim,
        blendshape,
        input_target_index,
        directory_index,
    )
