from dataclasses import dataclass
from itertools import pairwise
from math import ceil

import maya.api.OpenMaya as om
from maya import cmds
from maya.api.OpenMaya import (
    MFn,
    MFnNurbsCurve,
    MMatrix,
    MPoint,
    MSelectionList,
    MSpace,
)

from yrig.component.workshop_modules.guide.core import GuideInfo
from yrig.component.workshop_modules.guide.curve import get_curve_point_matrix
from yrig.component.workshop_modules.module_shared import module_space
from yrig.control import Control, create_control, set_override_color
from yrig.joint import create_joint
from yrig.skin.split.tag import tag_for_weight_split
from yrig.spline.matrix_spline.build import matrix_spline_from_transforms

from .utils import get_closest_curve_matrix


@dataclass
class ZipperInfo:
    side: str
    main_controls: list[Control]
    sub_controls: list[Control]
    joints: list[str]
    lower_control_count: int
    arc_length: float


def debug_zipper_spacing(
    nodes: list[str],
    label: str = "",
) -> None:
    print(f"\n--- {label} ---")

    positions = [
        MPoint(
            *cmds.xform(
                node,
                query=True,
                worldSpace=True,
                translation=True,
            )
        )
        for node in nodes
    ]

    distances = [a.distanceTo(b) for a, b in pairwise(positions)]

    if not distances:
        return

    average = sum(distances) / len(distances)

    for i, distance in enumerate(distances):
        ratio = distance / average if average else 0.0

        warning = " <-- LARGE GAP" if ratio > 1.5 else ""

        print(f"{nodes[i]} -> {nodes[i + 1]}: {distance:.3f} | {ratio:.2f}x average{warning}")


def build_zipper_spline(
    side: str,
    main_controls: list[Control],
    sub_controls: list[Control],
    guts: str,
    joint_par: str,
    degree: int = 2,
    weight_split_degree: int = 2,
) -> list[str]:

    if len(main_controls) < 2 or not sub_controls:
        return []

    # -----------------------------------
    # Matrix spline
    # -----------------------------------

    matrix_spline_from_transforms(
        name=f"zipper_{side}_ms",
        pinned_transforms=[ctrl.offset for ctrl in sub_controls],
        cv_transforms=[ctrl.transform for ctrl in main_controls],
        parent=guts,
        degree=min(degree, len(main_controls) - 1),
        # Output orientation - Y down chain
        primary_axis=(0, 1, 0),
        secondary_axis=(0, 0, 1),
        # Orientation behavior
        align_tangent=True,
        interpolate_rotation=True,
        twist=True,
        # Disable automatic scaling
        stretch=False,
        interpolate_scale=False,
    )

    # -----------------------------------
    # Skin weight splitting
    # -----------------------------------

    joints: list[str] = []
    jnt_par = joint_par

    for i, ctrl in enumerate(sub_controls):
        jnt = create_joint(
            name=f"zipper_{i + 1:02d}_{side}",
            transform=ctrl.transform,
            parent=jnt_par,
            connect=False,
        )

        joints.append(jnt)
        jnt_par = jnt

    if len(joints) >= 2:
        tag_for_weight_split(
            influence=joints[0],
            split_influences=joints,
            degree=min(weight_split_degree, len(joints) - 1),
        )

    return joints


def build_zipper_sub_controls(
    side: str,
    curve: str,
    color: tuple,
    sub_spine: list[Control],
    parent: str,
    size: float = 1.0,
    spacing_multiplier: float = 1.5,
    start_percent: float = 1.0,
    lower_count_override: int | None = None,
) -> list[Control]:

    if not sub_spine:
        return []

    if spacing_multiplier <= 0.0:
        raise ValueError("spacing_multiplier must be greater than zero")

    # spacing = get_average_control_distance(sub_spine) * spacing_multiplier
    spacing = get_average_curve_spacing(curve, sub_spine) * spacing_multiplier

    selection = MSelectionList()
    selection.add(curve)
    dag_path = selection.getDagPath(0)

    if dag_path.node().hasFn(MFn.kTransform):
        dag_path.extendToShape()

    curve_fn = MFnNurbsCurve(dag_path)

    min_param, max_param = curve_fn.knotDomain
    param_range = max_param - min_param

    sub_controls: list[Control] = []
    mapping: list[tuple[Control, Control]] = []

    control_index = 1

    # Lower zipper sub-controls
    if spacing > 0.0:
        end_percent = get_closest_curve_percent(
            curve=curve,
            transform=sub_spine[0].transform,
        )

        start_param = min_param + param_range * start_percent
        end_param = min_param + param_range * end_percent

        start_length = curve_fn.findLengthFromParam(start_param)
        end_length = curve_fn.findLengthFromParam(end_param)

        available_length = abs(end_length - start_length)

        if available_length > 1e-6:
            lower_control_count = (
                lower_count_override
                if lower_count_override is not None
                else max(1, ceil(available_length / spacing))
            )

            if lower_control_count < 0:
                raise ValueError("Lower control count cannot be negative.")

            length_step = (end_length - start_length) / max(1, lower_control_count)

            # length_step = (end_length - start_length) / lower_control_count

            for i in range(lower_control_count):
                length = start_length + length_step * i

                parameter = curve_fn.findParamFromLength(length)

                percent = (parameter - min_param) / param_range

                matrix = get_curve_point_matrix(
                    curve=curve,
                    parameter=percent,
                    tangent_orient=False,
                    aim_axis="y",
                )

                ctrl = create_control(
                    name=f"zipper_sub_{control_index:02d}_{side}",
                    parent=parent,
                    transform=MMatrix(matrix),
                    size=size,
                    control_shape="sphere",
                )
                set_override_color(
                    control=ctrl,
                    color=color,
                )
                if side == "R":
                    cmds.setAttr(f"{ctrl.offset}.scaleX", -1)  # type:ignore

                sub_controls.append(ctrl)
                control_index += 1

    # Spine-matched zipper sub-controls
    for spine_ctrl in sub_spine:
        matrix = get_closest_curve_matrix(
            curve=curve,
            transform=spine_ctrl.transform,
        )

        ctrl = create_control(
            name=f"zipper_sub_{control_index:02d}_{side}",
            parent=parent,
            transform=MMatrix(matrix),
            size=size,
            control_shape="sphere",
        )
        set_override_color(
            control=ctrl,
            color=color,
        )

        if side == "R":
            cmds.setAttr(f"{ctrl.offset}.scaleX", -1)  # type:ignore

        sub_controls.append(ctrl)
        mapping.append((ctrl, spine_ctrl))

        control_index += 1

    return sub_controls


def get_average_control_distance(controls: list[Control]) -> float:
    if len(controls) < 2:
        return 0.0

    positions = [
        MPoint(
            *cmds.xform(
                ctrl.transform,
                query=True,
                worldSpace=True,
                translation=True,
            )  # type: ignore
        )
        for ctrl in controls
    ]

    distances = [a.distanceTo(b) for a, b in pairwise(positions)]

    return sum(distances) / len(distances)


def get_closest_curve_percent(
    curve: str,
    transform: str,
) -> float:

    selection = MSelectionList()
    selection.add(curve)

    dag_path = selection.getDagPath(0)

    if dag_path.node().hasFn(om.MFn.kTransform):
        dag_path.extendToShape()

    curve_fn = MFnNurbsCurve(dag_path)

    position = cmds.xform(
        transform,
        query=True,
        worldSpace=True,
        translation=True,
    )

    _, parameter = curve_fn.closestPoint(
        MPoint(*position),  # type:ignore
        space=MSpace.kWorld,
    )

    min_param, max_param = curve_fn.knotDomain

    return (parameter - min_param) / (max_param - min_param)


def get_average_curve_spacing(
    curve: str,
    controls: list[Control],
) -> float:
    if len(controls) < 2:
        return 0.0

    selection = MSelectionList()
    selection.add(curve)
    dag_path = selection.getDagPath(0)

    if dag_path.node().hasFn(MFn.kTransform):
        dag_path.extendToShape()

    curve_fn = MFnNurbsCurve(dag_path)

    lengths = []

    for ctrl in controls:
        position = cmds.xform(
            ctrl.transform,
            query=True,
            worldSpace=True,
            translation=True,
        )

        _, parameter = curve_fn.closestPoint(
            MPoint(*position),  # type:ignore
            space=MSpace.kWorld,
        )

        lengths.append(curve_fn.findLengthFromParam(parameter))

    distances = [abs(b - a) for a, b in pairwise(lengths)]

    return sum(distances) / len(distances)


def build_zipper(
    guide_curve: GuideInfo,
    color_main: tuple,
    color_sub: tuple,
    lower_control_space: list[str],
    spine_drivers: list[str],
    spine_sub: list[Control],
    parent: str,
    size: float = 6.0,
    lower_control_count: int = 2,
    start_percent: float = 1.0,
    side: str = "M",
    sub_control_size: float = 2.0,
    sub_spacing_multiplier: float = 1.5,
    jnt_parent: str = "skel",
    guts: str = "logic",
) -> ZipperInfo:

    curve = guide_curve.name
    main_controls = []

    control_index = 1

    # Lower zipper controls
    if lower_control_count > 0:
        end_percent = get_closest_curve_percent(
            curve=curve,
            transform=spine_drivers[0],
        )

        percent_range = end_percent - start_percent
        step = percent_range / lower_control_count

        for i in range(lower_control_count):
            percent = start_percent + (step * i)

            matrix = get_curve_point_matrix(
                curve=curve,
                parameter=percent,
                tangent_orient=False,
                aim_axis="y",
            )

            ctrl = create_control(
                name=f"zipper_{control_index:02d}_{side}",
                parent=parent,
                transform=MMatrix(matrix),
                size=size,
                control_shape="sphere",
            )
            if side == "R":
                cmds.setAttr(f"{ctrl.offset}.scaleX", -1)  # type:ignore
            set_override_color(
                control=ctrl,
                color=color_main,
            )

            module_space(
                control=ctrl,
                space_list=lower_control_space,
            )

            main_controls.append(ctrl)

            control_index += 1

    # Spine-driven zipper controls
    for transform in spine_drivers:
        matrix = get_closest_curve_matrix(
            curve=curve,
            transform=transform,
        )

        ctrl = create_control(
            name=f"zipper_{control_index:02d}_{side}",
            parent=parent,
            transform=MMatrix(matrix),
            size=size,
            control_shape="sphere",
        )
        if side == "R":
            cmds.setAttr(f"{ctrl.offset}.scaleX", -1)  # type:ignore
        set_override_color(
            control=ctrl,
            color=color_main,
        )

        main_controls.append(ctrl)

        cmds.parentConstraint(
            transform,
            ctrl.offset,
            maintainOffset=True,
        )

        control_index += 1

    zipper_sub_controls = build_zipper_sub_controls(
        curve=curve,
        sub_spine=spine_sub,
        parent=parent,
        size=sub_control_size,
        side=side,
        spacing_multiplier=sub_spacing_multiplier,
        start_percent=start_percent,
        color=color_sub,
    )

    joints = build_zipper_spline(
        side=side,
        main_controls=main_controls,
        sub_controls=zipper_sub_controls,
        guts=guts,
        joint_par=jnt_parent,
    )

    return ZipperInfo(
        side=side,
        main_controls=main_controls,
        sub_controls=zipper_sub_controls,
        joints=joints,
        lower_control_count=(len(zipper_sub_controls) - len(spine_sub)),
        arc_length=float(cmds.arclen(curve)),
    )
