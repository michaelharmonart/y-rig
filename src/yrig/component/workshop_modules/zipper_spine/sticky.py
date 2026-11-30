from maya import cmds
from maya.api.OpenMaya import MMatrix

from .zipper import ZipperInfo


def get_world_matrix(transform: str) -> MMatrix:
    return MMatrix(
        cmds.xform(
            transform,
            query=True,
            worldSpace=True,
            matrix=True,
        )
    )


def create_sticky_attributes(
    control: str,
    arc_length: float,
) -> tuple[str, str, str]:

    if arc_length <= 0.0:
        raise ValueError("Zipper arc length must be greater than zero.")

    attributes = [
        ("zipper_sticky_top", "Zipper Sticky Top", 0.0),
        ("zipper_sticky_bottom", "Zipper Sticky Bottom", 0.0),
        ("zipper_sticky_falloff", "Zipper Sticky Falloff", 2.0),
    ]

    for attr, nice_name, default in attributes:
        is_falloff = attr.endswith("falloff")

        if cmds.attributeQuery(attr, node=control, exists=True):
            continue

        cmds.addAttr(
            control,
            longName=attr,
            niceName=nice_name,
            attributeType="double",
            minValue=0.01 if is_falloff else 0.0,
            maxValue=10.0 if is_falloff else arc_length,
            defaultValue=default,
            keyable=True,
        )

    normalized_outputs: list[str] = []

    for direction in ("top", "bottom"):
        attr = f"{control}.zipper_sticky_{direction}"

        remap = cmds.createNode(
            "remapValue",
            name=f"zipper_sticky_{direction}_normalize_RMV",
        )

        cmds.setAttr(f"{remap}.inputMin", 0.0)  # type:ignore
        cmds.setAttr(f"{remap}.inputMax", arc_length)  # type:ignore

        cmds.setAttr(f"{remap}.outputMin", 0.0)  # type:ignore
        cmds.setAttr(f"{remap}.outputMax", 1.0)  # type:ignore

        cmds.connectAttr(
            attr,
            f"{remap}.inputValue",
        )

        normalized_outputs.append(f"{remap}.outValue")

    return (
        normalized_outputs[0],
        normalized_outputs[1],
        f"{control}.zipper_sticky_falloff",
    )


# -----------------------------------
# Sticky midpoint
# -----------------------------------


def create_sticky_midpoint(
    name: str,
    left_control: str,
    right_control: str,
    guts: str,
) -> str:

    midpoint = cmds.createNode(
        "transform",
        name=f"{name}_midpoint",
        parent=guts,
    )

    blend = cmds.createNode(
        "blendMatrix",
        name=f"{name}_midpoint_BM",
    )

    cmds.connectAttr(
        f"{left_control}.worldMatrix[0]",
        f"{blend}.inputMatrix",
    )

    cmds.connectAttr(
        f"{right_control}.worldMatrix[0]",
        f"{blend}.target[0].targetMatrix",
    )

    cmds.setAttr(
        f"{blend}.target[0].weight",
        0.5,  # type:ignore
    )

    # Convert midpoint world matrix to guts space.
    local_matrix = cmds.createNode(
        "multMatrix",
        name=f"{name}_midpoint_local_MM",
    )

    cmds.connectAttr(
        f"{blend}.outputMatrix",
        f"{local_matrix}.matrixIn[0]",
    )

    cmds.connectAttr(
        f"{guts}.worldInverseMatrix[0]",
        f"{local_matrix}.matrixIn[1]",
    )

    cmds.connectAttr(
        f"{local_matrix}.matrixSum",
        f"{midpoint}.offsetParentMatrix",
    )

    return midpoint


# -----------------------------------
# Sticky propagation
# -----------------------------------


def connect_sticky_weight(
    name: str,
    top_attr: str,
    bottom_attr: str,
    falloff_attr: str,
    index: int,
    count: int,
) -> str:

    step = 1.0 / count

    # Controls are ordered bottom -> top.
    bottom_full = (index + 1) * step
    top_full = (count - index) * step

    # Convert falloff from number of controls
    # to normalized zipper distance.
    falloff = cmds.createNode(
        "multiplyDivide",
        name=f"{name}_falloff_MD",
    )

    cmds.connectAttr(
        falloff_attr,
        f"{falloff}.input1X",
    )

    cmds.setAttr(
        f"{falloff}.input2X",
        step,  # type:ignore
    )

    def create_direction_remap(
        direction: str,
        driver_attr: str,
        full_position: float,
    ) -> str:

        start = cmds.createNode(
            "plusMinusAverage",
            name=f"{name}_{direction}_start_PMA",
        )

        cmds.setAttr(f"{start}.operation", 2)  # type:ignore

        cmds.setAttr(
            f"{start}.input1D[0]",
            full_position,  # type:ignore
        )

        cmds.connectAttr(
            f"{falloff}.outputX",
            f"{start}.input1D[1]",
        )

        clamp = cmds.createNode(
            "clamp",
            name=f"{name}_{direction}_start_CLAMP",
        )

        cmds.setAttr(f"{clamp}.minR", 0.0)  # type:ignore
        cmds.setAttr(f"{clamp}.maxR", 1.0)  # type:ignore

        cmds.connectAttr(
            f"{start}.output1D",
            f"{clamp}.inputR",
        )

        remap = cmds.createNode(
            "remapValue",
            name=f"{name}_{direction}_RMV",
        )

        cmds.connectAttr(
            driver_attr,
            f"{remap}.inputValue",
        )

        cmds.connectAttr(
            f"{clamp}.outputR",
            f"{remap}.inputMin",
        )

        cmds.setAttr(
            f"{remap}.inputMax",
            full_position,  # type:ignore
        )

        cmds.setAttr(f"{remap}.outputMin", 0.0)  # type:ignore
        cmds.setAttr(f"{remap}.outputMax", 1.0)  # type:ignore

        # Smooth interpolation.
        cmds.setAttr(
            f"{remap}.value[0].value_Interp",
            2,  # type:ignore
        )

        return f"{remap}.outValue"

    top_weight = create_direction_remap(
        direction="top",
        driver_attr=top_attr,
        full_position=top_full,
    )

    bottom_weight = create_direction_remap(
        direction="bottom",
        driver_attr=bottom_attr,
        full_position=bottom_full,
    )

    # Combine both propagation directions.
    weight_sum = cmds.createNode(
        "plusMinusAverage",
        name=f"{name}_weight_PMA",
    )

    cmds.connectAttr(
        top_weight,
        f"{weight_sum}.input1D[0]",
    )

    cmds.connectAttr(
        bottom_weight,
        f"{weight_sum}.input1D[1]",
    )

    weight_clamp = cmds.createNode(
        "clamp",
        name=f"{name}_weight_CLAMP",
    )

    cmds.setAttr(f"{weight_clamp}.minR", 0.0)  # type:ignore
    cmds.setAttr(f"{weight_clamp}.maxR", 1.0)  # type:ignore

    cmds.connectAttr(
        f"{weight_sum}.output1D",
        f"{weight_clamp}.inputR",
    )

    return f"{weight_clamp}.outputR"


# -----------------------------------
# Sticky joint driver
# -----------------------------------


def drive_sticky_joint(
    name: str,
    joint: str,
    control: str,
    midpoint: str,
    weight_plug: str,
    guts: str,
    preserve_rest_offset: bool = True,
) -> str:

    # -----------------------------------
    # Capture rest difference
    # -----------------------------------

    control_matrix = get_world_matrix(control)
    midpoint_matrix = get_world_matrix(midpoint)

    if preserve_rest_offset:
        rest_offset = control_matrix * midpoint_matrix.inverse()
    else:
        rest_offset = MMatrix()

    # -----------------------------------
    # Reconstruct sticky target
    # -----------------------------------

    target_matrix = cmds.createNode(
        "multMatrix",
        name=f"{name}_target_MM",
    )

    cmds.setAttr(
        f"{target_matrix}.matrixIn[0]",
        *list(rest_offset),
        type="matrix",
    )

    cmds.connectAttr(
        f"{midpoint}.worldMatrix[0]",
        f"{target_matrix}.matrixIn[1]",
    )

    # -----------------------------------
    # Blend normal and sticky matrices
    # -----------------------------------

    blend = cmds.createNode(
        "blendMatrix",
        name=f"{name}_BM",
    )

    cmds.connectAttr(
        f"{control}.worldMatrix[0]",
        f"{blend}.inputMatrix",
    )

    cmds.connectAttr(
        f"{target_matrix}.matrixSum",
        f"{blend}.target[0].targetMatrix",
    )

    cmds.connectAttr(
        weight_plug,
        f"{blend}.target[0].weight",
    )

    # Avoid introducing scale or shear blending.
    cmds.setAttr(
        f"{blend}.target[0].scaleWeight",
        0.0,  # type:ignore
    )

    cmds.setAttr(
        f"{blend}.target[0].shearWeight",
        0.0,  # type:ignore
    )

    # -----------------------------------
    # Convert to local space
    # -----------------------------------

    driver = cmds.createNode(
        "transform",
        name=f"{name}_driver",
        parent=guts,
    )

    local_matrix = cmds.createNode(
        "multMatrix",
        name=f"{name}_local_MM",
    )

    cmds.connectAttr(
        f"{blend}.outputMatrix",
        f"{local_matrix}.matrixIn[0]",
    )

    cmds.connectAttr(
        f"{guts}.worldInverseMatrix[0]",
        f"{local_matrix}.matrixIn[1]",
    )

    cmds.connectAttr(
        f"{local_matrix}.matrixSum",
        f"{driver}.offsetParentMatrix",
    )

    # Let Maya handle the joint orientation
    # and existing joint hierarchy.
    cmds.parentConstraint(
        driver,
        joint,
        maintainOffset=True,
    )

    return driver


# -----------------------------------
# Build complete sticky system
# -----------------------------------


def build_sticky_zipper(
    left: ZipperInfo,
    right: ZipperInfo,
    attribute_control: str,
    guts: str,
    name: str = "zipper",
    preserve_rest_offset: bool = True,
) -> list[str]:

    count = len(left.sub_controls)

    if not (count == len(right.sub_controls) == len(left.joints) == len(right.joints)):
        raise ValueError("Sticky zipper requires matching control and joint counts on both sides.")

    if count == 0:
        return []

    average_arc_length = 20  # (left.arc_length + right.arc_length) / 2.0

    top_attr, bottom_attr, falloff_attr = create_sticky_attributes(
        control=attribute_control,
        arc_length=average_arc_length,
    )

    midpoints: list[str] = []

    for index, (
        left_ctrl,
        right_ctrl,
        left_joint,
        right_joint,
    ) in enumerate(
        zip(
            left.sub_controls,
            right.sub_controls,
            left.joints,
            right.joints,
            strict=True,
        )
    ):
        pair_name = f"{name}_{index + 1:02d}"

        # Shared live midpoint.
        midpoint = create_sticky_midpoint(
            name=pair_name,
            left_control=left_ctrl.transform,
            right_control=right_ctrl.transform,
            guts=guts,
        )

        midpoints.append(midpoint)

        # Shared sticky weight.
        weight = connect_sticky_weight(
            name=pair_name,
            top_attr=top_attr,
            bottom_attr=bottom_attr,
            falloff_attr=falloff_attr,
            index=index,
            count=count,
        )

        # Left sticky driver.
        drive_sticky_joint(
            name=f"{pair_name}_L_sticky",
            joint=left_joint,
            control=left_ctrl.transform,
            midpoint=midpoint,
            weight_plug=weight,
            guts=guts,
            preserve_rest_offset=preserve_rest_offset,
        )

        # Right sticky driver.
        drive_sticky_joint(
            name=f"{pair_name}_R_sticky",
            joint=right_joint,
            control=right_ctrl.transform,
            midpoint=midpoint,
            weight_plug=weight,
            guts=guts,
            preserve_rest_offset=preserve_rest_offset,
        )

    return midpoints
