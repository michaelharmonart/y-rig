from typing import Literal

from maya import cmds

from yrig.maya_api.node import (
    DistanceBetweenNode,
    MultiplyDivideNode,
)

Axis = Literal["X", "Y", "Z"]
NodeInput = str | float | int


def build_stretchy_ik(
    name: str,
    root_reference: str,
    ik_control: str,
    upper_joint: str,
    lower_joint: str,
    end_joint: str,
    stretch_attr: str = "stretch",
    drive_length_joint: bool = False,
    len_joint: str = "",
    down_axis: Axis = "X",
    soft_range: float = 0.05,
) -> str:
    """
    Stretchy IK with an animator-controlled maximum-length limit.

    stretch = 0.0 : no extension
    stretch = 0.2 : maximum 1.2x original length
    stretch = 1.0 : unrestricted stretch

    Supports positive and negative X, Y, and Z joint orientations.
    Signed joint translations are preserved automatically.

    The limit is a hard cap (no soft ramp), avoiding knee re-bending.
    soft_range is retained for API compatibility but no longer used.

    Returns:
        Output plug containing the final stretch ratio.
    """

    if down_axis not in ("X", "Y", "Z"):
        raise ValueError(f"Invalid down axis: {down_axis}")

    if drive_length_joint and not len_joint:
        raise ValueError("len_joint required when drive_length_joint=True")

    # -------------------------------------------------
    # Cache original joint lengths
    # -------------------------------------------------

    upper_length_plug = f"{lower_joint}.translate{down_axis}"
    lower_length_plug = f"{end_joint}.translate{down_axis}"

    upper_length = cmds.getAttr(upper_length_plug)
    lower_length = cmds.getAttr(lower_length_plug)

    original_length = abs(upper_length) + abs(lower_length)

    if original_length <= 1e-8:
        raise ValueError(
            f"Original IK length must be positive. Check joint orientation along {down_axis}."
        )

    # -------------------------------------------------
    # Animator attribute
    # -------------------------------------------------

    if not cmds.attributeQuery(
        stretch_attr,
        node=ik_control,
        exists=True,
    ):
        cmds.addAttr(
            ik_control,
            longName=stretch_attr,
            attributeType="double",
            minValue=0.0,
            maxValue=1.0,
            defaultValue=0.1,
            keyable=True,
        )

    stretch_plug = f"{ik_control}.{stretch_attr}"

    # -------------------------------------------------
    # Helpers for native Maya utility nodes
    # -------------------------------------------------

    def md(
        suffix: str,
        operation: int,
        input1: NodeInput,
        input2: NodeInput,
    ) -> str:
        node = cmds.createNode(
            "multiplyDivide",
            name=f"{name}_{suffix}",
        )

        cmds.setAttr(f"{node}.operation", operation)  # type:ignore

        for attr, value in (
            ("input1X", input1),
            ("input2X", input2),
        ):
            plug = f"{node}.{attr}"

            if isinstance(value, str):
                cmds.connectAttr(value, plug, force=True)
            else:
                cmds.setAttr(plug, value)  # type:ignore

        return f"{node}.outputX"

    def subtract(
        suffix: str,
        a: NodeInput,
        b: NodeInput,
    ) -> str:
        node = cmds.createNode(
            "plusMinusAverage",
            name=f"{name}_{suffix}",
        )

        cmds.setAttr(f"{node}.operation", 2)  # type:ignore

        for i, value in enumerate((a, b)):
            plug = f"{node}.input1D[{i}]"

            if isinstance(value, str):
                cmds.connectAttr(value, plug, force=True)
            else:
                cmds.setAttr(plug, value)  # type:ignore

        return f"{node}.output1D"

    def condition(
        suffix: str,
        first: NodeInput,
        second: NodeInput,
        true: NodeInput,
        false: NodeInput,
    ) -> str:
        node = cmds.createNode(
            "condition",
            name=f"{name}_{suffix}",
        )

        # Greater than.
        cmds.setAttr(f"{node}.operation", 2)  # type:ignore

        values = {
            "firstTerm": first,
            "secondTerm": second,
            "colorIfTrueR": true,
            "colorIfFalseR": false,
        }

        for attr, value in values.items():
            plug = f"{node}.{attr}"

            if isinstance(value, str):
                cmds.connectAttr(value, plug, force=True)
            else:
                cmds.setAttr(plug, value)  # type:ignore

        return f"{node}.outColorR"

    # -------------------------------------------------
    # Distance and raw stretch ratio
    # -------------------------------------------------

    distance = DistanceBetweenNode.create(
        name=f"{name}_stretch_distance",
    )

    distance.input_matrix1.connect_from(f"{root_reference}.worldMatrix[0]")

    distance.input_matrix2.connect_from(f"{ik_control}.worldMatrix[0]")

    ratio = MultiplyDivideNode.create(
        name=f"{name}_stretch_ratio",
    )

    ratio.operation.set(2)
    ratio.input1.x.connect_from(distance.distance)
    ratio.input2.x.set(original_length)

    raw_ratio = f"{ratio}.outputX"

    # -------------------------------------------------
    # Prevent compression
    # -------------------------------------------------

    extension_ratio = condition(
        "non_compress",
        raw_ratio,
        1.0,
        raw_ratio,
        1.0,
    )

    # -------------------------------------------------
    # Maximum ratio from the stretch slider
    #
    # cap = 1 + 0.8 * stretch / (1 - stretch)
    #
    # At stretch=1, the separate full-stretch
    # condition below bypasses the cap.
    # -------------------------------------------------

    remaining = subtract(
        "stretch_remaining",
        1.0,
        stretch_plug,
    )

    safe_remaining = condition(
        "safe_remaining",
        remaining,
        0.0001,
        remaining,
        0.0001,
    )

    scaled_stretch = md(
        "stretch_scaled",
        1,
        stretch_plug,
        0.8,
    )

    extension_limit = md(
        "extension_limit",
        2,
        scaled_stretch,
        safe_remaining,
    )

    cap_node = cmds.createNode(
        "plusMinusAverage",
        name=f"{name}_stretch_cap",
    )

    cmds.setAttr(f"{cap_node}.input1D[0]", 1.0)  # type:ignore

    cmds.connectAttr(
        extension_limit,
        f"{cap_node}.input1D[1]",
    )

    cap = f"{cap_node}.output1D"

    # -------------------------------------------------
    # Hard stretch limit
    #
    # Use the actual extension ratio until reaching
    # the cap, preventing premature knee re-bending.
    # -------------------------------------------------

    limited_ratio = condition(
        "stretch_cutoff",
        extension_ratio,
        cap,
        cap,
        extension_ratio,
    )

    # At stretch=1, bypass the limiter entirely.
    final_ratio = condition(
        "full_stretch",
        stretch_plug,
        0.999999,
        extension_ratio,
        limited_ratio,
    )

    # -------------------------------------------------
    # Drive the joint lengths
    #
    # The multiplyDivide X and Y channels are used
    # as independent calculation channels, regardless
    # of the joint's actual primary axis.
    # -------------------------------------------------

    lengths = MultiplyDivideNode.create(
        name=f"{name}_stretch_lengths",
    )

    # Preserve the original signed segment lengths.
    lengths.input1.x.set(upper_length)
    lengths.input1.y.set(lower_length)

    lengths.input2.x.connect_from(final_ratio)
    lengths.input2.y.connect_from(final_ratio)

    lengths.output.x.connect_to(upper_length_plug)
    lengths.output.y.connect_to(lower_length_plug)

    # -------------------------------------------------
    # Optional length joint
    # -------------------------------------------------

    if drive_length_joint:
        len_plug = f"{len_joint}.translate{down_axis}"
        rest_len = cmds.getAttr(len_plug)

        # Determine the length joint's own orientation.
        sign = -1.0 if rest_len < 0.0 else 1.0

        signed_distance = md(
            "signed_distance",
            1,
            f"{distance}.distance",
            sign,
        )

        # Calculate the total stretched limb length
        # independently of the individual segment signs.
        stretched_length = md(
            "limb_stretched_length",
            1,
            final_ratio,
            original_length * sign,
        )

        # Below full extension, follow the actual distance.
        # Above full extension, respect the stretch cap.
        length_output = condition(
            "length_joint_selection",
            raw_ratio,
            1.0,
            stretched_length,
            signed_distance,
        )

        cmds.connectAttr(
            length_output,
            len_plug,
            force=True,
        )

    return final_ratio
