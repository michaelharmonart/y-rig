from dataclasses import dataclass
from typing import Literal

from maya import cmds

from yrig.control import set_override_color
from yrig.control.core import Control, create_control
from yrig.transform.utils import (
    convert_to_matrix,
    create_transform,
    get_plane_normal,
    get_position,
    match_location,
)

from .module_shared import module_space

Axis = Literal["X", "Y", "Z"]
NodeInput = str | float | int


@dataclass
class SplineCVData:
    cv: str
    cluster: str
    handle: str
    control: Control


@dataclass
class SplineControlData:
    curve: str
    controls: list[Control]
    clusters: list[SplineCVData]
    cluster_grp: str
    control_grp: str


@dataclass
class IKData:
    start_joint: str
    end_joint: str
    handle: str
    effector: str
    spline_curve: str
    type: str
    pole_vector: str


def create_IK_rotate_plane(  # noqa: N802
    name: str,
    start_joint: str,
    end_joint: str,
    mid_joint: str,
    pole_vector_guide: str,
    auto_pv: bool = False,
    mirror_pv: bool = False,
) -> IKData:

    # --------------------------------------------------
    # Generate the PV BEFORE creating the IK solver.
    # --------------------------------------------------

    if auto_pv:
        pv = generate_auto_pv(
            [start_joint, mid_joint, end_joint],
            f"{name}_PV",
            mirror=mirror_pv,
        )
    else:
        pv = pole_vector_guide

    pv_loc = cmds.spaceLocator(name=f"{name}_pv_loc")[0]

    match_location(pv_loc, pv)  # type:ignore

    if mirror_pv:
        cmds.setAttr(f"{pv_loc}.scaleX", -1)  # type:ignore

    if auto_pv:
        cmds.delete(pv)

    # --------------------------------------------------
    # Create the IK solver.
    # --------------------------------------------------

    ik_handle, effector = cmds.ikHandle(  # type:ignore
        name=f"{name}_IK_handle",
        startJoint=start_joint,
        endEffector=end_joint,
        solver="ikRPsolver",
    )

    # --------------------------------------------------
    # Restore the intended bending plane.
    # --------------------------------------------------

    cmds.poleVectorConstraint(
        pv_loc,  # type:ignore
        ik_handle,
    )

    return IKData(
        start_joint=start_joint,
        end_joint=end_joint,
        handle=ik_handle,
        effector=effector,
        spline_curve="",
        type="rotate_plane",
        pole_vector=pv_loc,  # type:ignore
    )


def generate_auto_pv(joints: list, name: str = "pv_name", mirror: bool = False) -> str:

    p0 = get_position(joints[0])
    p1 = get_position(joints[1])
    p2 = get_position(joints[2])

    limb_dir = p2 - p0
    limb_dir.normalize()

    normal = get_plane_normal(joints[0], joints[1], joints[2])
    normal.normalize()

    # stable PV direction (THIS is the fix)
    pv_dir = normal ^ limb_dir
    pv_dir.normalize()

    # distance scale
    first_dist = (p1 - p0).length()
    second_dist = (p2 - p1).length()
    avg_dist = (first_dist + second_dist) * -1

    mid_pos = p1

    pv_pos = mid_pos + (pv_dir * avg_dist)

    pv_matrix = convert_to_matrix(pos=(pv_pos.x, pv_pos.y, pv_pos.z))

    pv_object = create_transform(name=name, parent=None, transform=pv_matrix)
    if mirror:
        cmds.setAttr(f"{pv_object}.scaleX", -1)  # type:ignore

    return pv_object


def create_IK_single_chain(  # noqa: N802
    name: str,
    start_joint: str,
    end_joint: str,
) -> IKData:
    ik_handle, effector = cmds.ikHandle(  # type:ignore
        name=f"{name}_IK_handle", startJoint=start_joint, endEffector=end_joint, solver="ikSCsolver"
    )

    handle = IKData(
        start_joint=start_joint,
        end_joint=end_joint,
        handle=ik_handle,
        effector=effector,
        spline_curve="",
        type="single_chain",
        pole_vector="",
    )

    return handle


def create_IK_spline(  # noqa: N802
    name: str,
    start_joint: str,
    end_joint: str,
    curve: str | None = None,
    duplicate_curve: bool = False,
    num_spans: int = 1,
    simplify_curve: bool = False,
    root_on_curve: bool = True,
    curve_parent: str | None = "logic",
    cv_count: int | None = None,
) -> IKData:

    # --------------------------------------------------
    # Use an existing curve.
    # --------------------------------------------------

    if curve:
        if not cmds.objExists(curve):
            raise ValueError(f"Curve does not exist: {curve}")

        # Resolve the transform if a curve shape was supplied.
        if cmds.nodeType(curve) == "nurbsCurve":
            curve = cmds.listRelatives(
                curve,
                parent=True,
                fullPath=True,
            )[0]

        if duplicate_curve:
            curve = cmds.duplicate(
                curve,
                name=f"{name}_IK_curve",
                returnRootsOnly=True,
            )[0]

        if cv_count is not None:
            if cv_count < 2:
                raise ValueError("Spline must have at least 2 CVs.")

            degree = min(3, cv_count - 1)
            spans = cv_count - degree

            cmds.rebuildCurve(
                curve,
                constructionHistory=False,
                replaceOriginal=True,
                rebuildType=0,
                endKnots=1,
                keepRange=0,
                keepControlPoints=False,
                keepEndPoints=True,
                keepTangents=False,
                spans=spans,
                degree=degree,
            )

        ik_handle, effector = cmds.ikHandle(  # type:ignore
            name=f"{name}_IK_handle",
            startJoint=start_joint,
            endEffector=end_joint,
            solver="ikSplineSolver",
            curve=curve,
            createCurve=False,
            parentCurve=False,
            snapCurve=False,
            rootOnCurve=root_on_curve,
        )

        owns_curve = duplicate_curve

    # --------------------------------------------------
    # Generate a curve from the joint chain.
    # --------------------------------------------------

    else:
        ik_handle, effector, curve = cmds.ikHandle(  # type:ignore
            name=f"{name}_IK_handle",
            startJoint=start_joint,
            endEffector=end_joint,
            solver="ikSplineSolver",
            createCurve=True,
            parentCurve=False,
            simplifyCurve=simplify_curve,
            numSpans=num_spans,
            rootOnCurve=root_on_curve,
        )

        curve = cmds.rename(
            curve,
            f"{name}_IK_curve",
        )

        owns_curve = True

    # --------------------------------------------------
    # Organize generated nodes.
    # --------------------------------------------------

    if curve_parent and owns_curve:
        curve = cmds.parent(curve, curve_parent)[0]

    # --------------------------------------------------
    # Return IK data.
    # --------------------------------------------------

    return IKData(
        start_joint=start_joint,
        end_joint=end_joint,
        handle=ik_handle,
        effector=effector,
        spline_curve=curve,
        type="spline",
        pole_vector="",
    )


def build_spline_controls(
    name: str,
    ik: IKData,
    parent: str,
    guts: str,
    control_space: list,
    control_size: float = 1.0,
    control_shape: str = "sphere",
    color: tuple = (0.957, 0.725, 0.259),
) -> SplineControlData:

    curve = ik.spline_curve

    if not curve or not cmds.objExists(curve):
        raise ValueError("IK spline curve does not exist.")

    # --------------------------------------------------
    # Create groups.
    # --------------------------------------------------

    cluster_grp = create_transform(
        name=f"{name}_cluster_grp",
        parent=guts,
    )

    control_grp = create_transform(
        name=f"{name}_control_grp",
        parent=parent,
    )

    # --------------------------------------------------
    # Collect curve CVs.
    # --------------------------------------------------

    cvs = (
        cmds.ls(
            f"{curve}.cv[*]",
            flatten=True,
        )
        or []
    )

    controls = []
    clusters = []

    # --------------------------------------------------
    # Create a cluster and control for each CV.
    # --------------------------------------------------

    for i, cv in enumerate(cvs):
        cv_name = f"{name}_{i:02d}"

        # Get the actual CV position in world space.
        position = cmds.pointPosition(cv, world=True)

        cluster, handle = cmds.cluster(  # type:ignore
            cv,
            name=f"{cv_name}_cluster",
        )

        handle = cmds.parent(
            handle,
            cluster_grp,
        )[0]

        # Create a temporary transform at the CV position.
        temp = create_transform(
            name=f"{cv_name}_temp",
            parent=None,
        )

        cmds.xform(
            temp,
            worldSpace=True,
            translation=position,  # type:ignore
        )

        control = create_control(
            name=cv_name,
            parent=control_grp,
            transform=temp,
            size=control_size,
            control_shape=control_shape,
        )
        set_override_color(control=control, color=color)

        cmds.delete(temp)

        if control_space:
            module_space(
                control=control,
                space_list=control_space,
            )

        # Preserve the difference between the control
        # matrix and cluster handle matrix.
        cmds.parentConstraint(control.transform, handle, maintainOffset=True)

        controls.append(control)

        clusters.append(
            SplineCVData(
                cv=cv,
                cluster=cluster,
                handle=handle,
                control=control,
            )
        )

    cmds.setAttr(f"{cluster_grp}.visibility", 0)  # type:ignore

    return SplineControlData(
        curve=curve,
        controls=controls,
        clusters=clusters,
        cluster_grp=cluster_grp,
        control_grp=control_grp,
    )


def build_stretchy_single_chain_ik(
    name: str,
    root_reference: str,
    ik_control: str,
    end_joint: str,
    default_stretch: float = 1.0,
    default_compress: float = 1.0,
    stretch_attr: str = "stretch",
    compress_attr: str = "compress",
    down_axis: Axis = "X",
    scale_reference: str | None = None,
) -> str:
    """
    Build stretch and compression for a single-segment IK chain.

    Stretch:
        0.0 = no stretching
        0.2 = maximum 120% length
        1.0 = unrestricted stretching

    Compress:
        0.0 = no compression
        0.2 = minimum 80% length
        1.0 = unrestricted compression

    Supports positive and negative joint orientations.

    Assumes an existing IK handle and control setup.

    Returns:
        Output plug containing the final length ratio.
    """

    if down_axis not in ("X", "Y", "Z"):
        raise ValueError(f"Invalid down axis: {down_axis}")

    for value in (default_stretch, default_compress):
        if not 0.0 <= value <= 1.0:
            raise ValueError("Default values must be between 0 and 1.")

    # -------------------------------------------------
    # Cache original joint length
    # -------------------------------------------------

    length_plug = f"{end_joint}.translate{down_axis}"

    signed_length = cmds.getAttr(length_plug)
    original_length = abs(signed_length)

    if original_length <= 1e-8:
        raise ValueError(f"Invalid joint length along {down_axis}.")

    # -------------------------------------------------
    # Animator attributes
    # -------------------------------------------------

    for attr, default in (
        (stretch_attr, default_stretch),
        (compress_attr, default_compress),
    ):
        if not cmds.attributeQuery(
            attr,
            node=ik_control,
            exists=True,
        ):
            cmds.addAttr(
                ik_control,
                longName=attr,
                attributeType="double",
                minValue=0.0,
                maxValue=1.0,
                defaultValue=default,
                keyable=True,
            )

    stretch_plug = f"{ik_control}.{stretch_attr}"
    compress_plug = f"{ik_control}.{compress_attr}"

    # -------------------------------------------------
    # Native node helpers
    # -------------------------------------------------

    def set_input(plug: str, value: NodeInput) -> None:
        if isinstance(value, str):
            cmds.connectAttr(value, plug, force=True)
        else:
            cmds.setAttr(plug, value)  # type:ignore

    def md(
        suffix: str,
        operation: int,
        a: NodeInput,
        b: NodeInput,
    ) -> str:
        node = cmds.createNode(
            "multiplyDivide",
            name=f"{name}_{suffix}_MD",
        )

        cmds.setAttr(f"{node}.operation", operation)  # type:ignore

        set_input(f"{node}.input1X", a)
        set_input(f"{node}.input2X", b)

        return f"{node}.outputX"

    def pma(
        suffix: str,
        operation: int,
        a: NodeInput,
        b: NodeInput,
    ) -> str:
        node = cmds.createNode(
            "plusMinusAverage",
            name=f"{name}_{suffix}_PMA",
        )

        cmds.setAttr(f"{node}.operation", operation)  # type:ignore

        set_input(f"{node}.input1D[0]", a)
        set_input(f"{node}.input1D[1]", b)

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
            name=f"{name}_{suffix}_COND",
        )

        # Greater than.
        cmds.setAttr(f"{node}.operation", 2)  # type:ignore

        set_input(f"{node}.firstTerm", first)
        set_input(f"{node}.secondTerm", second)
        set_input(f"{node}.colorIfTrueR", true)
        set_input(f"{node}.colorIfFalseR", false)

        return f"{node}.outColorR"

    # -------------------------------------------------
    # Measure scale-independent distance
    # -------------------------------------------------

    distance = cmds.createNode(
        "distanceBetween",
        name=f"{name}_distance_DB",
    )

    for index, transform in enumerate((root_reference, ik_control), start=1):
        matrix_plug = f"{transform}.worldMatrix[0]"

        if scale_reference is not None:
            matrix = cmds.createNode(
                "multMatrix",
                name=f"{name}_distance_{index}_MM",
            )

            cmds.connectAttr(
                matrix_plug,
                f"{matrix}.matrixIn[0]",
            )

            cmds.connectAttr(
                f"{scale_reference}.worldInverseMatrix[0]",
                f"{matrix}.matrixIn[1]",
            )

            matrix_plug = f"{matrix}.matrixSum"

        cmds.connectAttr(
            matrix_plug,
            f"{distance}.inMatrix{index}",
        )

    raw_ratio = md(
        "raw_ratio",
        2,
        f"{distance}.distance",
        original_length,
    )

    # -------------------------------------------------
    # Maximum stretch limit
    #
    # max = 1 + 0.8 * stretch / (1 - stretch)
    # -------------------------------------------------

    remaining = pma(
        "stretch_remaining",
        2,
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
        "scaled_stretch",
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

    max_ratio = pma(
        "max_ratio",
        1,
        1.0,
        extension_limit,
    )

    stretch_limited = condition(
        "stretch_limit",
        raw_ratio,
        max_ratio,
        max_ratio,
        raw_ratio,
    )

    stretch_ratio = condition(
        "full_stretch",
        stretch_plug,
        0.999999,
        raw_ratio,
        stretch_limited,
    )

    # -------------------------------------------------
    # Minimum compression limit
    #
    # min = 1 - compress
    # -------------------------------------------------

    min_ratio = pma(
        "min_ratio",
        2,
        1.0,
        compress_plug,
    )

    # Prevent the joint chain from reaching zero length.
    safe_min_ratio = condition(
        "safe_min_ratio",
        min_ratio,
        0.0001,
        min_ratio,
        0.0001,
    )

    # -------------------------------------------------
    # Final ratio
    # -------------------------------------------------

    final_ratio = condition(
        "compression_limit",
        stretch_ratio,
        safe_min_ratio,
        stretch_ratio,
        safe_min_ratio,
    )

    # -------------------------------------------------
    # Drive signed joint length
    # -------------------------------------------------

    final_length = md(
        "final_length",
        1,
        final_ratio,
        signed_length,
    )

    cmds.connectAttr(
        final_length,
        length_plug,
        force=True,
    )

    return final_ratio
