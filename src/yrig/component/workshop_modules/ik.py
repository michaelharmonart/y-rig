from yrig.control import set_override_color
from dataclasses import dataclass

from maya import cmds

from yrig.control.core import Control, create_control
from yrig.transform.utils import (
    convert_to_matrix,
    create_transform,
    get_plane_normal,
    get_position,
    match_location,
)

from .module_shared import module_space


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
