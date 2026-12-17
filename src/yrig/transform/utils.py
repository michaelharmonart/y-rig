from __future__ import annotations

import math
from typing import TYPE_CHECKING

from maya import cmds
from maya.api.OpenMaya import (
    MEulerRotation,
    MFnDagNode,
    MMatrix,
    MPoint,
    MSpace,
    MTransformationMatrix,
    MVector,
)

from yrig.maya_api.attribute import MatrixAttribute, ScalarAttribute
from yrig.maya_api.node import (
    ConditionNode,
    DistanceBetweenNode,
    EulerToQuatNode,
    QuatSlerpNode,
    QuatToEulerNode,
    SubtractNode,
)
from yrig.maya_api.utils import get_dag_path
from yrig.name import get_short_name
from yrig.transform.matrix import (
    get_world_matrix,
    multiply_matrices,
    set_local_matrix,
    set_world_matrix,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from yrig.control import Control


def partial_path_name(transform: str) -> str:
    """Returns the minimum path string necessary to uniquely identify the object."""
    dag_path = get_dag_path(transform)
    mfn_dag = MFnDagNode(dag_path)
    return mfn_dag.partialPathName()


def create_transform(
    name: str,
    parent: str | None = None,
    transform: str | MMatrix | None = None,
) -> str:
    """Create an transform node with optional parent and initial transform.

    Args:
        name: Name of the new node.
        parent: Optional parent transform.
        transform: ``None``, a transform name to match, or a world space ``MMatrix`` to apply.

    Returns:
        The created transform name.
    """
    if parent:
        created_transform = cmds.createNode("transform", name=name, parent=parent, skipSelect=True)
    else:
        created_transform = cmds.createNode("transform", name=name, skipSelect=True)
    if transform is None:
        pass
    elif isinstance(transform, str):
        match_transform(created_transform, transform)
    elif isinstance(transform, MMatrix):
        set_world_matrix(created_transform, transform, use_joint_orient=True)
    else:
        raise RuntimeError(f"{transform} is not a valid transform name or MMatrix")
    return created_transform


def get_transform(node: str) -> str:
    """Return the transform associated with a DAG node."""
    if cmds.objectType(node, isAType="transform"):
        return node

    transform = cmds.listRelatives(node, parent=True, type="transform")
    if not transform:
        raise RuntimeError(f"{node} has no parent transform")
    return transform[0]


def get_shapes(transform: str) -> list[str]:
    """Return the non-intermediate shape nodes parented under a transform.

    Queries the DAG hierarchy for shape children of *transform*, filtering
    out intermediate (construction-history) shapes so that only the
    renderable/visible shapes are returned.

    Args:
        transform: The name of the DAG transform node to inspect.

    Returns:
        A list of shape node names directly under the transform.

    Raises:
        RuntimeError: If *transform* has no child shape nodes.
    """
    # list the shapes of node
    shape_list: list[str] = cmds.listRelatives(
        transform, shapes=True, noIntermediate=True, children=True
    )

    if shape_list:
        return shape_list
    else:
        raise RuntimeError(f"{transform} has no child shape nodes")


def get_position(transform: str, world_space: bool = True) -> MPoint:
    """Return the translation of a transform as an ``MPoint``.

    Args:
        transform: The name of the Maya transform node to query.
        world_space: If ``True`` (the default), the position is returned in
            world space.  If ``False``, local (object) space is used.

    Returns:
        An ``MPoint`` containing the XYZ translation of the transform.
    """
    return MPoint(cmds.xform(transform, query=True, worldSpace=world_space, translation=True))


def set_position(
    transform: str, position: MPoint | tuple[float, float, float], world_space: bool = True
) -> None:
    """Set the translation of a transform as an ``MPoint``.

    Args:
        transform: The name of the Maya transform node to query.
        world_space: If ``True`` (the default), the position is set in
            world space.  If ``False``, local (object) space is used.
    """
    position_tuple = (
        (position.x, position.y, position.z) if isinstance(position, MPoint) else position
    )
    cmds.xform(transform, worldSpace=world_space, translation=position_tuple)


def match_transform(transform: str, target_transform: str, use_joint_orient: bool = True) -> None:
    """
    Match a transform to another in world space.

    Args:
        transform: Object to be moved to the specified transform.
        target_transform: Name of the transform to match to.
        use_joint_orient: When ``True``, if the transform is a joint the rotation will be zeroed and applied to the jointOrient.
    """
    source_matrix: MMatrix = get_world_matrix(transform=target_transform)
    set_world_matrix(transform=transform, matrix=source_matrix)


def match_location(transform: str, target_transform: str) -> None:
    """
    Match a transforms location to another in world space.

    Args:
        transform: Object to be moved to the specified transform.
        target_transform: Name of the transform to match to.
    """
    # Get the world-space translation of the target object.
    target_pos: tuple[float, float, float] = cmds.xform(  # type: ignore
        target_transform, query=True, worldSpace=True, translation=True
    )

    # Set the world-space translation of the source object to the target's position.
    cmds.xform(transform, worldSpace=True, translation=target_pos)


def zero_transform(transform: str, local: bool = True) -> None:
    """Reset a transform's matrix to identity, effectively zeroing it out.

    Sets translation, rotation, scale, and shear back to their default
    values.  When *local* is ``True`` the local matrix is zeroed (the node
    stays parented and the parent's world matrix is preserved).  When
    ``False`` the world matrix is set to identity, moving the node to the
    world origin.

    Args:
        transform: The name of the Maya transform node to zero.
        local: If ``True`` (the default), zero the local matrix.  If
            ``False``, zero the world matrix.
    """
    if local:
        set_local_matrix(transform, MMatrix.kIdentity)
    else:
        set_world_matrix(transform, MMatrix.kIdentity)


def zero_rotate_axis(transform: str) -> None:
    """Zero out the ``rotateAxis`` attribute while preserving the world-space orientation.

    For **joints**, Maya's ``zeroScaleOrient`` command is used.  For regular
    transforms the rotateAxis is set to ``(0, 0, 0)`` and the world-space
    orientation is restored via a temporary helper node so the visual
    position in the viewport does not change.

    Args:
        transform: The name of the Maya transform or joint node to modify.
    """
    node_type = cmds.nodeType(transform)
    if node_type == "joint":
        cmds.joint(transform, edit=True, zeroScaleOrient=True)
    else:
        temp_transform = create_transform(name=f"{transform}_temp")
        match_transform(temp_transform, transform)
        cmds.setAttr(f"{transform}.rotateAxis", 0, 0, 0, type="float3")  # type: ignore
        match_transform(transform, temp_transform)
        cmds.delete(temp_transform)


def clean_parent(transform: str, parent: str, joint_orient: bool = True) -> None:
    """
    Parent a node while preserving its world transform without creating
    Maya's intermediate "compensation" transforms.

    - For transforms: world matrix is preserved.
    - For joints (if joint_orient=True): rotation is baked into jointOrient
      and rotate is zeroed, keeping the joint clean for IK/FK.

    Args:
        transform: Node to reparent.
        parent: New parent node.
        joint_orient: If True, bake rotation into jointOrient for joints.
    """
    object_world_matrix: MMatrix = get_world_matrix(transform)
    cmds.parent(transform, parent, relative=True)
    set_world_matrix(transform, object_world_matrix, use_joint_orient=joint_orient)


def connect_transform(
    source: str,
    driven: str,
    translate: bool = True,
    rotate: bool = True,
    scale: bool = True,
    shear: bool = False,
) -> None:
    # Connect each channel individually as if they are connected from the parent compound attr certain things break,
    # such as pose interpolator goToPose command. Native Maya constraints also connect this way.
    if translate:
        cmds.connectAttr(f"{source}.translateX", f"{driven}.translateX")
        cmds.connectAttr(f"{source}.translateY", f"{driven}.translateY")
        cmds.connectAttr(f"{source}.translateZ", f"{driven}.translateZ")
    if rotate:
        cmds.connectAttr(f"{source}.rotateX", f"{driven}.rotateX")
        cmds.connectAttr(f"{source}.rotateY", f"{driven}.rotateY")
        cmds.connectAttr(f"{source}.rotateZ", f"{driven}.rotateZ")

        cmds.connectAttr(f"{source}.rotateOrder", f"{driven}.rotateOrder")
    if scale:
        cmds.connectAttr(f"{source}.scaleX", f"{driven}.scaleX")
        cmds.connectAttr(f"{source}.scaleY", f"{driven}.scaleY")
        cmds.connectAttr(f"{source}.scaleZ", f"{driven}.scaleZ")
    if shear:
        cmds.connectAttr(f"{source}.shearXY", f"{driven}.shearXZ")
        cmds.connectAttr(f"{source}.shearXZ", f"{driven}.shearXZ")
        cmds.connectAttr(f"{source}.shearYZ", f"{driven}.shearYZ")


def distance_reader(
    transform1: str,
    transform2: str,
    space: str | None,
    zero_at_rest: bool = False,
    axes: tuple[bool, bool, bool] = (True, True, True),
) -> ScalarAttribute:
    """
    Creates a distanceBetween node that outputs the live distance between two transforms.
    If a space is provided, the distance is measured relative to that transform's local space.

    Args:
    zero_at_rest: When enabled, the current distance is subtracted so the
        reader outputs ``0`` in its initial state.
    axes: Can be used to project the transforms onto specific axes before the
        distance is computed, allowing 1D or planar distance measurements.
        The tuple corresponds to XYZ axes.
    """
    transform1_name = get_short_name(transform1)
    transform2_name = get_short_name(transform2)
    distance_name = f"{transform1_name}_{transform2_name}_distance"

    transform1_matrices: list[MatrixAttribute | MMatrix] = []
    transform2_matrices: list[MatrixAttribute | MMatrix] = []

    if space is not None:
        transform1_matrices.append(MatrixAttribute(f"{transform1}.worldMatrix[0]"))
        transform1_matrices.append(MatrixAttribute(f"{space}.worldInverseMatrix[0]"))

        transform2_matrices.append(MatrixAttribute(f"{transform2}.worldMatrix[0]"))
        transform2_matrices.append(MatrixAttribute(f"{space}.worldInverseMatrix[0]"))
    else:
        transform1_matrices.append(MatrixAttribute(f"{transform1}.worldMatrix[0]"))
        transform2_matrices.append(MatrixAttribute(f"{transform2}.worldMatrix[0]"))

    if not all(axes):
        transform_matrix: MTransformationMatrix = MTransformationMatrix()
        transform_matrix.setScale(tuple(int(axis) for axis in axes), MSpace.kTransform)
        projection_matrix: MMatrix = transform_matrix.asMatrix()

        transform1_matrices.append(projection_matrix)
        transform2_matrices.append(projection_matrix)

    if len(transform1_matrices) > 1:
        transform1_local = multiply_matrices(
            f"{transform1_name}_distance_matrix", transform1_matrices
        ).matrix_sum
    else:
        transform1_local = transform1_matrices[0]

    if len(transform2_matrices) > 1:
        transform2_local = multiply_matrices(
            f"{transform2_name}_distance_matrix", transform2_matrices
        ).matrix_sum
    else:
        transform2_local = transform2_matrices[0]

    distance_node = DistanceBetweenNode.create(distance_name)
    if isinstance(transform1_local, MatrixAttribute):
        distance_node.input_matrix1.connect_from(transform1_local)
    else:
        distance_node.input_matrix1.set(transform1_local)
    if isinstance(transform2_local, MatrixAttribute):
        distance_node.input_matrix2.connect_from(transform2_local)
    else:
        distance_node.input_matrix2.set(transform2_local)

    if zero_at_rest:
        zero_at_rest_distance = SubtractNode.create(f"{distance_name}_zeroed")
        zero_at_rest_distance.input1.connect_from(distance_node.distance)
        zero_at_rest_distance.input2.set(distance_node.distance.get())
        output = zero_at_rest_distance.output
    else:
        output = distance_node.distance

    return output


def create_space_switch(
    target_transform: str,
    parents: Sequence[str],
    target_control: Control | str,
    attribute_name: str = "space",
) -> str:
    """Create a parent space switch setup.

    Args:
        target_transform: Transform that receives the parent constraint.
        parents: List of parent spaces.
        target_control: Object that receives the enum attribute.
        attribute_name: Name of the enum attribute.

    Returns:
        The created parentConstraint node.
    """

    # ------------------------------------------------------------------
    # Validate inputs
    # ------------------------------------------------------------------

    if not cmds.objExists(target_transform):
        raise RuntimeError(f"Target transform does not exist: {target_transform}")

    control_transform = str(target_control)

    if not cmds.objExists(control_transform):
        raise RuntimeError(f"Target control does not exist: {control_transform}")

    if not parents:
        raise RuntimeError("Parent list is empty.")

    for parent in parents:
        if not cmds.objExists(parent):
            raise RuntimeError(f"Parent does not exist: {parent}")

    # ------------------------------------------------------------------
    # Add enum attribute
    # ------------------------------------------------------------------

    enum_names = ":".join(parents)

    attr_path = f"{control_transform}.{attribute_name}"

    if not cmds.attributeQuery(attribute_name, node=control_transform, exists=True):
        cmds.addAttr(
            control_transform,
            longName=attribute_name,
            attributeType="enum",
            enumName=enum_names,
            keyable=True,
        )

    # ------------------------------------------------------------------
    # Create parent constraint
    # ------------------------------------------------------------------

    parent_constraint: str = cmds.parentConstraint(  # type:ignore
        parents,  # type:ignore
        target_transform,
        maintainOffset=True,
        name=f"{target_transform}_spaceSwitch_PC",
    )[0]

    # ------------------------------------------------------------------
    # Create condition nodes
    # ------------------------------------------------------------------

    weight_aliases: list[str] = cmds.parentConstraint(
        parent_constraint, query=True, weightAliasList=True
    )  # type: ignore

    for index, (parent, weight_attr) in enumerate(zip(parents, weight_aliases, strict=True)):
        condition = ConditionNode.create(name=f"{target_transform}_{parent}_spaceSwitch_COND")

        # Equal operation
        # 0 == Equal in Maya condition node
        condition.operation.set(0)

        # Compare enum value
        condition.first_term.connect_from(attr_path)

        condition.second_term.set(index)
        # True = 1
        condition.color_if_true.r.set(1)

        # False = 0
        condition.color_if_false.r.set(0)

        # Drive parentConstraint weight
        condition.out_color.r.connect_to(f"{parent_constraint}.{weight_attr}")

    return parent_constraint


def get_distance_between(obj_a: str, obj_b: str, world_space: bool = True) -> float:
    p1 = get_position(obj_a, world_space)
    p2 = get_position(obj_b, world_space)

    return p1.distanceTo(p2)


def get_plane_normal(start: str, mid: str, end: str) -> MVector:
    p1 = get_position(start)
    p2 = get_position(mid)
    p3 = get_position(end)

    v1 = p2 - p1
    v2 = p3 - p2

    normal = v1 ^ v2
    normal.normalize()

    return normal


def convert_to_matrix(
    pos: tuple[float, float, float] = (0, 0, 0),
    rot: tuple[float, float, float] = (0, 0, 0),
    scale: tuple[float, float, float] = (1, 1, 1),
) -> MMatrix:
    """
    Build an MMatrix from translation, rotation, and scale.
    """

    m = MTransformationMatrix()

    # Translation
    m.setTranslation(MVector(*pos), MSpace.kWorld)

    # Rotation (Euler degrees → radians internally handled by API)
    euler = MEulerRotation(
        math.radians(rot[0]),
        math.radians(rot[1]),
        math.radians(rot[2]),
    )
    m.setRotation(euler)

    # Scale
    m.setScale(scale, MSpace.kWorld)

    return m.asMatrix()


def rotation_blend(
    name: str,
    tfrom01: str,
    tform02: str,
    attr: bool = False,
    weight: float = 0.5,
) -> None:
    etq = EulerToQuatNode.create(name=f"{name}_etq")
    etq.input_rotate.connect_from(f"{tfrom01}.rotate")
    etq.input_rotate_order.connect_from(f"{tfrom01}.rotateOrder")

    qslerp = QuatSlerpNode.create(name=f"{name}_qslerp")
    qslerp.input1_quat.connect_from(etq.output_quat)

    if attr:
        cmds.addAttr(tfrom01, longName=f"{tform02}_blend", dv=weight)  # type:ignore
        qslerp.input_t.connect_from(f"{tfrom01}.{tform02}_blend")
    else:
        qslerp.input_t.set(weight)

    qte = QuatToEulerNode.create(name=f"{name}_etq")
    qte.input_quat.connect_from(qslerp.output_quat)
    qte.input_rotate_order.connect_from(f"{tfrom01}.rotateOrder")
    qte.output_rotate.connect_to(f"{tform02}.rotate")


def get_flat_y_aim_rotation(source: str, target: str) -> float:
    """
    Returns Y-axis rotation (degrees) from source → target,
    ignoring Y height (XZ plane only).
    """

    p1 = get_position(transform=source)
    p2 = get_position(transform=target)

    # Flatten Y
    dx = p2.x - p1.x
    dz = p2.z - p1.z

    # Angle in radians
    angle = math.atan2(dx, dz)

    # Convert to degrees
    return math.degrees(angle)
