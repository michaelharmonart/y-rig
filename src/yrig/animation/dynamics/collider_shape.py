import math

from maya import cmds

from yrig.maya_api.node import (
    ConditionNode,
    MultiplyDivideNode,
    PickMatrixNode,
)
from yrig.name import get_short_name
from yrig.transform.utils import create_transform

SEGMENTS = 32
DISPLAY_ATTR = "colliderDisplayNodes"

ACTIVE_COLOR = 14
DISABLED_COLOR = 2


def _create_curve(
    name: str,
    parent: str,
    points: list[tuple[float, float, float]],
) -> str:
    """Create a wireframe curve shape under a transform."""

    curve = cmds.curve(
        name=name,
        degree=1,
        point=points,
    )

    shape = cmds.listRelatives(
        curve,
        shapes=True,
        fullPath=True,
    )[0]

    shape = cmds.parent(
        shape,
        parent,
        shape=True,
        relative=True,
    )[0]

    cmds.delete(curve)

    return shape


def _create_circle(
    name: str,
    parent: str,
    axis: str = "y",
) -> str:
    """Create a unit circle on the specified plane."""

    points = []

    for i in range(SEGMENTS + 1):
        angle = math.tau * i / SEGMENTS

        a = math.cos(angle)
        b = math.sin(angle)

        if axis == "x":
            point = (0.0, a, b)
        elif axis == "y":
            point = (a, 0.0, b)
        else:
            point = (a, b, 0.0)

        points.append(point)

    return _create_curve(
        name,
        parent,
        points,
    )


def _connect_radius(
    collider: str,
    transform: str,
    axes: str = "XYZ",
) -> None:

    for axis in axes:
        cmds.connectAttr(
            f"{collider}.collisionRadius",
            f"{transform}.scale{axis}",
        )


def _build_sphere(
    collider: str,
    parent: str,
) -> str:

    name = get_short_name(collider)

    group = create_transform(
        name=f"{name}_sphere",
        parent=parent,
    )

    for axis in "xyz":
        _create_circle(
            name=f"{name}_circle_{axis}",
            parent=group,
            axis=axis,
        )

    _connect_radius(collider, group)

    return group


def _build_capsule(
    collider: str,
    parent: str,
    utility_nodes: list[str],
) -> str:

    name = get_short_name(collider)

    group = create_transform(
        name=f"{name}_capsule",
        parent=parent,
    )

    cylinder = create_transform(
        name=f"{name}_cylinder",
        parent=group,
    )

    # Four vertical cylinder edges.
    for i in range(4):
        angle = math.tau * i / 4

        x = math.cos(angle)
        z = math.sin(angle)

        _create_curve(
            name=f"{name}_edge_{i}",
            parent=cylinder,
            points=[
                (x, -0.5, z),
                (x, 0.5, z),
            ],
        )

    _connect_radius(
        collider,
        cylinder,
        axes="XZ",
    )

    cmds.connectAttr(
        f"{collider}.collisionHeight",
        f"{cylinder}.scaleY",
    )

    # Calculate positive and negative half heights.
    offset = MultiplyDivideNode.create(f"{name}_capOffset_MD")

    utility_nodes.append(offset.name)

    offset.input1.x.connect_from(f"{collider}.collisionHeight")

    offset.input1.y.connect_from(f"{collider}.collisionHeight")

    offset.input2.x.set(0.5)
    offset.input2.y.set(-0.5)

    for side, sign, output in (
        ("top", 1.0, offset.output.x),
        ("bottom", -1.0, offset.output.y),
    ):
        cap = create_transform(
            name=f"{name}_{side}Cap",
            parent=group,
        )

        output.connect_to(f"{cap}.translateY")

        _connect_radius(collider, cap)

        # Circle at the base of the hemisphere.
        _create_circle(
            name=f"{name}_{side}_ring",
            parent=cap,
            axis="y",
        )

        # Two perpendicular semicircles.
        for axis in ("x", "z"):
            points = []

            for i in range(SEGMENTS // 2 + 1):
                angle = math.pi * i / (SEGMENTS // 2)

                horizontal = math.cos(angle)
                vertical = math.sin(angle) * sign

                if axis == "x":
                    point = (horizontal, vertical, 0.0)
                else:
                    point = (0.0, vertical, horizontal)

                points.append(point)

            _create_curve(
                name=f"{name}_{side}_{axis}",
                parent=cap,
                points=points,
            )

    return group


def _build_plane(
    collider: str,
    parent: str,
) -> str:

    name = get_short_name(collider)

    group = create_transform(
        name=f"{name}_plane",
        parent=parent,
    )

    if not cmds.attributeQuery(
        "displaySize",
        node=collider,
        exists=True,
    ):
        cmds.addAttr(
            collider,
            longName="displaySize",
            attributeType="double",
            defaultValue=20.0,
            minValue=0.01,
            keyable=True,
        )

    # XZ surface grid.
    for i in range(-2, 3):
        value = i / 4.0

        _create_curve(
            name=f"{name}_gridX_{i + 2}",
            parent=group,
            points=[
                (-0.5, 0.0, value),
                (0.5, 0.0, value),
            ],
        )

        _create_curve(
            name=f"{name}_gridZ_{i + 2}",
            parent=group,
            points=[
                (value, 0.0, -0.5),
                (value, 0.0, 0.5),
            ],
        )

    # Positive Y collision normal.
    _create_curve(
        name=f"{name}_normal",
        parent=group,
        points=[
            (0.0, 0.0, 0.0),
            (0.0, 0.4, 0.0),
            (-0.08, 0.3, 0.0),
            (0.0, 0.4, 0.0),
            (0.08, 0.3, 0.0),
        ],
    )

    for axis in "XYZ":
        cmds.connectAttr(
            f"{collider}.displaySize",
            f"{group}.scale{axis}",
        )

    return group


def delete_collider_display(collider: str) -> None:

    if not cmds.attributeQuery(
        DISPLAY_ATTR,
        node=collider,
        exists=True,
    ):
        return

    nodes = (
        cmds.listConnections(
            f"{collider}.{DISPLAY_ATTR}",
            source=True,
            destination=False,
        )
        or []
    )

    for node in reversed(nodes):
        if cmds.objExists(node):
            cmds.delete(node)


def build_collider_display(collider: str) -> str:
    """Build the procedural wireframe collision display."""

    delete_collider_display(collider)

    name = get_short_name(collider)

    utility_nodes = []

    display = create_transform(
        name=f"{name}_display_GRP",
        parent=collider,
    )

    # Ignore inherited transforms. The world matrix
    # will be supplied through offsetParentMatrix.
    cmds.setAttr(
        f"{display}.inheritsTransform",
        False,  # type:ignore
    )

    pick = PickMatrixNode.create(f"{name}_displayMatrix")

    utility_nodes.append(pick.name)

    cmds.connectAttr(
        f"{collider}.worldMatrix[0]",
        f"{pick.name}.inputMatrix",
    )

    cmds.setAttr(f"{pick.name}.useScale", False)  # type:ignore
    cmds.setAttr(f"{pick.name}.useShear", False)  # type:ignore

    cmds.connectAttr(
        f"{pick.name}.outputMatrix",
        f"{display}.offsetParentMatrix",
    )

    # Build all three possible shapes.
    groups = [
        _build_sphere(collider, display),
        _build_capsule(
            collider,
            display,
            utility_nodes,
        ),
        _build_plane(collider, display),
    ]

    # Display only the active collider type.
    for index, group in enumerate(groups):
        condition = ConditionNode.create(f"{name}_type{index}_COND")

        utility_nodes.append(condition.name)

        condition.operation.set(0)

        condition.first_term.connect_from(f"{collider}.colliderType")

        condition.second_term.set(index)

        condition.color_if_true.r.set(1)
        condition.color_if_false.r.set(0)

        condition.out_color.r.connect_to(f"{group}.visibility")

    # Change color based on collision state.
    color = ConditionNode.create(f"{name}_color_COND")

    utility_nodes.append(color.name)

    color.operation.set(0)

    color.first_term.connect_from(f"{collider}.collisionEnabled")

    color.second_term.set(1)

    color.color_if_true.r.set(ACTIVE_COLOR)
    color.color_if_false.r.set(DISABLED_COLOR)

    shapes = (
        cmds.listRelatives(
            display,
            allDescendents=True,
            type="nurbsCurve",
            fullPath=True,
        )
        or []
    )

    for shape in shapes:
        cmds.setAttr(
            f"{shape}.overrideEnabled",
            True,  # type:ignore
        )

        color.out_color.r.connect_to(f"{shape}.overrideColor")

    # Track all generated display nodes.
    if not cmds.attributeQuery(
        DISPLAY_ATTR,
        node=collider,
        exists=True,
    ):
        cmds.addAttr(
            collider,
            longName=DISPLAY_ATTR,
            attributeType="message",
            multi=True,
        )

    for index, node in enumerate([display, *utility_nodes]):
        cmds.connectAttr(
            f"{node}.message",
            f"{collider}.{DISPLAY_ATTR}[{index}]",
            force=True,
        )

    return display
