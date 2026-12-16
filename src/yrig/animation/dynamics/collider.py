from maya import cmds
from maya.api.OpenMaya import MVector

from yrig.name import get_short_name
from yrig.transform.matrix import get_world_matrix
from yrig.transform.utils import create_transform

from .collider_shape import (
    build_collider_display,
    delete_collider_display,
)
from .collision import (
    CapsuleCollider,
    Collider,
    PlaneCollider,
    SphereCollider,
)
from .mesh_collision import MeshCollider

COLLIDER_TAG = "yrigDynamicCollider"
COLLIDER_TYPES = ("sphere", "capsule", "plane")
MESH_COLLIDER_TAG = "yrigDynamicMeshCollider"


def create_mesh_collider(
    mesh: str,
    name: str | None = None,
    offset: float = 0.0,
) -> str:
    """Register existing geometry as a collision surface."""

    if offset < 0.0:
        raise ValueError("Collision offset cannot be negative.")

    if not cmds.objExists(mesh):
        raise ValueError(f"Mesh does not exist: {mesh}")

    if cmds.nodeType(mesh) != "mesh":
        shapes = (
            cmds.listRelatives(
                mesh,
                shapes=True,
                noIntermediate=True,
                type="mesh",
                fullPath=True,
            )
            or []
        )

        if len(shapes) != 1:
            raise ValueError(f"Expected one mesh shape under {mesh}.")

        mesh = shapes[0]

    if cmds.getAttr(f"{mesh}.intermediateObject"):
        raise ValueError("Cannot use an intermediate mesh.")

    for existing in get_mesh_colliders():
        connections = (
            cmds.listConnections(
                f"{existing}.collisionMesh",
                source=True,
                destination=False,
            )
            or []
        )

        for connected_mesh in connections:
            if cmds.ls(connected_mesh, long=True) == cmds.ls(mesh, long=True):
                return existing

    used_name = name or get_short_name(mesh)

    node = cmds.createNode(
        "network",
        name=f"{used_name}_meshCollider_META",
    )

    cmds.addAttr(
        node,
        longName=MESH_COLLIDER_TAG,
        attributeType="bool",
        defaultValue=True,
    )

    cmds.addAttr(
        node,
        longName="collisionMesh",
        attributeType="message",
    )

    cmds.addAttr(
        node,
        longName="collisionEnabled",
        attributeType="bool",
        defaultValue=True,
        keyable=True,
    )

    cmds.addAttr(
        node,
        longName="collisionOffset",
        attributeType="double",
        defaultValue=offset,
        minValue=0.0,
        keyable=True,
    )

    cmds.connectAttr(
        f"{mesh}.message",
        f"{node}.collisionMesh",
    )

    return node


def get_mesh_colliders() -> list[str]:
    """Find registered mesh colliders in the scene."""

    return [
        node
        for node in cmds.ls(type="network") or []
        if cmds.attributeQuery(
            MESH_COLLIDER_TAG,
            node=node,
            exists=True,
        )
        and cmds.getAttr(f"{node}.{MESH_COLLIDER_TAG}")
    ]


def sample_mesh_collider(node: str) -> MeshCollider:
    """Sample the evaluated mesh for the current frame."""

    meshes = (
        cmds.listConnections(
            f"{node}.collisionMesh",
            source=True,
            destination=False,
        )
        or []
    )

    if not meshes:
        raise RuntimeError(f"No collision mesh connected to {node}.")

    mesh = cmds.ls(meshes[0], long=True)[0]

    return MeshCollider(
        mesh=mesh,
        offset=cmds.getAttr(f"{node}.collisionOffset"),
    )


def delete_mesh_collider(node: str) -> None:
    """Unregister a mesh without deleting its geometry."""

    if node not in get_mesh_colliders():
        raise ValueError(f"Not a registered mesh collider: {node}")

    cmds.delete(node)


def create_collider(
    name: str = "dynamicsCollider",
    collider_type: str = "sphere",
    radius: float = 5.0,
    height: float = 10.0,
    parent: str | None = None,
    transform: str | None = None,
) -> str:
    """Create a dynamics collider with a procedural wireframe display."""

    if collider_type not in COLLIDER_TYPES:
        raise ValueError(f"Invalid collider type: {collider_type}")

    if radius < 0.0 or height < 0.0:
        raise ValueError("Collider dimensions cannot be negative.")

    collider = create_transform(
        name=f"{name}_COL",
        parent=parent,
        transform=transform,
    )

    # Collider identification.
    cmds.addAttr(
        collider,
        longName=COLLIDER_TAG,
        attributeType="bool",
        defaultValue=True,
    )

    # Collider type.
    cmds.addAttr(
        collider,
        longName="colliderType",
        attributeType="enum",
        enumName=":".join(COLLIDER_TYPES),
        keyable=True,
    )

    cmds.setAttr(
        f"{collider}.colliderType",
        COLLIDER_TYPES.index(collider_type),  # type:ignore
    )

    # Collider dimensions.
    for attr, value in (
        ("collisionRadius", radius),
        ("collisionHeight", height),
    ):
        cmds.addAttr(
            collider,
            longName=attr,
            attributeType="double",
            defaultValue=value,
            minValue=0.0,
            keyable=True,
        )

    # Enable or disable collision.
    cmds.addAttr(
        collider,
        longName="collisionEnabled",
        attributeType="bool",
        defaultValue=True,
        keyable=True,
    )

    # Build the procedural wireframe visualization.
    build_collider_display(collider)

    return collider


def get_colliders() -> list[str]:
    """Find all registered collider transforms."""

    return [
        node
        for node in cmds.ls(
            f"*.{COLLIDER_TAG}",
            objectsOnly=True,
            long=True,
        )
        or []
        if cmds.getAttr(f"{node}.{COLLIDER_TAG}")
    ]


def sample_collider(node: str) -> Collider:

    matrix = get_world_matrix(node)

    position = MVector(
        matrix[12],
        matrix[13],
        matrix[14],
    )

    # Local Y axis in world space.
    axis = MVector(
        matrix[4],
        matrix[5],
        matrix[6],
    )

    if axis.length() < 1e-8:
        raise ValueError(f"Invalid collider orientation: {node}")

    axis.normalize()

    radius = cmds.getAttr(f"{node}.collisionRadius")

    height = cmds.getAttr(f"{node}.collisionHeight")

    collider_type = COLLIDER_TYPES[cmds.getAttr(f"{node}.colliderType")]

    if collider_type == "sphere":
        return SphereCollider(
            center=position,
            radius=radius,
        )

    if collider_type == "capsule":
        offset = axis * height * 0.5

        return CapsuleCollider(
            start=position - offset,
            end=position + offset,
            radius=radius,
        )

    return PlaneCollider(
        origin=position,
        normal=axis,
    )


def sample_colliders(
    nodes: list[str] | None = None,
) -> list[Collider]:
    """Sample all enabled primitive and mesh colliders."""

    mesh_nodes = get_mesh_colliders()

    if nodes is None:
        nodes = [
            *get_colliders(),
            *mesh_nodes,
        ]

    result: list[Collider] = []

    for node in nodes:
        if not cmds.objExists(node):
            continue

        if not cmds.getAttr(f"{node}.collisionEnabled"):
            continue

        if node in mesh_nodes:
            result.append(sample_mesh_collider(node))
        else:
            result.append(sample_collider(node))

    return result


def delete_collider(node: str) -> None:
    """Delete a collider and its associated display nodes."""

    if (
        node not in get_colliders()
        and (cmds.ls(node, long=True) or [None])[0] not in get_colliders()
    ):
        raise ValueError(f"Not a registered collider: {node}")

    delete_collider_display(node)

    cmds.delete(node)


def rebuild_collider_displays() -> None:
    """Upgrade the visualization of existing colliders."""

    for collider in get_colliders():
        name = get_short_name(collider)

        shapes = (
            cmds.listRelatives(
                collider,
                shapes=True,
                type="locator",
                fullPath=True,
            )
            or []
        )

        # Remove our previous temporary locator display.
        for shape in shapes:
            if get_short_name(shape) == f"{name}Shape":
                cmds.delete(shape)

        build_collider_display(collider)
