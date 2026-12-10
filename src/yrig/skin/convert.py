import logging

from maya import cmds

from yrig.maya_api.attribute import MatrixAttribute
from yrig.maya_api.node import SkinClusterNode
from yrig.skin.core import get_skin_cluster_influences, influence_to_index, unbind_skin_cluster
from yrig.transform.matrix import drive_transform_with_matrix, multiply_matrices

log = logging.getLogger(__name__)


def rigid_skin_to_constraint(geometry_transform: str, skin_cluster: str) -> bool:
    """
    Assumes that the skin cluster was configured to be set up in local space (custom relative space matrix connected to the world matrix of the geometry)
    """
    influences = get_skin_cluster_influences(skin_cluster)
    num_influences = len(influences)
    if num_influences > 1:
        return False
    if num_influences == 0:
        unbind_skin_cluster(skin_cluster)
        log.warning(
            f"The skinCluster {skin_cluster} had no influences and was unbound instead of being converted to a constraint."
        )
        return True
    influence_name = influences[0]
    influence_index = influence_to_index(skin_cluster, influence_name)
    skin_cluster_node = SkinClusterNode.from_existing(skin_cluster)
    geometry_bind_matrix = skin_cluster_node.geom_matrix.get()
    bind_pre_matrix_input = skin_cluster_node.bind_pre_matrix[influence_index].get_input()
    bind_pre_matrix = (
        MatrixAttribute(str(bind_pre_matrix_input))
        if bind_pre_matrix_input is not None
        else skin_cluster_node.bind_pre_matrix[influence_index].get()
    )
    matrix_input = skin_cluster_node.matrix[influence_index].get_input()
    matrix = (
        MatrixAttribute(str(matrix_input))
        if matrix_input is not None
        else skin_cluster_node.matrix[influence_index].get()
    )

    matrix_mult_ordered = [
        geometry_bind_matrix,
        bind_pre_matrix,
        matrix,
        MatrixAttribute(f"{geometry_transform}.parentInverseMatrix[0]"),
    ]

    posed_matrix = multiply_matrices(f"{skin_cluster}_rigid_matrix", matrix_mult_ordered)
    unbind_skin_cluster(skin_cluster)
    drive_transform_with_matrix(posed_matrix.matrix_sum, geometry_transform)
    return True


def _conversion_target(skin_cluster: str) -> str | None:
    shapes: list[str] = cmds.skinCluster(skin_cluster, query=True, geometry=True) or []  # type: ignore
    if len(shapes) != 1:
        return None

    shape = cmds.ls(shapes, long=True)[0]  # type: ignore
    parents = cmds.listRelatives(shape, allParents=True, fullPath=True) or []
    transform = parents[0]

    # Driving this transform must only affect this one shape.
    children = cmds.listRelatives(transform, children=True, fullPath=True) or []
    if any(
        child != shape
        and not (
            cmds.objectType(child, isAType="shape") and cmds.getAttr(f"{child}.intermediateObject")
        )
        for child in children
    ):
        return None

    # Require the skinCluster to feed the geometry directly, with no
    # other outgoing connections.
    output_nodes: set[str] = set(
        cmds.listConnections(
            f"{skin_cluster}.outputGeometry[0]",
            source=False,
            destination=True,
            fullNodeName=True,
            shapes=True,
        )
        or []
    ) - set(cmds.ls(shape, long=True))

    if output_nodes:
        return None

    return transform


def convert_scene_rigid_skins() -> list[str]:
    candidates = []
    for skin_cluster in cmds.ls(type="skinCluster") or []:
        transform = _conversion_target(skin_cluster)
        if transform is not None:
            candidates.append((skin_cluster, transform))

    converted = []
    for skin_cluster, transform in candidates:
        result = rigid_skin_to_constraint(transform, skin_cluster)
        if result:
            converted.append(skin_cluster)
    log.info(f"Converted {len(converted)} rigid skin(s) to constraints: {converted}")
    return converted
