from maya.api.OpenMaya import (
    MFnMesh,
    MPoint,
    MSpace,
    MVector,
)

from yrig.maya_api.utils import get_dag_path

EPSILON = 1e-8


class MeshCollider:
    """Collision surface backed by evaluated Maya geometry."""

    def __init__(
        self,
        mesh: str,
        offset: float = 0.0,
    ) -> None:
        self.mesh = mesh
        self.offset = offset

        self._mesh_fn = MFnMesh(get_dag_path(mesh))

    def project(
        self,
        position: MVector,
        particle_radius: float,
    ) -> MVector | None:
        """Project a penetrating particle outside the mesh."""

        point, normal, _ = self._mesh_fn.getClosestPointAndNormal(
            MPoint(position),
            MSpace.kWorld,
        )

        if normal.length() < EPSILON:
            return None

        normal.normalize()

        surface_position = MVector(point)

        delta = position - surface_position

        signed_distance = delta * normal

        clearance = particle_radius + self.offset

        if signed_distance >= clearance:
            return None

        return surface_position + normal * clearance
