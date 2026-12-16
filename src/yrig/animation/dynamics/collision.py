from dataclasses import dataclass
from typing import Protocol

from maya.api.OpenMaya import MVector

from .particle import Particle

EPSILON = 1e-8


class Collider(Protocol):
    def project(
        self,
        position: MVector,
        particle_radius: float,
    ) -> MVector | None:
        """Return a corrected position, or None."""
        ...


@dataclass
class SphereCollider:
    center: MVector
    radius: float

    def project(
        self,
        position: MVector,
        particle_radius: float,
    ) -> MVector | None:

        delta = position - self.center
        distance = delta.length()

        minimum_distance = self.radius + particle_radius

        if distance >= minimum_distance:
            return None

        normal = delta / distance if distance > EPSILON else MVector(0, 1, 0)

        return self.center + normal * minimum_distance


@dataclass
class CapsuleCollider:
    start: MVector
    end: MVector
    radius: float

    def project(
        self,
        position: MVector,
        particle_radius: float,
    ) -> MVector | None:

        axis = self.end - self.start
        length_squared = axis * axis

        if length_squared < EPSILON:
            return SphereCollider(
                self.start,
                self.radius,
            ).project(position, particle_radius)

        t = ((position - self.start) * axis) / length_squared

        t = max(0.0, min(1.0, t))

        closest = self.start + axis * t

        delta = position - closest
        distance = delta.length()
        minimum_distance = self.radius + particle_radius

        if distance >= minimum_distance:
            return None

        if distance > EPSILON:
            normal = delta / distance
        else:
            # Find a perpendicular direction when the
            # particle lies directly on the capsule axis.
            normal = axis ^ MVector(1, 0, 0)

            if normal.length() < EPSILON:
                normal = axis ^ MVector(0, 1, 0)

            normal.normalize()

        return closest + normal * minimum_distance


@dataclass
class PlaneCollider:
    origin: MVector
    normal: MVector

    def project(
        self,
        position: MVector,
        particle_radius: float,
    ) -> MVector | None:

        if self.normal.length() < EPSILON:
            return None

        normal = self.normal.normal()

        distance = (position - self.origin) * normal

        if distance >= particle_radius:
            return None

        return position + normal * (particle_radius - distance)


def solve_collision(
    particle: Particle,
    collider: Collider,
    radius: float,
    friction: float = 0.0,
) -> None:
    """Resolve particle penetration and contact velocity."""

    if particle.pinned:
        return

    corrected = collider.project(
        particle.position,
        radius,
    )

    if corrected is None:
        return

    correction = corrected - particle.position

    if correction.length() < EPSILON:
        return

    normal = correction.normal()

    velocity = particle.position - particle.previous_position

    normal_velocity = velocity * normal

    tangent_velocity = velocity - normal * normal_velocity

    friction = max(0.0, min(1.0, friction))

    # Remove inward velocity, preserve outward velocity,
    # and reduce motion along the collider surface.
    velocity = tangent_velocity * (1.0 - friction) + normal * max(0.0, normal_velocity)

    particle.position = corrected
    particle.previous_position = corrected - velocity
