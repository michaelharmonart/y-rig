"""Analytical segment contacts and swept particle contacts for y-rig.

Place beside collision.py. No scene or Maya node dependencies beyond MVector.
Colliders are treated as stationary for each solver substep.
"""

from maya.api.OpenMaya import MVector

from .collision import CapsuleCollider, Collider, PlaneCollider, SphereCollider
from .particle import Particle

_EPS = 1e-8


def _clamp(value: float) -> float:
    return max(0.0, min(1.0, value))


def closest_segment_parameter(
    start: MVector,
    end: MVector,
    other_start: MVector,
    other_end: MVector,
) -> float:
    """Parameter on the first segment of the closest pair of points."""
    d1 = end - start
    d2 = other_end - other_start
    r = start - other_start
    a = d1 * d1
    e = d2 * d2
    if a <= _EPS:
        return 0.0
    c = d1 * r
    if e <= _EPS:
        return _clamp(-c / a)
    b = d1 * d2
    f = d2 * r
    denominator = a * e - b * b
    s = _clamp((b * f - c * e) / denominator) if denominator > _EPS * a * e else 0.0
    t = (b * s + f) / e
    if t < 0.0:
        s = _clamp(-c / a)
    elif t > 1.0:
        s = _clamp((b - c) / a)
    return s


def _contact_parameter(start: MVector, end: MVector, collider: Collider) -> float | None:
    if isinstance(collider, SphereCollider):
        return closest_segment_parameter(start, end, collider.center, collider.center)
    if isinstance(collider, CapsuleCollider):
        return closest_segment_parameter(start, end, collider.start, collider.end)
    if isinstance(collider, PlaneCollider):
        return 1.0 if (end - start) * collider.normal < 0.0 else 0.0
    return None


def _perpendicular(direction: MVector) -> MVector:
    normal = direction ^ MVector(1.0, 0.0, 0.0)
    if normal.length() <= _EPS:
        normal = direction ^ MVector(0.0, 1.0, 0.0)
    if normal.length() <= _EPS:
        return MVector(0.0, 1.0, 0.0)
    return normal.normal()


def solve_analytic_segment_collision(
    particle_a: Particle,
    particle_b: Particle,
    collider: Collider,
    radius: float,
    max_correction: float = 0.0,
) -> None:
    """Project the closest point of a chain segment out of a primitive.

    Endpoint contacts are handled by the particle pass. A correction cap
    prevents a nearly pinned contact from generating an enormous movement.
    """
    wa = particle_a.inverse_mass
    wb = particle_b.inverse_mass
    if wa + wb <= _EPS or isinstance(collider, PlaneCollider):
        return
    a, b = particle_a.position, particle_b.position
    t = _contact_parameter(a, b, collider)
    if t is None or t <= _EPS or t >= 1.0 - _EPS:
        return
    u = 1.0 - t
    point = a * u + b * t
    projected = collider.project(point, radius)
    if projected is None:
        return
    # At the exact center of a sphere, choose a direction perpendicular to
    # the segment, preferably toward its previous location.
    if isinstance(collider, SphereCollider) and (point - collider.center).length() <= _EPS:
        direction = (b - a).normal()
        old = particle_a.previous_position * u + particle_b.previous_position * t
        normal = old - collider.center
        normal -= direction * (normal * direction)
        if normal.length() <= _EPS:
            normal = _perpendicular(direction)
        projected = collider.center + normal.normal() * (collider.radius + radius)
    correction = projected - point
    denominator = wa * u * u + wb * t * t
    if denominator <= _EPS:
        return
    da = correction * (wa * u / denominator)
    db = correction * (wb * t / denominator)
    # Default to one current segment length per constraint iteration.
    limit = max_correction if max_correction > 0.0 else max((b - a).length(), radius, _EPS)
    largest = max(da.length(), db.length())
    if largest > limit:
        da *= limit / largest
        db *= limit / largest
    particle_a.position += da
    particle_b.position += db
    particle_a.previous_position += da
    particle_b.previous_position += db


def solve_swept_particle_collision(
    particle: Particle,
    collider: Collider,
    radius: float,
    friction: float = 0.0,
) -> None:
    """Stop a moving particle at its first contact with a static primitive.

    Run immediately after integration, before positional constraints alter
    previous_position. Existing overlaps are left to the ordinary solver.
    """
    if particle.pinned:
        return
    start = MVector(particle.previous_position)
    end = MVector(particle.position)
    motion = end - start
    if motion.length() <= _EPS or collider.project(start, radius) is not None:
        return
    t = _contact_parameter(start, end, collider)
    if t is None or t <= _EPS:
        return
    if collider.project(start + motion * t, radius) is None:
        return
    # The closest point is inside. Find first entry on the outside-to-inside
    # interval; the expanded sphere, capsule and plane are convex.
    low, high = 0.0, t
    for _ in range(20):
        mid = (low + high) * 0.5
        if collider.project(start + motion * mid, radius) is None:
            low = mid
        else:
            high = mid
    inside = start + motion * high
    contact = collider.project(inside, radius)
    if contact is None:
        return
    # Compute the surface normal directly, avoiding cancellation when the
    # bisection result is extremely close to the surface.
    if isinstance(collider, SphereCollider):
        normal = contact - collider.center
    elif isinstance(collider, CapsuleCollider):
        axis_t = closest_segment_parameter(collider.start, collider.end, contact, contact)
        normal = contact - (collider.start + (collider.end - collider.start) * axis_t)
    elif isinstance(collider, PlaneCollider):
        normal = MVector(collider.normal)
    else:
        normal = contact - inside
    if normal.length() <= _EPS:
        particle.position = contact
        particle.previous_position = MVector(contact)
        return
    normal.normalize()
    vn = motion * normal
    tangent = motion - normal * vn
    velocity = tangent * (1.0 - _clamp(friction)) + normal * max(0.0, vn)
    particle.position = contact + normal * 1e-6
    particle.previous_position = particle.position - velocity
