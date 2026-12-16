import math
from collections.abc import Sequence

from maya.api.OpenMaya import MVector

from .collision import Collider, solve_collision
from .collision_upgrade import (
    solve_analytic_segment_collision,
    solve_swept_particle_collision,
)
from .constraint import DistanceConstraint
from .particle import Particle
from .settings import DynamicsSettings
from .wind import WindForce


class DynamicsSolver:
    def __init__(
        self,
        positions: Sequence[MVector],
        settings: DynamicsSettings | None = None,
    ):

        if len(positions) < 2:
            raise ValueError("Dynamics requires at least two particles.")

        # Initialize settings FIRST.
        self.settings = settings or DynamicsSettings()

        # Initialize wind and collision.
        self.wind = WindForce(self.settings)
        self.colliders: list[Collider] = []
        self.time = 0.0

        # Initialize particles.
        self.particles = [
            Particle.create(
                position=position,
                pinned=index == 0 and self.settings.pin_root,
            )
            for index, position in enumerate(positions)
        ]

        # Initialize constraints.
        self.constraints = [
            DistanceConstraint.create(
                self.particles[index],
                self.particles[index + 1],
            )
            for index in range(len(self.particles) - 1)
        ]

        self._previous_targets = [MVector(position) for position in positions]

        self._previous_delta_time = None

    def _solve_swept_collisions(self) -> None:

        settings = self.settings

        if not (settings.collision_enabled and settings.collision_swept_enabled):
            return

        radius = settings.collision_radius + settings.collision_margin

        for particle in self.particles:
            for collider in self.colliders:
                solve_swept_particle_collision(
                    particle=particle,
                    collider=collider,
                    radius=radius,
                    friction=settings.collision_friction,
                )

    @property
    def positions(self) -> list[MVector]:

        return [MVector(particle.position) for particle in self.particles]

    def reset(
        self,
        positions: Sequence[MVector],
    ) -> None:

        self._validate_targets(positions)

        for particle, position in zip(self.particles, positions, strict=False):
            particle.reset(position)

        self._previous_targets = [MVector(position) for position in positions]

        self._previous_delta_time = None
        self.time = 0.0

    def _validate_targets(
        self,
        targets: Sequence[MVector],
    ) -> None:

        if len(targets) != len(self.particles):
            raise ValueError("Target count must match particle count.")

    def _apply_forces(
        self,
        targets: Sequence[MVector],
    ) -> None:

        gravity = self.settings.gravity

        frequency = self.settings.stiffness * 5.0
        spring_constant = (2.0 * math.pi * frequency) ** 2

        for particle, target in zip(self.particles, targets, strict=False):
            if particle.pinned:
                particle.reset(target)
                continue

            spring_force = (target - particle.position) * spring_constant

            wind_force = self.wind.sample(
                position=particle.position,
                time=self.time,
            )

            particle.acceleration = gravity + spring_force + wind_force

    def _solve_constraints(self) -> None:

        settings = self.settings

        iterations = max(1, settings.iterations)

        friction = max(
            0.0,
            min(1.0, settings.collision_friction),
        )

        iteration_friction = 1.0 - (1.0 - friction) ** (1.0 / iterations)

        radius = settings.collision_radius + settings.collision_margin

        for _ in range(iterations):
            # Preserve segment lengths.
            if settings.preserve_length:
                for constraint in self.constraints:
                    constraint.solve()

            if not settings.collision_enabled:
                continue

            # Resolve entire segment collisions.
            if settings.collision_analytic_segments:
                for particle_a, particle_b in zip(
                    self.particles[:-1],
                    self.particles[1:],
                    strict=True,
                ):
                    for collider in self.colliders:
                        solve_analytic_segment_collision(
                            particle_a=particle_a,
                            particle_b=particle_b,
                            collider=collider,
                            radius=radius,
                        )

            # Resolve individual particle collisions.
            for particle in self.particles:
                for collider in self.colliders:
                    solve_collision(
                        particle=particle,
                        collider=collider,
                        radius=radius,
                        friction=iteration_friction,
                    )

    def set_colliders(
        self,
        colliders: Sequence[Collider],
    ) -> None:

        self.colliders = list(colliders)

    def step(
        self,
        delta_time: float,
        targets: Sequence[MVector],
    ) -> list[MVector]:

        self._validate_targets(targets)

        if delta_time <= 0.0:
            raise ValueError("Delta time must be positive.")

        substeps = max(1, self.settings.substeps)
        sub_delta = delta_time / substeps

        retention = math.exp(-self.settings.damping * 12.0 * sub_delta)

        self.particles[0].inverse_mass = 0.0 if self.settings.pin_root else 1.0

        for index in range(substeps):
            self.time += sub_delta

            # Rest of the existing substep code...
            weight = (index + 1) / substeps

            sub_targets = [
                previous + (target - previous) * weight
                for previous, target in zip(self._previous_targets, targets, strict=False)
            ]

            self._apply_forces(sub_targets)

            time_ratio = (
                sub_delta / self._previous_delta_time
                if self._previous_delta_time is not None
                else 1.0
            )

            for particle in self.particles:
                particle.integrate(
                    delta_time=sub_delta,
                    retention=retention,
                    time_ratio=time_ratio,
                )

            # NEW: Check the path traveled during integration.
            self._solve_swept_collisions()

            # Existing positional constraints.
            self._solve_constraints()

            self._previous_delta_time = sub_delta

            self._solve_constraints()

            self._previous_delta_time = sub_delta

        self._previous_targets = [MVector(target) for target in targets]

        return [
            target + (particle.position - target) * self.settings.strength
            for particle, target in zip(self.particles, targets, strict=False)
        ]
