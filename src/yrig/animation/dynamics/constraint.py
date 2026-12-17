from dataclasses import dataclass

from .particle import Particle


@dataclass
class DistanceConstraint:
    particle_a: Particle
    particle_b: Particle

    rest_length: float

    @classmethod
    def create(
        cls,
        particle_a: Particle,
        particle_b: Particle,
    ) -> "DistanceConstraint":

        rest_length = (particle_b.position - particle_a.position).length()

        return cls(
            particle_a=particle_a,
            particle_b=particle_b,
            rest_length=rest_length,
        )

    def solve(self) -> None:

        delta = self.particle_b.position - self.particle_a.position

        distance = delta.length()

        if distance < 1e-8:
            return

        weight_a = self.particle_a.inverse_mass
        weight_b = self.particle_b.inverse_mass

        total_weight = weight_a + weight_b

        if total_weight <= 0.0:
            return

        error = distance - self.rest_length

        correction = delta * (error / distance)

        self.particle_a.position += correction * (weight_a / total_weight)

        self.particle_b.position -= correction * (weight_b / total_weight)
