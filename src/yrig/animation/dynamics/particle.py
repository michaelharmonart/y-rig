from dataclasses import dataclass, field

from maya.api.OpenMaya import MVector


@dataclass
class Particle:
    position: MVector
    previous_position: MVector

    inverse_mass: float = 1.0
    acceleration: MVector = field(default_factory=MVector)

    @classmethod
    def create(
        cls,
        position: MVector,
        pinned: bool = False,
    ) -> "Particle":

        return cls(
            position=MVector(position),
            previous_position=MVector(position),
            inverse_mass=0.0 if pinned else 1.0,
        )

    @property
    def pinned(self) -> bool:
        return self.inverse_mass == 0.0

    @property
    def displacement(self) -> MVector:
        return self.position - self.previous_position

    def reset(self, position: MVector) -> None:
        self.position = MVector(position)
        self.previous_position = MVector(position)
        self.acceleration = MVector()

    def integrate(
        self,
        delta_time: float,
        retention: float,
        time_ratio: float = 1.0,
    ) -> None:

        if self.pinned:
            return

        displacement = self.displacement * retention * time_ratio

        next_position = self.position + displacement + self.acceleration * delta_time**2

        self.previous_position = MVector(self.position)
        self.position = next_position
        self.acceleration = MVector()
