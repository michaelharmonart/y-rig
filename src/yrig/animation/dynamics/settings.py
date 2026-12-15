from dataclasses import dataclass

from maya.api.OpenMaya import MVector


@dataclass
class DynamicsSettings:
    stiffness: float = 0.3
    damping: float = 0.15
    strength: float = 1.0

    # Gravity
    gravity_enabled: bool = True
    gravity_strength: float = 0.0
    gravity_direction: tuple[float, float, float] = (0.0, -1.0, 0.0)

    substeps: int = 4
    iterations: int = 8

    preserve_length: bool = True
    pin_root: bool = True

    @property
    def gravity(self) -> MVector:
        """Return the gravity acceleration in cm/s²."""

        if not self.gravity_enabled:
            return MVector()

        direction = MVector(*self.gravity_direction)

        if direction.length() < 1e-8:
            return MVector()

        direction.normalize()

        return direction * 981.0 * self.gravity_strength
