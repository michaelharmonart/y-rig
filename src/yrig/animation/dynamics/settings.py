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

    # Wind
    wind_enabled: bool = False
    wind_strength: float = 0.0
    wind_direction: tuple[float, float, float] = (1.0, 0.0, 0.0)

    wind_turbulence: float = 0.3
    wind_frequency: float = 1.0
    wind_seed: int = 0

    # Random wind noise
    wind_noise_strength: float = 0.0
    wind_noise_frequency: float = 1.5
    wind_noise_scale: float = 0.05
    wind_noise_octaves: int = 3

    # Collision
    collision_enabled: bool = True
    collision_radius: float = 0.5
    collision_friction: float = 0.2

    # Output channels
    simulate_translate: bool = False
    simulate_rotate: bool = True

    # Virtual tip for single-control dynamics
    tip_length: float = 5.0
    tip_axis: tuple[float, float, float] = (0.0, -1.0, 0.0)

    collision_analytic_segments: bool = True
    collision_swept_enabled: bool = True
    collision_margin: float = 0.1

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
