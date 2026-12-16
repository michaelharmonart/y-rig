import math
import random

from maya.api.OpenMaya import MVector

from .noise import vector_noise
from .settings import DynamicsSettings


class WindForce:
    """Directional wind with turbulence and random noise."""

    def __init__(self, settings: DynamicsSettings):
        self.settings = settings

        self._seed = None
        self._phases = (0.0, 0.0, 0.0)

    def _get_phases(self) -> tuple[float, float, float]:
        """Cache deterministic phase offsets."""

        seed = self.settings.wind_seed

        if seed != self._seed:
            rng = random.Random(seed)

            self._phases = (
                rng.uniform(0.0, math.tau),
                rng.uniform(0.0, math.tau),
                rng.uniform(0.0, math.tau),
            )

            self._seed = seed

        return self._phases

    def sample(
        self,
        position: MVector,
        time: float,
    ) -> MVector:

        settings = self.settings

        if not settings.wind_enabled:
            return MVector()

        force = MVector()

        # --------------------------------------------------
        # Directional wind and periodic turbulence.
        # --------------------------------------------------

        direction = MVector(*settings.wind_direction)

        if direction.length() > 1e-8 and settings.wind_strength > 1e-8:
            direction.normalize()

            phase_x, phase_y, phase_z = self._get_phases()

            frequency = settings.wind_frequency
            turbulence = settings.wind_turbulence

            t = time * frequency * math.tau
            spatial = 0.05

            turbulence_vector = MVector(
                math.sin(t + position.z * spatial + phase_x),
                math.sin(t * 0.73 + position.x * spatial + phase_y),
                math.sin(t * 1.31 + position.y * spatial + phase_z),
            )

            gust = 1.0 + turbulence * math.sin(t + phase_x)

            directional_force = direction * gust + turbulence_vector * turbulence * 0.5

            force += directional_force * settings.wind_strength

        # --------------------------------------------------
        # Continuous random wind noise.
        # --------------------------------------------------

        if settings.wind_noise_strength > 0.0:
            noise = vector_noise(
                position=position,
                time=time,
                frequency=settings.wind_noise_frequency,
                spatial_scale=settings.wind_noise_scale,
                seed=settings.wind_seed,
                octaves=settings.wind_noise_octaves,
            )

            force += noise * settings.wind_noise_strength

        # Convert normalized acceleration to cm/s².
        return force * 981.0
