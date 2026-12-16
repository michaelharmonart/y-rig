import math
import random
from functools import lru_cache

from maya.api.OpenMaya import MVector


@lru_cache(maxsize=8192)
def _random_value(index: int, seed: int) -> float:
    """Generate a deterministic random value."""

    rng = random.Random(index * 374761393 + seed * 668265263)

    return rng.uniform(-1.0, 1.0)


def _smoothstep(value: float) -> float:
    """Quintic interpolation for smooth noise transitions."""

    return value**3 * (value * (value * 6.0 - 15.0) + 10.0)


def noise_1d(
    value: float,
    seed: int = 0,
) -> float:
    """Sample continuous seeded value noise."""

    index = math.floor(value)
    fraction = value - index

    a = _random_value(index, seed)
    b = _random_value(index + 1, seed)

    weight = _smoothstep(fraction)

    return a + (b - a) * weight


def fractal_noise(
    value: float,
    seed: int = 0,
    octaves: int = 3,
    persistence: float = 0.5,
    lacunarity: float = 2.0,
) -> float:
    """Combine multiple frequencies of continuous noise."""

    result = 0.0
    total_amplitude = 0.0

    amplitude = 1.0
    frequency = 1.0

    for octave in range(max(1, octaves)):
        result += (
            noise_1d(
                value=value * frequency,
                seed=seed + octave * 31,
            )
            * amplitude
        )

        total_amplitude += amplitude

        amplitude *= persistence
        frequency *= lacunarity

    return result / total_amplitude


def vector_noise(
    position: MVector,
    time: float,
    frequency: float = 1.0,
    spatial_scale: float = 0.05,
    seed: int = 0,
    octaves: int = 3,
) -> MVector:
    """Sample independent noise components along XYZ."""

    t = time * frequency

    x = fractal_noise(
        value=t + position.z * spatial_scale,
        seed=seed + 101,
        octaves=octaves,
    )

    y = fractal_noise(
        value=t + position.x * spatial_scale,
        seed=seed + 203,
        octaves=octaves,
    )

    z = fractal_noise(
        value=t + position.y * spatial_scale,
        seed=seed + 307,
        octaves=octaves,
    )

    return MVector(x, y, z)
