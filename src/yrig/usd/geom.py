import numpy as np
from pxr import Gf, Vt


def get_transformed_points(
    points: Vt.Vec3fArray,
    matrix: Gf.Matrix4d,
) -> Vt.Vec3fArray:
    """Apply an affine transform without modifying the source points."""

    matrix_array = np.asarray(matrix)
    transformed = np.asarray(points) @ matrix_array[:3, :3]
    transformed += matrix_array[3, :3]
    return Vt.Vec3fArray.FromNumpy(transformed)
