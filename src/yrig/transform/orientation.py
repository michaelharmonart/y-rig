from maya.api.OpenMaya import MMatrix, MVector


def convert_matrix_axes(
    matrix: MMatrix,
    source_axes: str | tuple[str, str, str] = "yxz",
    target_axes: str | tuple[str, str, str] = "xyz",
    preserve_handedness: bool = True,
) -> MMatrix:
    """
    Convert a matrix between local axis conventions.

    Supports signed and unsigned axis conventions.

    Args:
        matrix:
            Original transformation matrix.

        source_axes:
            Original primary, secondary, and tertiary axes.

        target_axes:
            Desired primary, secondary, and tertiary axes.

        preserve_handedness:
            If True, preserve the original matrix handedness.
            If False, force a right-handed coordinate system.

    Returns:
        Converted transformation matrix with its original
        world-space position preserved.
    """

    source_axes = tuple(source_axes)  # type:ignore
    target_axes = tuple(target_axes)  # type:ignore

    for axes in (source_axes, target_axes):
        if len(axes) != 3 or {axis.removeprefix("-") for axis in axes} != {"x", "y", "z"}:
            raise ValueError(f"Invalid axis convention: {axes}")

    matrix = MMatrix(matrix)

    # --------------------------------------------------
    # Original matrix handedness
    # --------------------------------------------------

    original_determinant = matrix.det3x3()

    if abs(original_determinant) < 1e-8:
        raise ValueError("Cannot convert a singular matrix.")

    original_sign = -1.0 if original_determinant < 0.0 else 1.0

    desired_sign = original_sign if preserve_handedness else 1.0

    # --------------------------------------------------
    # Original local axes
    # --------------------------------------------------

    original_vectors = {
        "x": MVector(matrix[0], matrix[1], matrix[2]),
        "y": MVector(matrix[4], matrix[5], matrix[6]),
        "z": MVector(matrix[8], matrix[9], matrix[10]),
    }

    vectors = {}

    # --------------------------------------------------
    # Remap local axes
    # --------------------------------------------------

    for source, target in zip(
        source_axes,
        target_axes,
        strict=True,
    ):
        source_name = source.removeprefix("-")
        target_name = target.removeprefix("-")

        vector = MVector(original_vectors[source_name])

        if source.startswith("-"):
            vector *= -1.0

        if target.startswith("-"):
            vector *= -1.0

        vectors[target_name] = vector

    # --------------------------------------------------
    # Preserve the requested handedness
    # --------------------------------------------------

    determinant = (vectors["x"] ^ vectors["y"]) * vectors["z"]

    current_sign = -1.0 if determinant < 0.0 else 1.0

    if current_sign != desired_sign:
        tertiary = target_axes[2].removeprefix("-")
        vectors[tertiary] *= -1.0

    # --------------------------------------------------
    # Reconstruct the matrix
    # --------------------------------------------------

    x = vectors["x"]
    y = vectors["y"]
    z = vectors["z"]

    return MMatrix(
        [
            x.x,
            x.y,
            x.z,
            0.0,
            y.x,
            y.y,
            y.z,
            0.0,
            z.x,
            z.y,
            z.z,
            0.0,
            matrix[12],
            matrix[13],
            matrix[14],
            1.0,
        ]
    )
