from maya.api.OpenMaya import MMatrix, MVector


def convert_matrix_axes(
    matrix: MMatrix,
    source_axes: str | tuple[str, str, str] = "yxz",
    target_axes: str | tuple[str, str, str] = "xyz",
) -> MMatrix:
    """
    Convert between signed or unsigned axis conventions.

    Examples:
        "yxz" -> "xyz"
        ("-y", "x", "z") -> ("x", "y", "z")
    """
    source_axes = tuple(source_axes)  # type:ignore
    target_axes = tuple(target_axes)  # type:ignore

    for axes in (source_axes, target_axes):
        if len(axes) != 3 or {axis.removeprefix("-") for axis in axes} != {"x", "y", "z"}:
            raise ValueError(f"Invalid axis convention: {axes}")

    matrix = MMatrix(matrix)

    original_vectors = {
        "x": MVector(matrix[0], matrix[1], matrix[2]),
        "y": MVector(matrix[4], matrix[5], matrix[6]),
        "z": MVector(matrix[8], matrix[9], matrix[10]),
    }

    vectors = {}

    for source, target in zip(source_axes, target_axes, strict=False):
        source_name = source.removeprefix("-")
        target_name = target.removeprefix("-")

        vector = MVector(original_vectors[source_name])

        if source.startswith("-"):
            vector *= -1.0

        if target.startswith("-"):
            vector *= -1.0

        vectors[target_name] = vector

    # Maintain a right-handed coordinate system.
    determinant = (vectors["x"] ^ vectors["y"]) * vectors["z"]

    if determinant < 0.0:
        tertiary = target_axes[2].removeprefix("-")
        vectors[tertiary] *= -1.0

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
