from collections.abc import Sequence

from maya.api.OpenMaya import (
    MMatrix,
    MQuaternion,
    MVector,
)

EPSILON = 1e-8


def get_matrix_position(matrix: MMatrix) -> MVector:
    """Extract the translation from a world matrix."""

    return MVector(
        matrix[12],
        matrix[13],
        matrix[14],
    )


def set_matrix_position(
    matrix: MMatrix,
    position: MVector,
) -> MMatrix:
    """Return a copy of a matrix with a new translation."""

    result = MMatrix(matrix)

    result[12] = position.x
    result[13] = position.y
    result[14] = position.z

    return result


def get_swing_rotation(
    source_direction: MVector,
    target_direction: MVector,
) -> MQuaternion:
    """Calculate the shortest rotation between two directions."""

    if source_direction.length() < EPSILON or target_direction.length() < EPSILON:
        return MQuaternion()

    return source_direction.normal().rotateTo(target_direction.normal())


def reconstruct_chain_matrices(
    animated_matrices: Sequence[MMatrix],
    simulated_positions: Sequence[MVector],
    strength: float = 1.0,
) -> list[MMatrix]:
    """
    Reconstruct a chain using simulated segment directions.

    The original animated orientation and scale are transported
    along the simulated direction without requiring an aim axis.

    Segment lengths are taken from the original animation.
    """

    count = len(animated_matrices)

    if count < 2:
        raise ValueError("At least two matrices are required.")

    if count != len(simulated_positions):
        raise ValueError("Matrix and simulated position counts must match.")

    strength = max(0.0, min(1.0, strength))

    animated_positions = [get_matrix_position(matrix) for matrix in animated_matrices]

    result = []

    position = animated_positions[0] + (simulated_positions[0] - animated_positions[0]) * strength

    swing = MQuaternion()

    for index, matrix in enumerate(animated_matrices):
        if index < count - 1:
            animated_direction = animated_positions[index + 1] - animated_positions[index]

            simulated_direction = simulated_positions[index + 1] - simulated_positions[index]

            target_swing = get_swing_rotation(
                animated_direction,
                simulated_direction,
            )

            swing = MQuaternion.slerp(
                MQuaternion(),
                target_swing,
                strength,
            )

        # Apply the swing in world space.
        output_matrix = matrix * swing.asMatrix()

        # Rotation multiplication also affects translation,
        # so explicitly restore the reconstructed position.
        output_matrix = set_matrix_position(
            output_matrix,
            position,
        )

        result.append(output_matrix)

        # Reconstruct the next position using the original
        # animated segment length.
        if index < count - 1:
            position += animated_direction.rotateBy(swing)

    return result


def create_virtual_tip_matrix(
    matrix: MMatrix,
    length: float,
    axis: tuple[float, float, float],
) -> MMatrix:
    """Create a virtual endpoint along a transform's local axis."""

    direction = MVector(*axis)

    if direction.length() < EPSILON:
        raise ValueError("Virtual tip axis cannot be zero.")

    if length <= EPSILON:
        raise ValueError("Virtual tip length must be positive.")

    direction.normalize()

    # Transform the local direction into world space.
    direction = direction * matrix

    if direction.length() < EPSILON:
        raise ValueError("Invalid virtual tip direction.")

    direction.normalize()

    position = get_matrix_position(matrix) + direction * length

    return set_matrix_position(matrix, position)
