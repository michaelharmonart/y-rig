from yrig.transform.orientation import convert_matrix_axes


from dataclasses import dataclass

import maya.cmds as cmds
from maya.api.OpenMaya import MMatrix, MVector

from itertools import pairwise


@dataclass
class JointChainOrientation:
    primary: str
    secondary: str
    tertiary: str
    confidence: float

    @property
    def axes(self) -> str:
        return "".join(
            axis.removeprefix("-")
            for axis in (
                self.primary,
                self.secondary,
                self.tertiary,
            )
        )

    @property
    def signed_axes(self) -> tuple[str, str, str]:
        return self.primary, self.secondary, self.tertiary


def convert_guide_axes(
    guides: str | list[str],
    source_axes: str = "yxz",
    target_axes: str = "xyz",
    preserve_children: bool = True,
) -> list[str]:
    """
    Convert the local axis convention of existing guides.

    Supports individual guides and hierarchical guide chains.
    Guides are processed from parent to child.

    Returns:
        List of converted guide names.
    """
    if isinstance(guides, str):
        guides = [guides]

    if not guides:
        return []

    guides = list(dict.fromkeys(cmds.ls(guides, long=True, transforms=True) or []))  # type:ignore

    # Process parents before children.
    guides.sort(key=lambda guide: guide.count("|"))

    # Cache converted matrices before changing the hierarchy.
    matrices = {
        guide: convert_matrix_axes(
            matrix=MMatrix(cmds.xform(guide, query=True, worldSpace=True, matrix=True)),
            source_axes=source_axes,
            target_axes=target_axes,
        )
        for guide in guides
    }

    cmds.undoInfo(openChunk=True)

    try:
        for guide in guides:
            children = (
                (
                    cmds.listRelatives(
                        guide,
                        children=True,
                        fullPath=True,
                        type="transform",
                    )
                    or []
                )
                if preserve_children
                else []
            )

            child_matrices = {
                child: cmds.xform(
                    child,
                    query=True,
                    worldSpace=True,
                    matrix=True,
                )
                for child in children
            }

            cmds.xform(
                guide,
                worldSpace=True,
                matrix=list(matrices[guide]),  # type:ignore
            )

            # Restore children before processing the next guide.
            for child, matrix in child_matrices.items():
                cmds.xform(
                    child,
                    worldSpace=True,
                    matrix=matrix,  # type:ignore
                )

    finally:
        cmds.undoInfo(closeChunk=True)

    return guides


def get_matrix_vectors(matrix: MMatrix) -> dict[str, MVector]:
    """Return the normalized local axes of a matrix."""
    return {
        "x": MVector(matrix[0], matrix[1], matrix[2]).normal(),
        "y": MVector(matrix[4], matrix[5], matrix[6]).normal(),
        "z": MVector(matrix[8], matrix[9], matrix[10]).normal(),
    }


def get_closest_axis(
    direction: MVector,
    vectors: dict[str, MVector],
) -> tuple[str, float]:
    """Find the signed local axis closest to a direction."""
    direction = direction.normal()

    scores = {axis: vector * direction for axis, vector in vectors.items()}

    axis = max(scores, key=lambda axis: abs(scores[axis]))
    score = scores[axis]

    if score < 0.0:
        axis = f"-{axis}"

    return axis, abs(score)


def estimate_joint_chain_orientation(
    joints: list[str],
    up_axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
) -> JointChainOrientation:
    """
    Estimate the dominant orientation convention of a joint chain.

    The primary axis is estimated from the direction down the chain.
    The secondary axis is estimated from the bend plane, or the
    supplied world-space up axis for straight chains.

    The terminal joint is excluded from detection.
    """
    if len(joints) < 2:
        raise ValueError("At least two joints are required.")

    matrices = [
        MMatrix(
            cmds.xform(
                joint,
                query=True,
                worldSpace=True,
                matrix=True,
            )
        )
        for joint in joints
    ]

    positions = [MVector(matrix[12], matrix[13], matrix[14]) for matrix in matrices]

    primary_scores = dict.fromkeys(
        ("x", "-x", "y", "-y", "z", "-z"),
        0.0,
    )

    secondary_scores = primary_scores.copy()

    directions = [end - start for start, end in pairwise(positions)]

    # Estimate the dominant bend plane.
    normal = MVector()

    for first, second in pairwise(directions):
        normal += first.normal() ^ second.normal()

    has_bend_plane = normal.length() > 1e-5

    if has_bend_plane:
        normal.normalize()

    valid_segments = 0

    # Estimate the primary axis across the entire chain.
    for matrix, direction in zip(matrices, directions, strict=False):
        if direction.length() < 1e-5:
            continue

        vectors = get_matrix_vectors(matrix)

        axis, score = get_closest_axis(direction, vectors)

        primary_scores[axis] += score
        valid_segments += 1

    if not valid_segments:
        raise ValueError("The joint chain has no valid segments.")

    primary = max(primary_scores, key=primary_scores.__getitem__)
    primary_name = primary.removeprefix("-")

    # Estimate the secondary axis.
    for matrix, direction in zip(matrices, directions, strict=False):
        if direction.length() < 1e-5:
            continue

        direction = direction.normal()
        vectors = get_matrix_vectors(matrix)

        vectors.pop(primary_name)

        if has_bend_plane:
            up = normal ^ direction
        else:
            up = MVector(*up_axis)

        # Project the up vector perpendicular to the chain.
        up -= direction * (up * direction)

        if up.length() < 1e-5:
            fallback = min(
                (
                    MVector(1, 0, 0),
                    MVector(0, 1, 0),
                    MVector(0, 0, 1),
                ),
                key=lambda axis: abs(axis * direction),
            )

            up = fallback - direction * (fallback * direction)

        axis, score = get_closest_axis(up, vectors)
        secondary_scores[axis] += score

    secondary = max(
        (axis for axis in secondary_scores if axis.removeprefix("-") != primary_name),
        key=secondary_scores.__getitem__,
    )

    secondary_name = secondary.removeprefix("-")

    tertiary = next(axis for axis in "xyz" if axis not in (primary_name, secondary_name))

    # Determine the tertiary sign from permutation handedness.
    order = ["xyz".index(axis) for axis in (primary_name, secondary_name, tertiary)]

    inversions = sum(first > second for i, first in enumerate(order) for second in order[i + 1 :])

    sign = (-1) ** inversions

    if primary.startswith("-"):
        sign *= -1

    if secondary.startswith("-"):
        sign *= -1

    if sign < 0:
        tertiary = f"-{tertiary}"

    return JointChainOrientation(
        primary=primary,
        secondary=secondary,
        tertiary=tertiary,
        confidence=primary_scores[primary] / valid_segments,
    )


def auto_convert_joint_chain_axes(
    joints: list[str],
    target_axes: str | tuple[str, str, str] = "xyz",
    up_axis: tuple[float, float, float] = (0.0, 1.0, 0.0),
    min_confidence: float = 0.8,
    preserve_children: bool = True,
) -> JointChainOrientation:
    """
    Automatically detect and convert a joint chain's orientation.

    Joints must be supplied in root-to-tip order.

    Returns:
        The detected original orientation.
    """
    orientation = estimate_joint_chain_orientation(
        joints=joints,
        up_axis=up_axis,
    )

    if orientation.confidence < min_confidence:
        raise ValueError(
            "Unable to reliably determine joint chain orientation. "
            f"Confidence: {orientation.confidence:.2f}"
        )

    convert_guide_axes(
        guides=joints,
        source_axes=orientation.signed_axes,  # type:ignore
        target_axes=target_axes,  # type:ignore
        preserve_children=preserve_children,
    )

    return orientation
