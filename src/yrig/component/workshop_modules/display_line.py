from maya import cmds


def create_connection_curve(
    start: str,
    end: str,
    parent: str | None = None,
    name: str = "connection",
) -> str:
    """
    Create a display-only straight curve between two transforms.

    The curve CVs are driven directly from the world positions of
    start and end, converted into the curve's local space.
    """

    # --------------------------------------------------
    # Create curve
    # --------------------------------------------------

    curve = cmds.curve(
        degree=1,
        point=[
            (0, 0, 0),
            (0, 0, 0),
        ],
        name=name,
    )

    if parent:
        curve = cmds.parent(curve, parent)[0]

    shape = cmds.listRelatives(
        curve,
        shapes=True,
        noIntermediate=True,
        fullPath=True,
    )[0]

    # Keep the curve transform clean.
    cmds.setAttr(f"{curve}.translate", 0, 0, 0)  # type:ignore
    cmds.setAttr(f"{curve}.rotate", 0, 0, 0)  # type:ignore
    cmds.setAttr(f"{curve}.scale", 1, 1, 1)  # type:ignore

    # --------------------------------------------------
    # Drive CVs
    # --------------------------------------------------

    for index, driver in enumerate((start, end)):
        mult_matrix = cmds.createNode(
            "multMatrix",
            name=f"{name}_{index:02d}_mm",
        )

        decompose_matrix = cmds.createNode(
            "decomposeMatrix",
            name=f"{name}_{index:02d}_dm",
        )

        # Driver world space
        cmds.connectAttr(
            f"{driver}.worldMatrix[0]",
            f"{mult_matrix}.matrixIn[0]",
        )

        # Convert world space -> curve local space
        cmds.connectAttr(
            f"{curve}.worldInverseMatrix[0]",
            f"{mult_matrix}.matrixIn[1]",
        )

        # Extract local translation
        cmds.connectAttr(
            f"{mult_matrix}.matrixSum",
            f"{decompose_matrix}.inputMatrix",
        )

        # Drive the curve CV
        cmds.connectAttr(
            f"{decompose_matrix}.outputTranslate",
            f"{shape}.controlPoints[{index}]",
        )

    # --------------------------------------------------
    # Display
    # --------------------------------------------------

    cmds.setAttr(f"{shape}.overrideEnabled", 1)  # type:ignore
    cmds.setAttr(f"{shape}.overrideDisplayType", 1)  # type:ignore

    return curve
