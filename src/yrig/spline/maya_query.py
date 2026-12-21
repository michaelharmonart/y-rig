from maya import cmds
from maya.api.OpenMaya import (
    MDoubleArray,
    MFnNurbsCurve,
    MPointArray,
    MSpace,
)

from yrig.maya_api.utils import get_dag_path, get_depend_node
from yrig.spline.math import maya_to_standard_knots
from yrig.structs.transform import Vector3


def get_knots(curve_shape: str) -> list[float]:
    """Retrieve the standard (full) knot vector for a NURBS curve shape.

    Reads the internal Maya knot vector via the API and converts it to the
    standard form by restoring the two omitted boundary knot values.  The
    returned vector has length ``num_cvs + degree + 1`` and is suitable for
    direct use with the spline evaluation utilities in `spline.math`.

    Args:
        curve_shape: The name of a NURBS curve **shape** node (not the
            transform).

    Returns:
        The full knot vector as a list of floats.

    See Also:
        `maya_to_standard_knots` for details on the conversion.
    """
    curve_obj = get_depend_node(curve_shape)
    fn_curve: MFnNurbsCurve = MFnNurbsCurve(curve_obj)

    knots_array: MDoubleArray = fn_curve.knots()
    knots: list[float] = [knot for knot in knots_array]

    # Now convert the knot vector from the Maya form to the standard form by filling out the missing values.
    degree: int = cmds.getAttr(f"{curve_shape}.degree")
    periodic: bool = cmds.getAttr(f"{curve_shape}.form") == 2
    out_knots: list[float] = maya_to_standard_knots(knots=knots, degree=degree, periodic=periodic)
    return out_knots


def get_cvs(curve_shape: str) -> list[Vector3]:
    """Retrieve the world-space positions of all CVs on a NURBS curve shape.

    Uses the Maya API (``MFnNurbsCurve.cvPositions``) to efficiently query
    every control vertex and returns them as lightweight
    `Vector3` instances.

    Args:
        curve_shape: The name of a NURBS curve **shape** node (not the
            transform).

    Returns:
        An ordered list of `Vector3` objects,
        one per CV, in world space.
    """
    dag_path = get_dag_path(curve_shape)
    fn_curve: MFnNurbsCurve = MFnNurbsCurve(dag_path)

    cv_positions: MPointArray = fn_curve.cvPositions(space=MSpace.kWorld)
    positions: list[Vector3] = [Vector3(point.x, point.y, point.z) for point in cv_positions]
    return positions


def get_cv_weights(curve_shape: str) -> list[float]:
    """
    Gets the weights of all CVs for a given curve shape.
    Args:
        curve_shape(str): Name of curve shape node.
    Returns:
        list: A list of CV weight values.
    """
    dag_path = get_dag_path(curve_shape)
    fn_curve: MFnNurbsCurve = MFnNurbsCurve(dag_path)

    cv_positions: MPointArray = fn_curve.cvPositions(space=MSpace.kWorld)
    weights: list[float] = [point.w for point in cv_positions]
    return weights
