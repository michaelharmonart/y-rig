from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

from maya import cmds
from maya.api.OpenMaya import (
    MDoubleArray,
    MFnDependencyNode,
    MFnNurbsCurve,
    MFnNurbsCurveData,
    MPoint,
    MPointArray,
    MSpace,
)
from pxr import Gf, Sdf, Usd, UsdGeom, Vt

from yrig.control.utils import get_tagged_controls
from yrig.io import confirm_overwrite
from yrig.io.json import export_json, load_json
from yrig.maya_api.enum import NurbsCurveForm
from yrig.maya_api.utils import get_depend_node
from yrig.name import natural_sort_key
from yrig.spline.math import maya_to_standard_knots
from yrig.transform import create_transform, get_shapes
from yrig.usd import compose_layers
from yrig.usd.author import define_prim
from yrig.usd.compose import create_export_stage
from yrig.usd.geom import get_transformed_points

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

log = logging.getLogger(__name__)

SHAPE_LIBRARY_DIR = Path(Path(__file__).resolve().parent / "shape_library")
_control_shape_data_cache: dict[ControlShape, ControlShapeData] = {}


_FORMS = (
    MFnNurbsCurve.kOpen,
    MFnNurbsCurve.kClosed,
    MFnNurbsCurve.kPeriodic,
)


class ControlShape(Enum):
    """Enum for available control shapes with file names."""

    CIRCLE = "circle"
    SQUARE = "square"
    ROUND_SQUARE = "round_square"
    CUBE = "cube"
    SPHERE = "sphere"
    LOCATOR = "locator"
    DIAMOND = "diamond"
    TRIANGLE = "triangle"
    HEXAGON = "hexagon"
    LINE = "line"
    SEMI_CIRCLE = "semi_circle"

    @property
    def filename(self) -> str:
        """returns the filename of the json file representing the control shape."""
        return self.value


@dataclass(frozen=True)
class NurbsCurveData:
    degree: int
    form: int
    cv_positions: list[tuple[float, float, float]]
    cv_weights: list[float] | None
    knots: list[float]

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> NurbsCurveData:
        return cls(
            degree=data["degree"],
            form=data["form"],
            cv_positions=[tuple(p) for p in data["cv_positions"]],
            cv_weights=data["cv_weights"],
            knots=data["knots"],
        )


@dataclass(frozen=True)
class NamedNurbsCurveData:
    name: str
    curve: NurbsCurveData


@dataclass(frozen=True)
class ControlShapeData:
    curves: list[NamedNurbsCurveData]

    def to_dict(self) -> dict:
        return {curve.name: curve.curve.to_dict() for curve in self.curves}

    @classmethod
    def from_dict(cls, data: dict) -> ControlShapeData:
        return cls(
            curves=[
                NamedNurbsCurveData(name, NurbsCurveData.from_dict(curve_data))
                for name, curve_data in data.items()
            ]
        )


def get_cv_data(curve_shape: str) -> tuple[list[tuple[float, float, float]], list[float]]:
    """
    Gets both the positions and weights of all CVs for a given curve shape.
    Args:
        curve_shape (str): Name of curve shape node.
    Returns:
        tuple: (positions, weights)
            positions (list[tuple[float, float, float]]): List of CV positions
            weights (list[float]): List of CV weights
    """
    curve_obj = get_depend_node(curve_shape)
    fn_curve: MFnNurbsCurve = MFnNurbsCurve(curve_obj)

    cv_positions: MPointArray = fn_curve.cvPositions(space=MSpace.kObject)
    positions: list[tuple[float, float, float]] = [
        (point.x, point.y, point.z) for point in cv_positions
    ]
    weights: list[float] = [point.w for point in cv_positions]

    return positions, weights


def get_knots(curve_shape: str) -> list[float]:
    """
    Gets the knot vector for a given curve shape.
    Args:
        curve_shape(str): Name of curve shape node.
    Returns:
        list: A list of knot values. (aka knot vector)
    """
    curve_obj = get_depend_node(curve_shape)
    fn_curve: MFnNurbsCurve = MFnNurbsCurve(curve_obj)

    knots_array: MDoubleArray = fn_curve.knots()
    knots: list[float] = [knot for knot in knots_array]
    return knots


def get_control_shape_data(curve: str) -> ControlShapeData:
    curves: list[NamedNurbsCurveData] = []
    for curve_shape in get_shapes(transform=curve):
        degree: int = cmds.getAttr(curve_shape + ".degree")
        form: int = cmds.getAttr(curve_shape + ".form")
        cv_positions, cv_weights = get_cv_data(curve_shape=curve_shape)
        knots: list[float] = get_knots(curve_shape=curve_shape)
        curve_data = NurbsCurveData(degree, form, cv_positions, cv_weights, knots)
        curves.append(NamedNurbsCurveData(curve_shape, curve_data))
    return ControlShapeData(curves)


def export_control_shape_data_to_usd(data: ControlShapeData, name: str, filepath: Path) -> None:
    stage = create_export_stage()
    prim = define_prim_from_control_shape_data(stage, f"/{name}", data)
    stage.SetDefaultPrim(prim)
    to_export = stage.GetEditTarget().GetLayer()
    to_export.Export(str(filepath), args={"format": "usda"})


def control_shape_data_from_usd(filepath: Path) -> ControlShapeData:
    stage = Usd.Stage.Open(str(filepath))
    prim = stage.GetDefaultPrim()
    data = control_shape_data_from_prim(prim)
    return data


def control_shape_data_from_json(json_file: Path) -> ControlShapeData:
    data = load_json(json_file, dict)
    return ControlShapeData.from_dict(data)


def control_shape_data_from_library(curve_shape: ControlShape | str) -> ControlShapeData:
    """Load control shape data from the shape library."""
    if isinstance(curve_shape, str):
        curve_shape: ControlShape = ControlShape[curve_shape.strip().upper()]
    if curve_shape not in _control_shape_data_cache:
        file_path: Path = SHAPE_LIBRARY_DIR / f"{curve_shape.filename}.usda"
        if not file_path.exists():
            raise RuntimeError(
                f"The shape file for {curve_shape.filename} couldn't be found in the shape library. "
                f"You must write out the file {file_path} before reading."
            )
        _control_shape_data_cache[curve_shape] = control_shape_data_from_usd(file_path)
    return _control_shape_data_cache[curve_shape]


def _build_points(curve: NurbsCurveData) -> MPointArray:
    resolved_weights = (
        curve.cv_weights if curve.cv_weights is not None else [1 for i in curve.cv_positions]
    )
    points = MPointArray(
        [
            MPoint(x, y, z, weight)
            for (x, y, z), weight in zip(curve.cv_positions, resolved_weights, strict=True)
        ]
    )
    return points


def create_shape_from_named_curve_data(
    named_curve: NamedNurbsCurveData,
    parent: str,
    use_name: bool = True,
) -> str:
    """Create a NURBS curve shape directly under a transform."""
    curve = named_curve.curve
    points = _build_points(curve)
    shape_obj = MFnNurbsCurve().create(
        points,
        MDoubleArray(curve.knots),
        int(curve.degree),
        _FORMS[int(curve.form)],
        False,  # is2D
        True,  # rational
        get_depend_node(parent),
    )
    shape_fn: MFnDependencyNode = MFnDependencyNode(shape_obj)
    if use_name:
        return shape_fn.setName(named_curve.name)
    else:
        return shape_fn.name()


def create_curve_from_data(
    curve_data: ControlShapeData,
    name: str | None = None,
    parent: str | None = None,
) -> str:
    """Create a curve from serialized control shape data."""
    curve_transform: str = create_transform(name=name or "curve")
    for index, named_curve in enumerate(curve_data.curves):
        shape_node = create_shape_from_named_curve_data(
            named_curve, curve_transform, use_name=False
        )
        shape_name = f"{curve_transform}Shape" if index == 0 else f"{curve_transform}Shape{index}"
        if shape_name != shape_node:
            cmds.rename(shape_node, shape_name)
    if parent is not None:
        cmds.parent(curve_transform, parent)
    if name is not None:
        curve_transform = cmds.rename(curve_transform, name)
    return curve_transform


def create_curve(
    name: str | None = None,
    control_shape: ControlShape | str = ControlShape.CIRCLE,
    parent: str | None = None,
) -> str:
    """
    Creates a curve from the specified item in the shape library.

    Args:
        curve_shape(ControlShape): Name of the control shape to generate.
    Returns:
        str: Name of the generated curve transform.
    """
    if isinstance(control_shape, str):
        control_shape: ControlShape = ControlShape[control_shape.strip().upper()]
    curve_data = control_shape_data_from_library(curve_shape=control_shape)
    curve_transform = create_curve_from_data(curve_data, name or control_shape.name)
    return curve_transform


def write_curve_to_library(
    curve: str | None = None, name: str | None = None, force: bool = False
) -> None:
    """
    Saves selected or defined curve to shape library.

    Args:
        control(str): Name of control to save. If None, uses the current selection.
        name(str): Name of the json file to save. If None, uses the chosen control.
    Returns:
        list: A list of CV weight values.
    """
    # make sure we either define a curve or have one selected
    # also make sure we're using the transform node
    if not curve:
        selection: list[str] = cmds.ls(selection=True)
        if len(selection) == 0:
            raise RuntimeError(
                "Unable to write control shape to file, no control transform was defined, and no control is selected."
            )
        curve: str = selection[0]

    # if a name is not defined, use the curves name instead
    if not name:
        name: str = curve

    usd_path: Path = SHAPE_LIBRARY_DIR / f"{name}.usda"
    if usd_path.exists():
        if force:
            pass
        else:
            confirm: str = cmds.confirmDialog(
                title="File Overwrite",
                message=f"{usd_path} already exists and will be overwritten, are you sure you want to write the file?",
                button=["Yes", "No"],
                defaultButton="Yes",
                cancelButton="No",
                dismissString="No",
            )
            if confirm == "Yes":
                pass
            else:
                log.info(
                    f"The control shape file for {curve} was not written as there was already a file present at:"
                    f"{usd_path}"
                )
                return

    # get curve data
    curve_data = get_control_shape_data(curve=curve)
    export_control_shape_data_to_usd(curve_data, name, usd_path)
    log.info(f"The control shape for {curve} was written to the shape library at {usd_path}")


def _resolve_controls_ordered(controls: Iterable[str] | None = None) -> list[str]:
    if controls is None:
        return sorted(get_tagged_controls(), key=natural_sort_key)
    else:
        return sorted(controls, key=natural_sort_key)


def export_control_shapes_file(
    filepath: Path, controls: Iterable[str] | None = None, force: bool = False
) -> bool:
    """Export control shape data for the specified controls."""
    resolved_controls = _resolve_controls_ordered(controls)
    controls_shape_dict_data: dict[str, dict[str, ControlShapeData]] = {
        control: get_control_shape_data(control).to_dict() for control in resolved_controls
    }
    if not confirm_overwrite(filepath, force):
        return False
    export_json(filepath, controls_shape_dict_data, compact=False)
    log.info(f"Successfully exported control shapes file to {filepath}")
    return True


def add_override_for_controls(
    filepath: Path, controls: Iterable[str] | None = None, force: bool = False
) -> bool:
    """Add control shape overrides to an existing shape file,
    or if it doesn't exist create it and add the overrides.
    """
    resolved_controls = _resolve_controls_ordered(controls)
    if filepath.exists():
        control_shapes = load_control_shapes_file(filepath)
    else:
        control_shapes = {}
    override_controls_shapes: dict[str, ControlShapeData] = {
        control: get_control_shape_data(control) for control in resolved_controls
    }
    control_shapes.update(override_controls_shapes)
    sorted_control_shapes = dict(
        sorted(control_shapes.items(), key=lambda item: natural_sort_key(item[0]))
    )
    if not confirm_overwrite(filepath, force):
        return False
    export_json(
        filepath,
        {control: data.to_dict() for control, data in control_shapes.items()},
        compact=False,
    )
    log.info(
        f"Successfully added overrides for control shape(s): {', '.join(resolved_controls)} to file at {filepath}"
    )
    return True


def load_control_shapes_file(filepath: Path) -> dict[str, ControlShapeData]:
    if not filepath.exists():
        raise RuntimeError(f"There was no control shapes file found at {filepath}")
    control_dict = load_json(filepath, dict)
    return {control: ControlShapeData.from_dict(data) for control, data in control_dict.items()}


# Storing control data on the shape node is dumb, but for alwaysDrawOnTop it's the only way.
# Also mGear hooks things like visibility to the shape for some reason, so we need to maintain these.
@dataclass
class NurbsCurveShapeState:
    visibility: bool | str = True
    display_on_top: bool | str = False
    drawing_override: bool = False
    color_mode_rgb: bool = False
    color_index: int = 0
    color_rgb: tuple[float, float, float] = (0, 0, 0)
    color_alpha: float = 1

    def apply_to_nurbs_curve_shape(self, shape_node: str) -> None:
        default_state = NurbsCurveShapeState()
        if self.visibility != default_state.visibility:
            if isinstance(self.visibility, str):
                cmds.connectAttr(self.visibility, f"{shape_node}.visibility")
            else:
                cmds.setAttr(f"{shape_node}.visibility", self.visibility)  # type: ignore
        if self.display_on_top != default_state.display_on_top:
            if isinstance(self.display_on_top, str):
                cmds.connectAttr(self.display_on_top, f"{shape_node}.alwaysDrawOnTop")
            else:
                cmds.setAttr(f"{shape_node}.alwaysDrawOnTop", self.display_on_top)  # type: ignore
        if self.drawing_override != default_state.drawing_override:
            cmds.setAttr(f"{shape_node}.overrideEnabled", self.drawing_override)  # type: ignore
        if self.color_mode_rgb != default_state.drawing_override:
            cmds.setAttr(f"{shape_node}.drawOverride.overrideRGBColors", self.color_mode_rgb)  # type: ignore
        if self.color_index != default_state.color_index:
            cmds.setAttr(
                f"{shape_node}.drawOverride.overrideColor",
                self.color_index,  # type : ignore
            )
        if self.color_rgb != default_state.color_rgb:
            cmds.setAttr(
                f"{shape_node}.drawOverride.overrideColorRGB",
                *self.color_rgb,  # type : ignore
                type="float3",
            )
        if self.color_alpha != default_state.color_alpha:
            cmds.setAttr(f"{shape_node}.drawOverride.overrideColorA", self.color_alpha)  # type: ignore

    @classmethod
    def from_nurbs_curve_shape(cls, shape_node: str) -> NurbsCurveShapeState:
        visibility_attr = f"{shape_node}.visibility"
        visibility_connections = cmds.listConnections(
            visibility_attr, source=True, destination=False, plugs=True
        )
        if visibility_connections:
            visibility = visibility_connections[0]
        else:
            visibility = bool(cmds.getAttr(visibility_attr))

        display_on_top_attr = f"{shape_node}.alwaysDrawOnTop"
        display_on_top_connections = cmds.listConnections(
            display_on_top_attr, source=True, destination=False, plugs=True
        )
        if display_on_top_connections:
            display_on_top = display_on_top_connections[0]
        else:
            display_on_top = bool(cmds.getAttr(display_on_top_attr))

        drawing_override = bool(cmds.getAttr(f"{shape_node}.overrideEnabled"))
        color_mode_rgb = bool(cmds.getAttr(f"{shape_node}.drawOverride.overrideRGBColors"))
        color_index = int(cmds.getAttr(f"{shape_node}.drawOverride.overrideColor"))
        color_rgb: tuple[float, float, float] = cmds.getAttr(
            f"{shape_node}.drawOverride.overrideColorRGB"
        )[0]
        color_alpha: float = cmds.getAttr(f"{shape_node}.drawOverride.overrideColorA")
        return NurbsCurveShapeState(
            visibility,
            display_on_top,
            drawing_override,
            color_mode_rgb,
            color_index,
            color_rgb,
            color_alpha,
        )


def write_curve_data_to_shape(shape: str, curve: NurbsCurveData) -> None:
    """Overwrite the geometry of an existing nurbsCurve shape in place."""
    shape_obj = get_depend_node(shape)
    fn = MFnNurbsCurve(shape_obj)
    points = _build_points(curve)
    form = _FORMS[int(curve.form)]

    same_topology = (
        fn.degree == curve.degree
        and fn.form == form
        and fn.numCVs == len(points)
        and list(fn.knots()) == list(curve.knots)
    )
    if same_topology:
        fn.setCVPositions(points, MSpace.kObject)
        fn.updateCurve()
        return

    data_obj = MFnNurbsCurveData().create()
    MFnNurbsCurve().create(
        points,
        MDoubleArray(curve.knots),
        int(curve.degree),
        form,
        False,
        True,
        data_obj,
    )
    MFnDependencyNode(shape_obj).findPlug("create", False).setMObject(data_obj)


def apply_control_shape_data(control: str, data: ControlShapeData) -> None:
    old_shapes = {s.split("|")[-1]: s for s in get_shapes(control)}
    shape_state = NurbsCurveShapeState.from_nurbs_curve_shape(next(iter(old_shapes.values())))

    for shape_data in data.curves:
        existing = old_shapes.pop(shape_data.name, None)
        if existing is not None:
            write_curve_data_to_shape(existing, shape_data.curve)
        else:
            # Create it with its final name directly
            new_shape = create_shape_from_named_curve_data(shape_data, control)
            shape_state.apply_to_nurbs_curve_shape(new_shape)
            # Whatever wasn't matched by name no longer exists in the data
    if old_shapes:
        cmds.delete(list(old_shapes.values()))  # type: ignore


def compose_control_shapes_files(
    filepaths: Sequence[Path],
) -> dict[str, ControlShapeData]:
    """Compose control shape data from multiple files."""
    composed: dict[str, ControlShapeData] = {}
    for filepath in reversed(filepaths):
        if filepath.exists() and filepath.is_file():
            control_shapes = load_control_shapes_file(filepath)
        composed.update(control_shapes)
    return composed


def apply_control_shapes_file(filepath: Path, controls: Iterable[str] | None = None) -> None:
    """Apply control shape data from a file."""
    resolved_controls = set(_resolve_controls_ordered(controls))
    control_shapes_data = load_control_shapes_file(filepath)
    for control, control_shape_data in control_shapes_data.items():
        if control not in resolved_controls:
            continue
        apply_control_shape_data(control, control_shape_data)
    log.info(f"Control shapes loaded and applied from {filepath}")


def apply_control_shapes_files(
    filepaths: Iterable[Path], controls: Iterable[str] | None = None
) -> None:
    """
    Apply composed control shape data from multiple files.
    The highest layer should be given first, and then weaker layers/parents afterward.
    """
    resolved_controls = set(_resolve_controls_ordered(controls))
    for control, control_shape_data in compose_control_shapes_files(list(filepaths)).items():
        if control not in resolved_controls:
            continue
        apply_control_shape_data(control, control_shape_data)

    log.info("Control shapes loaded and applied from %s", list(filepaths))


def get_standard_knot_domain(knots: Sequence[float], order: int) -> tuple[float, float]:
    degree = order - 1
    if len(knots) < 2 * order:
        raise ValueError("Knot vector is too short for the specified curve order.")

    min_val = knots[degree]
    max_val = knots[-order]
    return (min_val, max_val)


def define_prim_from_control_shape_data(
    stage: Usd.Stage, path: Sdf.Path | str, data: ControlShapeData
) -> Usd.Prim:
    vertex_counts = []
    points = []
    weights = []
    orders = []
    knots = []
    ranges = []
    forms = []
    for named_curve_data in data.curves:
        curve_data = named_curve_data.curve
        raw_points = [Gf.Vec3f(*point) for point in curve_data.cv_positions]
        resolved_weights = (
            curve_data.cv_weights
            if curve_data.cv_weights is not None
            else [1 for i in curve_data.cv_positions]
        )
        points.extend(raw_points)
        weights.extend(resolved_weights)
        vertex_counts.append(len(raw_points))
        converted_knots = maya_to_standard_knots(
            curve_data.knots, curve_data.degree, curve_data.form == NurbsCurveForm.PERIODIC
        )
        knots.extend(converted_knots)
        order = curve_data.degree + 1
        orders.append(order)
        ranges.append(Gf.Vec2d(*get_standard_knot_domain(converted_knots, order)))
        forms.append(NurbsCurveForm(curve_data.form).usd_token)

    curves = UsdGeom.NurbsCurves.Define(stage, path)
    curves_prim = curves.GetPrim()
    forms_attr = curves_prim.GetAttribute("maya:form")
    if not forms_attr:
        forms_attr = curves_prim.CreateAttribute(
            "maya:form",
            Sdf.ValueTypeNames.TokenArray,
            custom=True,
            variability=Sdf.VariabilityVarying,
        )
    values = [
        (curves.GetPointsAttr(), Vt.Vec3fArray(points)),
        (curves.GetCurveVertexCountsAttr(), Vt.IntArray(vertex_counts)),
        (curves.GetPointWeightsAttr(), Vt.DoubleArray(weights)),
        (curves.GetKnotsAttr(), Vt.DoubleArray(knots)),
        (curves.GetRangesAttr(), Vt.Vec2dArray(ranges)),
        (curves.GetOrderAttr(), Vt.IntArray(orders)),
        (forms_attr, Vt.TokenArray(forms)),
    ]
    target_points = values[0][1]
    source_points = curves.GetPointsAttr().Get()

    # Control shapes are bundled together and can easily change topology.
    # We choose to override the entire prim or nothing at all to avoid them going out of sync
    other_attributes_match = all(
        attr.Get() == value
        for attr, value in values[1:]  # Skip point positions here
    )
    if source_points is not None and other_attributes_match:
        current_points = get_transformed_points(
            source_points,
            curves.GetLocalTransformation(),
        )
        if current_points == target_points:
            return curves_prim
    # Incoming points already contain the edits, so disable inherited transforms.
    if curves.GetOrderedXformOps():
        curves.ClearXformOpOrder()

    for attr, value in values:
        attr.Set(value)
    return curves_prim


def control_shape_data_from_prim(prim: Usd.Prim) -> ControlShapeData:
    curves = UsdGeom.NurbsCurves(prim)
    vertex_counts = curves.GetCurveVertexCountsAttr().Get()
    points = curves.GetPointsAttr().Get()
    weights_attr = curves.GetPointWeightsAttr()
    if weights_attr and weights_attr.HasAuthoredValue():
        weights = weights_attr.Get()
    else:
        weights = None
    orders = curves.GetOrderAttr().Get()
    knots = curves.GetKnotsAttr().Get()
    forms_attr = prim.GetAttribute("maya:form")
    if forms_attr and forms_attr.HasAuthoredValue():
        forms = forms_attr.Get()
    else:
        forms = None
    curves_transform = curves.GetLocalTransformation()
    transformed = not Gf.IsClose(curves_transform, Gf.Matrix4d(1), 1e-12)
    cv_offset = 0
    knot_offset = 0
    named_curves = []
    for index, num_cvs in enumerate(vertex_counts):
        order: int = orders[index]
        degree = order - 1
        num_knots: int = num_cvs + order
        raw_points: Vt.Vec3fArray = points[cv_offset : cv_offset + num_cvs]
        if transformed:
            transformed_cv_positions = get_transformed_points(raw_points, curves_transform)
        else:
            transformed_cv_positions = raw_points
        cv_positions = [(cv[0], cv[1], cv[2]) for cv in transformed_cv_positions]
        raw_cv_weights: Vt.DoubleArray | None = (
            weights[cv_offset : cv_offset + num_cvs] if weights else None
        )
        cv_weights = list(raw_cv_weights) if raw_cv_weights else None
        raw_curve_knots: Vt.DoubleArray = knots[knot_offset : knot_offset + num_knots]
        curve_knots = list(raw_curve_knots)[1:-1]
        form_string: str | None = forms[index] if forms else None
        form = NurbsCurveForm.from_usd_token(form_string) if form_string else NurbsCurveForm.OPEN
        curve_data = NurbsCurveData(degree, form, cv_positions, cv_weights, curve_knots)
        curve_name = f"{prim.GetName()}Shape{index if index > 0 else ''}"
        named_curves.append(NamedNurbsCurveData(curve_name, curve_data))
        cv_offset += num_cvs
        knot_offset += num_knots

    return ControlShapeData(named_curves)


def define_prim_from_scene_control_shapes(stage: Usd.Stage, path: Sdf.Path | str) -> Usd.Prim:
    root = define_prim(stage, path, "Scope")
    resolved_controls = _resolve_controls_ordered()
    controls_shape_data: dict[str, ControlShapeData] = {
        control: get_control_shape_data(control) for control in resolved_controls
    }
    for control, data in controls_shape_data.items():
        define_prim_from_control_shape_data(stage, root.GetPath().AppendChild(control), data)
    return root


def export_control_shapes_layer(
    filepath: Path, base_layer_paths: Iterable[Path] | None = None, *, force: bool = False
) -> bool:

    stage = create_export_stage(base_layer_paths)
    root = define_prim_from_scene_control_shapes(stage, "/control_shapes")
    to_export = stage.GetEditTarget().GetLayer()
    if stage.GetDefaultPrim() != root:
        to_export.defaultPrim = root.GetName()
    if to_export.empty:
        log.info(
            f"No control shape changes to export. No file written to {filepath}",
        )
        return False
    if not confirm_overwrite(filepath, force):
        return False
    to_export.Export(str(filepath), args={"format": "usda"})
    log.info(f"Control shape data exported to {filepath}")
    return True


def import_control_shape_layers(layer_paths: Path | Iterable[Path]) -> list[str]:
    stage = compose_layers(layer_paths)
    resolved_controls = set(_resolve_controls_ordered())
    control_shapes_prim = stage.GetPrimAtPath("/control_shapes")
    applied = []
    for prim in Usd.PrimRange(control_shapes_prim):
        if prim.IsA(UsdGeom.NurbsCurves):  # type: ignore
            control = prim.GetName()
            if control not in resolved_controls:
                continue
            control_data = control_shape_data_from_prim(prim)
            apply_control_shape_data(control, control_data)
            applied.append(control)
    log.info(f"Control shape data imported from {layer_paths}")
    return applied
