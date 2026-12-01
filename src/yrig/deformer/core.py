from __future__ import annotations

from ctypes import memmove
from typing import TYPE_CHECKING, Any

import numpy as np
from maya import OpenMaya as om
from maya import OpenMayaAnim as oma
from maya import cmds
from maya.api.OpenMaya import MDagPath, MFn, MPlug
from maya.api.OpenMayaAnim import MFnWeightGeometryFilter
from numpy.typing import ArrayLike, NDArray

from yrig.maya_api.attribute import Attribute
from yrig.maya_api.utils import get_depend_node, get_plug

if TYPE_CHECKING:
    from pxr import Vt


def previous_deformer_output(attr: Attribute | str) -> MPlug | None:
    chain = cmds.geometryAttrInfo(str(attr), outputPlugChain=True) or []
    for name in reversed(chain):
        plug = get_plug(name)
        node = plug.node()
        if node.hasFn(MFn.kGeometryFilt):
            return plug
    return None


def get_path_at_index(deformer: str, index: int) -> MDagPath:
    node = get_depend_node(deformer)
    mfn: MFnWeightGeometryFilter = MFnWeightGeometryFilter(node)
    path: MDagPath = mfn.getPathAtIndex(index)
    return path


def _resolve_geometry_filter_options(
    deformer: str, input: str | int
) -> tuple[oma.MFnWeightGeometryFilter, om.MDagPath, om.MObject, int, int]:
    selection = om.MSelectionList()
    try:
        selection.add(deformer)
        node = om.MObject()
    except RuntimeError as exc:
        raise RuntimeError(f"Couldn't resolve an MObject for {deformer}") from exc

    selection.getDependNode(0, node)
    fn = oma.MFnWeightGeometryFilter(node)
    path = om.MDagPath()
    if isinstance(input, int):
        if input < 0:
            raise ValueError("Geometry index must be nonnegative")
        index = input
    else:
        selection.add(input)
        selection.getDagPath(1, path)
        if path.node().hasFn(om.MFn.kTransform):
            path.extendToShape()
        shape = path.node()
        # Match either side of the deformer, preserving sparse logical indices.
        for connection in range(fn.numOutputConnections()):
            index = fn.indexForOutputConnection(connection)
            if shape == fn.outputShapeAtIndex(index) or shape == fn.inputShapeAtIndex(index):
                break
        else:
            raise ValueError(f"Geometry {input!r} is not connected to {deformer!r}")
    fn.getPathAtIndex(index, path)
    components = fn.getComponentAtIndex(index)
    if components.isNull():
        # Null means whole-object membership, but the weight API requires an
        # explicit component. Resolve all components from the input geometry.
        input_plug = fn.findPlug("input", False).elementByLogicalIndex(index)
        geometry_data = input_plug.child(fn.attribute("inputGeometry")).asMObject()
        components = om.MFnGeometryData(geometry_data).resolveComponentTagExpression("*")
    # Let Maya handle component types, membership and periodic CV overlap.
    count = om.MItGeometry(path, components).exactCount()
    return fn, path, components, index, count


def _float_buffer(count: int) -> tuple[om.MScriptUtil, Any]:
    util = om.MScriptUtil()
    util.createFromList([0.0] * count, count)
    return util, util.asFloatPtr()


def get_weights(deformer: str, input: str | int) -> NDArray[np.float32]:
    """Return an independent float32 array with one weight per deformed component.

    Run on Maya's main thread. Uses native bulk copies through an API 1.0
    transfer buffer, without Python iteration over weight values.
    input accepts a shape/transform name or a logical deformer input index.
    Weights follow Maya's component iteration order for the deformer membership,
    supporting meshes, curves, surfaces and lattices.
    """
    fn, _, components, index, count = _resolve_geometry_filter_options(deformer, input)
    weights = om.MFloatArray()
    fn.getWeights(index, components, weights)
    if weights.length() != count:
        raise RuntimeError("Weight count does not match the deformed component count")
    result = np.empty(count, dtype=np.float32)
    if count:
        _util, ptr = _float_buffer(count)  # Keep the pointer's owner alive.
        weights.get(ptr)
        memmove(result.ctypes.data, int(ptr), result.nbytes)
    return result


def set_weights(deformer: str, input: str | int, weights: ArrayLike | Vt.FloatArray) -> None:
    """Set one weight per deformed component using native bulk copies.

    Supply a one-dimensional array in the same component order as get_weights.
    Contiguous float32 input avoids conversion. These are deformer mask
    weights, not skin influence weights.

    input accepts a shape/transform name or a logical deformer input index.

    """
    fn, path, components, index, count = _resolve_geometry_filter_options(deformer, input)
    data = np.ascontiguousarray(weights, dtype=np.float32)
    if data.ndim != 1 or data.size != count:
        raise ValueError(f"Expected a one-dimensional array of {count} weights, got {data.shape}")
    if not count:
        return
    _util, ptr = _float_buffer(count)  # Keep the pointer's owner alive.
    memmove(int(ptr), data.ctypes.data, data.nbytes)
    weights_m_array = om.MFloatArray(ptr, count)
    fn.setWeight(path, index, components, weights_m_array)
