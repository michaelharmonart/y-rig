from ctypes import memmove
from typing import Literal

import numpy as np
from maya import OpenMaya as om


def point_array_to_numpy(
    array: om.MPointArray,
) -> np.ndarray[tuple[int, Literal[4]], np.dtype[np.float64]]:
    count = array.length()
    result = np.empty((count, 4), dtype=np.float64)

    if count:
        util = om.MScriptUtil(om.MDoubleArray(count * 4, 0.0))
        ptr = util.asDouble4Ptr()
        array.get(ptr)
        memmove(result.ctypes.data, int(ptr), result.nbytes)

    return result


def numpy_to_point_array(
    array: np.ndarray[tuple[int, Literal[4]], np.dtype[np.floating]],
) -> om.MPointArray:
    data = np.ascontiguousarray(array, dtype=np.float64)
    if data.ndim != 2 or data.shape[1] != 4:
        raise ValueError(f"Expected point array with shape (N, 4), got {data.shape}")

    count = data.shape[0]
    if count:
        util = om.MScriptUtil(om.MDoubleArray(data.size, 0.0))
        ptr = util.asDouble4Ptr()
        memmove(int(ptr), data.ctypes.data, data.nbytes)
        maya_array = om.MPointArray(ptr, count)
    else:
        maya_array = om.MPointArray()

    return maya_array


def int_array_to_numpy(
    array: om.MIntArray,
) -> np.ndarray[tuple[int], np.dtype[np.int32]]:
    count = array.length()
    result = np.empty(count, dtype=np.int32)
    if count:
        util = om.MScriptUtil(om.MDoubleArray(count, 0.0))
        ptr = util.asIntPtr()
        array.get(ptr)
        memmove(result.ctypes.data, int(ptr), result.nbytes)
    return result


def numpy_to_int_array(
    array: np.ndarray[tuple[int], np.dtype[np.integer]],
) -> om.MIntArray:
    data = np.asarray(array, dtype=np.int32)
    if data.ndim != 1:
        raise ValueError(f"Expected flat array with shape (N,), got {data.shape}")
    data = np.ascontiguousarray(data)

    count = data.shape[0]
    if count:
        util = om.MScriptUtil(om.MDoubleArray(data.size, 0.0))
        ptr = util.asIntPtr()

        memmove(int(ptr), data.ctypes.data, data.nbytes)
        maya_array = om.MIntArray(ptr, count)
    else:
        maya_array = om.MIntArray()

    return maya_array
