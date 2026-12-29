from collections.abc import Iterable, Sequence
from typing import ClassVar, Generic, Literal, TypeVar

import numpy as np
from maya import OpenMaya as om
from maya import cmds

from yrig.maya_api.numpy import (
    int_array_to_numpy,
    numpy_to_int_array,
    numpy_to_point_array,
    point_array_to_numpy,
)

from .core import Attribute

T = TypeVar("T")


class ValueArrayAttribute(Attribute[Sequence[T]], Generic[T]):
    """A Maya typed array attribute."""

    maya_type: ClassVar[str]

    def get(self) -> list[T]:
        return cmds.getAttr(self.attr_path) or []

    def set(self, value: Sequence[T]) -> None:
        cmds.setAttr(
            self.attr_path,
            list(value),  # type: ignore
            type=self.maya_type,
        )

    def get_om_plug(self) -> om.MPlug:
        selection = om.MSelectionList()
        selection.add(self.attr_path)
        plug = om.MPlug()
        selection.getPlug(0, plug)
        return plug


class DoubleArrayAttribute(ValueArrayAttribute[float]):
    maya_type = "doubleArray"


class Int32ArrayAttribute(ValueArrayAttribute[int]):
    maya_type = "Int32Array"


class UInt64ArrayAttribute(ValueArrayAttribute[int]):
    maya_type = "uInt32Array"


class PointArrayAttribute(ValueArrayAttribute[tuple[float, float, float]]):
    maya_type = "pointArray"

    def get_om_array(self) -> om.MPointArray:
        plug = self.get_om_plug()
        point_data = plug.asMObject()
        fn_points = om.MFnPointArrayData(point_data)
        return om.MPointArray(fn_points.array())

    def set_om_array(self, array: om.MPointArray) -> None:
        plug = self.get_om_plug()
        fn_data = om.MFnPointArrayData()
        point_data = fn_data.create(array)
        plug.setMObject(point_data)

    def get_numpy(self) -> np.ndarray[tuple[int, Literal[4]], np.dtype[np.float64]]:
        plug = self.get_om_plug()
        point_data = plug.asMObject()
        fn_points = om.MFnPointArrayData(point_data)
        points = fn_points.array()
        return point_array_to_numpy(points)

    def set_numpy(self, array: np.ndarray[tuple[int, Literal[4]], np.dtype[np.float64]]) -> None:
        maya_points = numpy_to_point_array(array)
        self.set_om_array(maya_points)


class ComponentListAttribute(ValueArrayAttribute[str]):
    maya_type = "componentList"

    def get_numpy(
        self,
    ) -> tuple[list[np.ndarray[tuple[int, Literal[1, 2, 3]], np.dtype[np.int32]]], list[int]]:
        plug = self.get_om_plug()
        component_data = plug.asMObject()
        fn_component_list = om.MFnComponentListData(component_data)
        component_arrays: list[np.ndarray[tuple[int, Literal[1, 2, 3]], np.dtype[np.int32]]] = []
        component_types: list[int] = []
        for i in range(fn_component_list.length()):
            component: om.MObject = fn_component_list[i]
            if component.hasFn(om.MFn.kSingleIndexedComponent):
                fn_component = om.MFnSingleIndexedComponent(component)
                indices = om.MIntArray()
                fn_component.getElements(indices)
                numpy_array = int_array_to_numpy(indices)[:, None]
            elif component.hasFn(om.MFn.kDoubleIndexedComponent):
                fn_component = om.MFnDoubleIndexedComponent(component)
                u_indices = om.MIntArray()
                v_indices = om.MIntArray()
                fn_component.getElements(u_indices, v_indices)
                u_numpy_array = int_array_to_numpy(u_indices)
                v_numpy_array = int_array_to_numpy(v_indices)
                numpy_array = np.empty((len(u_numpy_array), 2), dtype=np.int32)
                numpy_array[:, 0] = u_numpy_array
                numpy_array[:, 1] = v_numpy_array
            elif component.hasFn(om.MFn.kTripleIndexedComponent):
                fn_component = om.MFnTripleIndexedComponent(component)
                s_indices = om.MIntArray()
                t_indices = om.MIntArray()
                u_indices = om.MIntArray()
                fn_component.getElements(s_indices, t_indices, u_indices)
                s_numpy_array = int_array_to_numpy(s_indices)
                t_numpy_array = int_array_to_numpy(t_indices)
                u_numpy_array = int_array_to_numpy(u_indices)
                numpy_array = np.empty((len(s_numpy_array), 3), dtype=np.int32)
                numpy_array[:, 0] = s_numpy_array
                numpy_array[:, 1] = t_numpy_array
                numpy_array[:, 2] = u_numpy_array
            component_arrays.append(numpy_array)  # type: ignore
            component_types.append(component.apiType())
        return (component_arrays, component_types)

    def set_numpy(
        self,
        arrays: Iterable[np.ndarray[tuple[int, Literal[1, 2, 3]], np.dtype[np.integer]]],
        component_types: Iterable[int],
    ) -> None:
        plug = self.get_om_plug()
        fn_component_list = om.MFnComponentListData()
        component_data = fn_component_list.create()

        function_sets = {
            1: om.MFnSingleIndexedComponent,
            2: om.MFnDoubleIndexedComponent,
            3: om.MFnTripleIndexedComponent,
        }
        for array, component_type in zip(arrays, component_types, strict=True):
            if array.ndim != 2 or array.shape[1] not in function_sets:
                raise ValueError(f"Expected shape (N, 1), (N, 2), or (N, 3), got {array.shape}")
            fn_component = function_sets[array.shape[1]]()
            component = fn_component.create(component_type)
            # API 1.0 expects one MIntArray per index dimension.
            indices = [numpy_to_int_array(array[:, column]) for column in range(array.shape[1])]
            fn_component.addElements(*indices)
            fn_component_list.add(component)
        plug.setMObject(component_data)


class MatrixArrayAttribute(ValueArrayAttribute):
    maya_type = "matrixArray"
