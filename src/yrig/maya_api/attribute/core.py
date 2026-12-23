from __future__ import annotations

from collections.abc import Callable, Iterable, Iterator, Sequence
from ctypes import memmove
from enum import IntEnum
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Generic,
    Literal,
    Self,
    TypeAlias,
    TypeVar,
)

import numpy as np
from maya import OpenMaya as om
from maya import cmds
from maya.api.OpenMaya import MMatrix

if TYPE_CHECKING:
    from yrig.maya_api.node import Node

AttributeType = TypeVar("AttributeType", bound="Attribute")

EnumType = TypeVar("EnumType", bound=IntEnum)

# fmt: off
MatrixTuple: TypeAlias = tuple[
    float, float, float, float,
    float, float, float, float,
    float, float, float, float,
    float, float, float, float,
]
# fmt: on

T = TypeVar("T")


def _compact_kwargs(dict: dict[str, Any | None]) -> dict[str, Any]:
    return {key: value for key, value in dict.items() if value is not None}


class Attribute(Generic[T]):
    """Base class for all Maya attributes."""

    def __init__(self, attr_path: str) -> None:
        self.attr_path = attr_path

    def __str__(self) -> str:
        """Return the attribute path when used as a string."""
        return self.attr_path

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}('{self.attr_path}')"

    def get(self) -> T:
        """Get the value of this attribute."""
        return cmds.getAttr(self.attr_path)

    def set(self, value: T) -> None:
        """Set the value of this attribute."""
        cmds.setAttr(self.attr_path, value)  # type: ignore

    @property
    def value(self) -> T:
        """Get the value of this attribute."""
        return self.get()

    @value.setter
    def value(self, val: T) -> None:
        """Set the value of this attribute."""
        self.set(val)

    def is_settable(self) -> bool:
        """True if this attribute is settable."""
        return cmds.getAttr(self.attr_path, settable=True)

    def get_input(self, skip_conversion_nodes: bool = False) -> Attribute | None:
        """Return the source attribute connected to this attribute."""
        connections = cmds.listConnections(
            self.attr_path,
            source=True,
            destination=False,
            plugs=True,
            skipConversionNodes=skip_conversion_nodes,
        )
        return Attribute(connections[0]) if connections else None

    @property
    def input(self) -> Attribute | None:
        """The source attribute connected to this attribute."""

        return self.get_input()

    def get_outputs(self, skip_conversion_nodes: bool = False) -> list[Attribute]:
        """Return the destination attributes connected to this attribute."""
        connections = (
            cmds.listConnections(
                self.attr_path,
                source=False,
                destination=True,
                plugs=True,
                skipConversionNodes=skip_conversion_nodes,
            )
            or []
        )
        return [Attribute(connection) for connection in connections]

    @property
    def outputs(self) -> list[Attribute]:
        """The destination attributes connected to this attribute."""
        return self.get_outputs()

    def connect_from(self, source_attr: str | Attribute, force: bool = False) -> None:
        """Connect another attribute to this one."""
        source = str(source_attr)  # Works with both strings and Attribute objects
        cmds.connectAttr(source, self.attr_path, force=force)

    def disconnect_from(self, source_attr: str | Attribute) -> None:
        """Disconnect this attribute from another attribute."""
        cmds.disconnectAttr(str(source_attr), self.attr_path)

    def connect_to(self, dest_attr: str | Attribute, force: bool = False) -> None:
        """Connect this attribute to another one."""
        dest = str(dest_attr)
        cmds.connectAttr(self.attr_path, dest, force=force)

    def disconnect_to(self, dest_attr: str | Attribute) -> None:
        """Disconnect this attribute from another attribute."""
        cmds.disconnectAttr(self.attr_path, str(dest_attr))

    def disconnect_input(self) -> bool:
        input = self.get_input()
        if input is not None:
            self.disconnect_from(input)
            return True
        return False

    def disconnect_outputs(self) -> bool:
        outputs = self.get_outputs()
        for output in outputs:
            self.disconnect_to(output)
            return True
        return False

    def exists(self) -> bool:
        """Check if this attribute exists."""
        return cmds.objExists(self.attr_path)

    def set_locked(self, locked: bool) -> None:
        """Lock or unlock this attribute."""
        cmds.setAttr(self.attr_path, lock=locked)

    def set_keyable(self, keyable: bool) -> None:
        """Set this attribute as keyable or not."""
        cmds.setAttr(self.attr_path, keyable=keyable)

    def set_channel_box(self, enabled: bool) -> None:
        """Control whether this attribute is displayed in the channel box."""
        cmds.setAttr(self.attr_path, channelBox=enabled)

    def get_alias(self) -> str | None:
        return cmds.aliasAttr(self.attr_path, query=True) or None  # type: ignore

    def set_alias(self, alias: str) -> None:
        cmds.aliasAttr(alias, self.attr_path)

    def clear_alias(self) -> None:
        cmds.aliasAttr(self.attr_path, remove=True)


class ArrayAttribute(Attribute, Iterable[AttributeType], Generic[AttributeType]):
    """Base class for array-style Maya attributes supporting indexed access."""

    def __init__(
        self,
        attr_path: str,
        attribute_type: Callable[[str], AttributeType],
    ) -> None:
        super().__init__(attr_path)
        self.attribute_type = attribute_type

    def __getitem__(self, index: int) -> AttributeType:
        return self.attribute_type(f"{self.attr_path}[{index}]")

    def __len__(self) -> int:
        """Get the number of elements in this array."""
        return cmds.getAttr(self.attr_path, size=True)

    def get_indices(self) -> list[int]:
        """Get all existing indices in this array."""
        return cmds.getAttr(self.attr_path, multiIndices=True) or []

    def next_available_index(self) -> int:
        """Get the next available index in this array."""
        indices = self.get_indices()

        for index, existing_index in enumerate(indices):
            if index != existing_index:
                return index

        return len(indices)

    def __iter__(self) -> Iterator[AttributeType]:
        """Iterate over all existing, non-sparse elements in the array."""
        # This allows for loop iteration: for item in my_attr:
        for index in self.get_indices():
            yield self[index]

    def clear(self, break_connections: bool = True) -> None:
        """Remove all existing elements from this array."""
        for index in self.get_indices():
            cmds.removeMultiInstance(f"{self.attr_path}[{index}]", b=break_connections)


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


class DoubleArrayAttribute(ValueArrayAttribute[float]):
    maya_type = "doubleArray"


class Int32ArrayAttribute(ValueArrayAttribute[int]):
    maya_type = "Int32Array"


class UInt64ArrayAttribute(ValueArrayAttribute[int]):
    maya_type = "uInt32Array"


class PointArrayAttribute(ValueArrayAttribute[tuple[float, float, float]]):
    maya_type = "pointArray"

    def get_numpy(self) -> np.ndarray[tuple[Any, Literal[4]], np.dtype[np.float64]]:
        selection = om.MSelectionList()
        selection.add(self.attr_path)
        plug = om.MPlug()
        selection.getPlug(0, plug)

        point_data = plug.asMObject()
        fn_points = om.MFnPointArrayData(point_data)
        points = fn_points.array()
        count = points.length()
        result = np.empty((count, 4), dtype=np.float64)

        if count:
            util = om.MScriptUtil()
            util.createFromList([0.0] * (count * 4), count * 4)
            ptr = util.asDouble4Ptr()

            points.get(ptr)
            memmove(result.ctypes.data, int(ptr), result.nbytes)

        return result

    def set_numpy(self, array: np.ndarray[tuple[Any, Literal[4]], np.dtype[np.float64]]) -> None:
        data = np.ascontiguousarray(array, dtype=np.float64)
        if data.ndim != 2 or data.shape[1] != 4:
            raise ValueError(f"Expected point array with shape (N, 4), got {data.shape}")

        selection = om.MSelectionList()
        selection.add(self.attr_path)
        plug = om.MPlug()
        selection.getPlug(0, plug)

        count = data.shape[0]
        if count:
            util = om.MScriptUtil()
            util.createFromList([0.0] * data.size, data.size)
            ptr = util.asDouble4Ptr()

            memmove(int(ptr), data.ctypes.data, data.nbytes)
            maya_points = om.MPointArray(ptr, count)
        else:
            maya_points = om.MPointArray()

        fn_data = om.MFnPointArrayData()
        point_data = fn_data.create(maya_points)
        plug.setMObject(point_data)


class ComponentListAttribute(ValueArrayAttribute[str]):
    maya_type = "componentList"


class MatrixArrayAttribute(ValueArrayAttribute):
    maya_type = "matrixArray"


class BooleanAttribute(Attribute[bool]):
    """A Maya attribute of a bool type."""

    def get(self) -> bool:
        """Get the value of this attribute."""
        return bool(cmds.getAttr(self.attr_path))

    def set(self, value: bool) -> None:
        """Set the value of this attribute."""
        cmds.setAttr(self.attr_path, 1 if value else 0)  # type: ignore


class ColorAttribute(Attribute[tuple[float, float, float]]):
    """A Maya attribute of the type color (RGB)"""

    def __init__(self, attr_path: str):
        super().__init__(attr_path)

        self.r = ScalarAttribute(f"{attr_path}R")
        self.g = ScalarAttribute(f"{attr_path}G")
        self.b = ScalarAttribute(f"{attr_path}B")

    def get(self) -> tuple[float, float, float]:
        """Get the value of this attribute."""
        return_list = cmds.getAttr(self.attr_path)
        tuple = return_list[0]
        return tuple

    def set(self, value: tuple[float, float, float]) -> None:
        """Set the value of this attribute."""
        cmds.setAttr(self.attr_path, *value)  # type: ignore


class EnumAttribute(Attribute[EnumType], Generic[EnumType]):
    """A Maya attribute of the enum type."""

    def __init__(
        self,
        attr_path: str,
        enum_type: type[EnumType],
    ) -> None:
        super().__init__(attr_path)
        self.enum_type = enum_type

    def get(self) -> EnumType:
        return self.enum_type(int(cmds.getAttr(self.attr_path)))

    def set(self, value: EnumType | int) -> None:
        cmds.setAttr(self.attr_path, int(value))  # type: ignore


class MessageAttribute(Attribute):
    """A Maya message attribute."""

    def __init__(self, attr_path: str) -> None:
        super().__init__(attr_path)

    def connected_nodes(
        self,
        source: bool = True,
        destination: bool = False,
    ) -> list[str]:
        if not cmds.objExists(self.attr_path):
            return []
        return cmds.listConnections(self.attr_path, source=source, destination=destination) or []

    @property
    def source_node(self) -> str | None:
        source_nodes = self.connected_nodes(source=True, destination=False)
        source_node = source_nodes[0] if source_nodes else None
        return source_node

    @property
    def destination_nodes(self) -> list[str]:
        return self.connected_nodes(source=False, destination=True)


class NumericAttribute(Attribute[T]):
    """Base class for numeric Maya attributes (int/float-like values)."""


class ScalarAttribute(NumericAttribute[float]):
    """Single scalar Maya attribute."""

    def __init__(self, attr_path: str) -> None:
        super().__init__(attr_path)

    def set(self, value: float) -> None:
        cmds.setAttr(self.attr_path, value, clamp=True)  # type: ignore

    @classmethod
    def create(
        cls,
        node: Node | str,
        name: str,
        nice_name: str | None = None,
        short_name: str | None = None,
        default: float | None = None,
        keyable: bool = True,
        channel_box: bool = True,
        min: float | None = None,
        max: float | None = None,
        soft_min: float | None = None,
        soft_max: float | None = None,
    ) -> Self:
        node_name = str(node)
        kwargs = _compact_kwargs(
            {
                "longName": name,
                "niceName": nice_name,
                "shortName": short_name,
                "defaultValue": default,
                "keyable": keyable,
                "minValue": min,
                "maxValue": max,
                "softMinValue": soft_min,
                "softMaxValue": soft_max,
            }
        )
        cmds.addAttr(node_name, **kwargs)
        attribute = cls(f"{node_name}.{name}")
        if not keyable:
            attribute.set_channel_box(channel_box)
        return attribute


class FloatAttribute(ScalarAttribute):
    """Single scalar (float) Maya attribute."""


class DoubleAttribute(ScalarAttribute):
    """Single scalar (double) Maya attribute."""


class DoubleAngleAttribute(DoubleAttribute):
    """Single scalar (doubleAngle) Maya attribute."""


class DoubleLinearAttribute(ScalarAttribute):
    """Single scalar (doubleLinear) Maya attribute."""


class TimeAttribute(ScalarAttribute):
    """Single scalar (time) Maya attribute."""


class IntegerAttribute(NumericAttribute[int]):
    """Single integer Maya attribute."""

    def get(self) -> int:
        """Get the value of this attribute."""
        return int(cmds.getAttr(self.attr_path))

    def set(self, value: float) -> None:
        """Set the value of this attribute."""
        cmds.setAttr(self.attr_path, int(value))  # type: ignore


class LongAttribute(NumericAttribute[int]):
    """Single integer (long) Maya attribute."""


class StringAttribute(Attribute[str]):
    """Maya string attribute."""

    def get(self) -> str:
        """Get the value of this attribute."""
        return cmds.getAttr(self.attr_path)

    def set(self, value: str) -> None:
        """Set the value of this attribute."""
        cmds.setAttr(self.attr_path, value, type="string")


class MatrixAttribute(Attribute[MMatrix]):
    """A Maya attribute of the matrix type."""

    def get(self) -> MMatrix:
        """Get the value of this attribute."""
        return_list = cmds.getAttr(self.attr_path)
        matrix = MMatrix(return_list)
        return matrix

    def set(self, value: MatrixTuple | Sequence[float] | MMatrix) -> None:
        """Set the value of this attribute."""
        if isinstance(value, MMatrix):
            cmds.setAttr(self.attr_path, tuple(value), type="matrix")  # type: ignore
            return

        if len(value) != 16:
            raise ValueError(
                f"{value} is not a valid matrix input, it should be a Sequence of 16 floats or a MMatrix"
            )
        cmds.setAttr(self.attr_path, tuple(value), type="matrix")  # type: ignore


class GeometryAttribute(Attribute):
    """A Maya attribute of the geometry type."""


class NurbsCurveAttribute(GeometryAttribute):
    """A Maya attribute of the nurbsCurve type."""


class NurbsSurfaceAttribute(GeometryAttribute):
    """A Maya attribute of the nurbsSurface type."""


class Vector2Attribute(Attribute[tuple[float, float]]):
    """A Maya attribute of the type double2 (XY)"""

    def __init__(self, attr_path: str):
        super().__init__(attr_path)

        self.x = ScalarAttribute(f"{attr_path}X")
        self.y = ScalarAttribute(f"{attr_path}Y")

    def get(self) -> tuple[float, float]:
        """Get the value of this attribute."""
        return_list = cmds.getAttr(self.attr_path)
        tuple = return_list[0]
        return tuple

    def set(self, value: tuple[float, float]) -> None:
        """Set the value of this attribute."""
        cmds.setAttr(self.attr_path, *value)  # type: ignore


class Vector3Attribute(Attribute[tuple[float, float, float]]):
    """A Maya attribute with three values (XYZ)"""

    def __init__(self, attr_path: str) -> None:
        super().__init__(attr_path)

        self.x = ScalarAttribute(f"{attr_path}X")
        self.y = ScalarAttribute(f"{attr_path}Y")
        self.z = ScalarAttribute(f"{attr_path}Z")

    def get(self) -> tuple[float, float, float]:
        """Get the value of this attribute."""
        return_list = cmds.getAttr(self.attr_path)
        tuple = return_list[0]
        return tuple

    def set(self, value: tuple[float, float, float]) -> None:
        """Set the value of this attribute."""
        cmds.setAttr(self.attr_path, *value)  # type: ignore


class Vector4Attribute(Attribute[tuple[float, float, float, float]]):
    """A Maya attribute of the type double4 (XYZW)"""

    def __init__(self, attr_path: str) -> None:
        super().__init__(attr_path)

        self.x = ScalarAttribute(f"{attr_path}X")
        self.y = ScalarAttribute(f"{attr_path}Y")
        self.z = ScalarAttribute(f"{attr_path}Z")
        self.w = ScalarAttribute(f"{attr_path}W")


class QuatAttribute(Attribute[tuple[float, float, float, float]]):
    """A Maya attribute of the compound Quaternion type (XYZW)"""

    def __init__(self, attr_path: str) -> None:
        super().__init__(attr_path)

        self.x = DoubleAttribute(f"{attr_path}X")
        self.y = DoubleAttribute(f"{attr_path}Y")
        self.z = DoubleAttribute(f"{attr_path}Z")
        self.w = DoubleAttribute(f"{attr_path}W")


class Long3Attribute(Attribute[tuple[int, int, int]]):
    """A Maya attribute of the type long3 (123)"""

    def __init__(self, attr_path: str) -> None:
        super().__init__(attr_path)

        self.one = ScalarAttribute(f"{attr_path}1")
        self.two = ScalarAttribute(f"{attr_path}2")
        self.three = ScalarAttribute(f"{attr_path}3")

    def get(self) -> tuple[int, int, int]:
        """Get the value of this attribute."""
        return_list = cmds.getAttr(self.attr_path)
        tuple = return_list[0]
        return tuple

    def set(self, value: tuple[int, int, int]) -> None:
        """Set the value of this attribute."""
        cmds.setAttr(self.attr_path, *value)  # type: ignore


class EulerRotationAttribute(Attribute[tuple[float, float, float]]):
    """A Maya attribute of the type doubleAngle3 (XYZ)"""

    def __init__(self, attr_path: str) -> None:
        super().__init__(attr_path)

        self.x = DoubleAngleAttribute(f"{attr_path}X")
        self.y = DoubleAngleAttribute(f"{attr_path}Y")
        self.z = DoubleAngleAttribute(f"{attr_path}Z")

    def get(self) -> tuple[float, float, float]:
        """Get the value of this attribute."""
        return_list = cmds.getAttr(self.attr_path)
        tuple = return_list[0]
        return tuple

    def set(self, value: tuple[float, float, float]) -> None:
        """Set the value of this attribute."""
        cmds.setAttr(self.attr_path, *value)  # type: ignore


class FunctionAttribute(Attribute): ...


class GenericAttribute(Attribute): ...
