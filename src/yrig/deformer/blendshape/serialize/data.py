from __future__ import annotations

from dataclasses import dataclass

from yrig.maya_api.enum import BlendShapePostDeformationOrder


@dataclass
class BlendShapeTargetGroupData:
    name: str | None
    mode: BlendShapePostDeformationOrder
    items: dict[int, BlendShapeTargetItemData]


@dataclass
class BlendShapeTargetItemData:
    components: list[int | tuple[int, int]]
    points: list[tuple[float, float, float]]
