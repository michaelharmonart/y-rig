"""Compare composed values before authoring into the current edit target."""

from collections.abc import Iterable
from typing import Any

from pxr import Sdf, Usd, UsdUtils


def define_prim(stage: Usd.Stage, path: Sdf.Path | str, type_name: str) -> Usd.Prim:
    prim = stage.GetPrimAtPath(path)
    if not prim:
        return stage.DefinePrim(path, type_name)
    if not prim.IsActive():
        prim.SetActive(True)
    if not prim.IsDefined():
        return stage.DefinePrim(path, type_name)
    if prim.GetTypeName() != type_name:
        prim.SetTypeName(type_name)
    return prim


def set_attr(
    prim: Usd.Prim,
    name: str,
    type_name: Sdf.ValueTypeName,
    value: Any,  # noqa: ANN401
    *,
    custom: bool = False,
    variability: Sdf.Variability = Sdf.VariabilityUniform,
) -> None:
    attr = prim.GetAttribute(name)
    if not attr:
        attr = prim.CreateAttribute(name, type_name, custom, variability)
    else:
        if attr.GetTypeName() != type_name:
            raise ValueError(f"Incompatible attribute type at {attr.GetPath()}: {type_name}")
        if attr.IsCustom() != custom:
            attr.SetCustom(custom)
        if attr.GetVariability() != variability:
            attr.SetVariability(variability)
    # Recreating the SparseValueWriter cache for each attr write is kinda gross,
    # but it works and means we don't have to handle calculating if the attr has changed (with tolerance)
    UsdUtils.SparseValueWriter().SetAttribute(attr, value)


def set_metadata(prim: Usd.Prim, key: str, value: Any) -> None:  # noqa: ANN401
    if prim.GetMetadata(key) != value:
        prim.SetMetadata(key, value)


def deactivate_missing_children(prim: Usd.Prim, names: Iterable[str]) -> None:
    wanted = set(names)
    removed = [child for child in prim.GetChildren() if child.GetName() not in wanted]
    for child in removed:
        child.SetActive(False)
