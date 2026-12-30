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


def create_attr_sparse(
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
        if attr.IsCustom() != custom:
            attr.SetCustom(custom)
        if attr.GetVariability() != variability:
            attr.SetVariability(variability)
    set_attr_sparse(attr, value)


def set_attr_sparse(attr: Usd.Attribute, value: Any) -> None:  # noqa: ANN401
    # We get to let USD do all the logic to check if the value is actually different (within a tolerance)
    # and therefore whether or not it needs to be authored, thanks USD :)
    UsdUtils.SparseAttrValueWriter(attr, value)


def create_attr_group_sparse(
    prim: Usd.Prim,
    attrs: Iterable[tuple[str, Sdf.ValueTypeName, Any]],
    *,
    custom: bool = False,
    variability: Sdf.Variability = Sdf.VariabilityUniform,
) -> bool:
    """Create missing attributes, then author their defaults as a dependency group.

    Each entry contains an attribute name, type and value. Return whether the
    group defaults were authored.
    """
    pairs = []
    for name, type_name, value in attrs:
        attr = prim.GetAttribute(name)
        if not attr:
            attr = prim.CreateAttribute(name, type_name, custom, variability)
            if attr.IsCustom() != custom:
                attr.SetCustom(custom)
            if attr.GetVariability() != variability:
                attr.SetVariability(variability)
        pairs.append((attr, value))
    return set_attr_group_sparse(pairs)


def set_attr_group_sparse(attrs: Iterable[tuple[Usd.Attribute, Any]]) -> bool:
    """Author every default in a dependency group if any needs a sparse write.
    Use this when there are attributes that are tightly coupled and should always be authored together.
    Return whether the group was authored.
    """
    pairs = tuple(attrs)

    def authored_default(attr: Usd.Attribute) -> Any:  # noqa: ANN401
        target = attr.GetStage().GetEditTarget()
        spec = target.GetPropertySpecForScenePath(attr.GetPath())
        return spec.default if spec else None

    for index, (attr, value) in enumerate(pairs):
        before = authored_default(attr)
        set_attr_sparse(attr, value)
        if authored_default(attr) != before:
            for group_index, (group_attr, group_value) in enumerate(pairs):
                if group_index == index:
                    continue
                if not group_attr.Set(group_value):
                    raise RuntimeError(f"Could not set {group_attr.GetPath()}")
            return True
    return False


def set_display_name_sparse(
    object: Usd.Object, display_name: str, use_base_name: bool = True
) -> bool:
    existing_display_name = object.GetDisplayName()
    if use_base_name and isinstance(object, Usd.Property):
        existing_name: str = object.GetBaseName()
    else:
        existing_name = object.GetName()

    if existing_display_name == display_name:
        return False

    if not existing_display_name and existing_name == display_name:
        return False

    object.SetDisplayName(display_name)
    return True


def deactivate_missing_children(prim: Usd.Prim, names: Iterable[str]) -> None:
    wanted = set(names)
    removed = [child for child in prim.GetChildren() if child.GetName() not in wanted]
    for child in removed:
        child.SetActive(False)
