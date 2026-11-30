from pxr import Sdf


def define_attr(
    prim: Sdf.PrimSpec,
    name: str,
    type_name: Sdf.ValueTypeName,
    *,
    variablility: Sdf.Variability = Sdf.VariabilityUniform,
    custom: bool = False,
) -> Sdf.AttributeSpec:
    attr_spec = Sdf.AttributeSpec(prim, name, type_name, variablility, custom)
    return attr_spec
