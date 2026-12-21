from maya import cmds
from maya.api.OpenMayaAnim import MFnAnimCurve
from pxr import Sdf, Usd

from yrig.maya_api.node.anim_curve import AnimCurveNode
from yrig.maya_api.utils import get_depend_node
from yrig.usd.author import create_attr_sparse, deactivate_missing_children, define_prim


def get_scene_driven_keys() -> list[str]:
    return cmds.ls(type=["animCurveUA", "animCurveUL", "animCurveUT", "animCurveUU"]) or []


def define_prim_from_driven_key(
    stage: Usd.Stage, path: Sdf.Path | str, driven_key: AnimCurveNode
) -> Usd.Prim:
    driven_key_prim = define_prim(stage, path, "AnimCurve")

    create_attr_sparse(
        driven_key_prim,
        "input",
        Sdf.ValueTypeNames.String,
        str(driven_key.input.get_input(skip_conversion_nodes=True) or ""),
    )

    create_attr_sparse(
        driven_key_prim,
        "output",
        Sdf.ValueTypeNames.StringArray,
        [str(out) for out in driven_key.output.get_outputs(skip_conversion_nodes=True)],
    )

    create_attr_sparse(
        driven_key_prim,
        "keyTime",
        Sdf.ValueTypeNames.DoubleArray,
        [attr.key_time.get() for attr in driven_key.key_time_value],
    )

    driven_key_mfn: MFnAnimCurve = MFnAnimCurve(get_depend_node(driven_key))
    create_attr_sparse(
        driven_key_prim,
        "keyValue",
        Sdf.ValueTypeNames.DoubleArray,
        [driven_key_mfn.value(i) for i in range(driven_key_mfn.numKeys)],
    )

    create_attr_sparse(
        driven_key_prim,
        "keyTanIn",
        Sdf.ValueTypeNames.Double2Array,
        [
            (x.get(), y.get())
            for x, y in zip(driven_key.key_tan_in_x, driven_key.key_tan_in_y, strict=True)
        ],
    )

    create_attr_sparse(
        driven_key_prim,
        "keyTanInType",
        Sdf.ValueTypeNames.TokenArray,
        [token.get().usd_token for token in driven_key.key_tan_in_type],
    )

    create_attr_sparse(
        driven_key_prim,
        "keyTanOut",
        Sdf.ValueTypeNames.Double2Array,
        [
            (x.get(), y.get())
            for x, y in zip(driven_key.key_tan_out_x, driven_key.key_tan_out_y, strict=True)
        ],
    )

    create_attr_sparse(
        driven_key_prim,
        "keyTanOutType",
        Sdf.ValueTypeNames.TokenArray,
        [token.get().usd_token for token in driven_key.key_tan_out_type],
    )

    create_attr_sparse(
        driven_key_prim,
        "keyTanLocked",
        Sdf.ValueTypeNames.BoolArray,
        [attr.get() for attr in driven_key.key_tan_locked],
    )

    create_attr_sparse(
        driven_key_prim,
        "keyWeightLocked",
        Sdf.ValueTypeNames.BoolArray,
        [attr.get() for attr in driven_key.key_weight_locked],
    )

    create_attr_sparse(
        driven_key_prim,
        "preInfinity",
        Sdf.ValueTypeNames.Token,
        driven_key.pre_infinity.get().usd_token,
    )

    create_attr_sparse(
        driven_key_prim,
        "postInfinity",
        Sdf.ValueTypeNames.Token,
        driven_key.post_infinity.get().usd_token,
    )

    create_attr_sparse(
        driven_key_prim,
        "weightedTangents",
        Sdf.ValueTypeNames.Bool,
        driven_key.weighted_tangents.get(),
    )

    return driven_key_prim


def define_prim_from_scene_driven_keys(stage: Usd.Stage, path: Sdf.Path | str) -> Usd.Prim:
    root = define_prim(stage, path, "Scope")
    parent_path = root.GetPath()
    driven_keys = get_scene_driven_keys()
    for driven_key in driven_keys:
        driven_key_node = AnimCurveNode.from_existing(driven_key)
        prim = define_prim_from_driven_key(
            stage, parent_path.AppendChild(driven_key), driven_key_node
        )
    deactivate_missing_children(root, driven_keys)
    return root
