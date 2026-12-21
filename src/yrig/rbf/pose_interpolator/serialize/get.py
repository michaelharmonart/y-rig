from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace

from pxr import Gf, Sdf, Tf, Usd, Vt

from yrig.maya_api.enum import PoseInterpolatorPoseControllerDataItemType
from yrig.maya_api.node import PoseInterpolatorManagerNode, PoseInterpolatorNode
from yrig.rbf.pose_interpolator.core import resolve_pose_interpolator_node
from yrig.transform import get_transform
from yrig.usd.author import (
    create_attr_sparse,
    deactivate_missing_children,
    define_prim,
    set_metadata,
)

from .data import (
    PoseInterpolatorControllerDataItem,
    PoseInterpolatorData,
    PoseInterpolatorDriverData,
    PoseInterpolatorPoseControllerData,
    PoseInterpolatorPoseData,
)

log = logging.getLogger(__name__)


def get_pose_interpolator_data(
    pose_interpolator: str | PoseInterpolatorNode,
) -> PoseInterpolatorData:
    node = resolve_pose_interpolator_node(pose_interpolator)
    enable_rotation = node.enable_rotation.get()
    enable_translation = node.enable_translation.get()

    drivers = []
    for index in node.driver.get_indices():
        driver = node.driver[index]
        controllers = {
            controller_index: str(driver.driver_controller[controller_index].get_input())
            for controller_index in driver.driver_controller.get_indices()
        }
        drivers.append(
            PoseInterpolatorDriverData(
                matrix=str(driver.driver_matrix.get_input()),
                orient=driver.driver_orient.get(),
                rotate_axis=driver.driver_rotate_axis.get(),
                twist_axis=driver.driver_twist_axis.get(),
                rotate_order=driver.driver_rotate_order.get(),
                euler_twist=driver.driver_euler_twist.get(),
                controllers=controllers,
            )
        )

    poses = []
    for index in node.pose.get_indices():
        pose = node.pose[index]

        controller_data = {}
        for controller_index in pose.pose_controller_data.get_indices():
            controller = pose.pose_controller_data[controller_index]

            items = {}
            for item_index in controller.pose_controller_data_item.get_indices():
                item = controller.pose_controller_data_item[item_index]
                items[item_index] = PoseInterpolatorControllerDataItem(
                    name=item.pose_controller_data_item_name.get(),
                    type=item.pose_controller_data_item_type.get(),
                    value=item.pose_controller_data_item_value.get(),
                )

            controller_data[controller_index] = PoseInterpolatorPoseControllerData(
                items=items,
            )

        rotations: list[tuple[float, float, float, float]] = (  # type: ignore
            [tuple(pose.pose_rotation[index].get()) for index in pose.pose_rotation.get_indices()]
            if enable_rotation
            else None
        )

        translations: list[tuple[float, float, float]] = (  # type: ignore
            [
                tuple(pose.pose_translation[index].get())
                for index in pose.pose_translation.get_indices()
            ]
            if enable_translation
            else None
        )

        poses.append(
            PoseInterpolatorPoseData(
                name=pose.pose_name.get(),
                rotations=rotations,
                translations=translations,
                independent=pose.is_independent.get(),
                rotation_falloff=pose.pose_rotation_falloff.get(),
                translation_falloff=pose.pose_translation_falloff.get(),
                pose_type=pose.pose_type.get(),
                gaussian_falloff=pose.pose_falloff.get(),
                is_enabled=pose.is_enabled.get(),
                controller_data=controller_data,
            )
        )

    outputs = [[str(attr) for attr in output.get_outputs()] for output in node.output]
    return PoseInterpolatorData(
        name=node.name,
        allow_negative_weights=node.allow_negative_weights.get(),
        enable_rotation=enable_rotation,
        enable_translation=enable_translation,
        interpolation=node.interpolation.get(),
        output_smoothing=node.output_smoothing.get(),
        regularization=node.regularization.get(),
        drivers=drivers,
        poses=poses,
        outputs=outputs,
    )


@dataclass(eq=False)
class PoseInterpolatorDirectory:
    name: str
    children: list[PoseInterpolatorDirectory | PoseInterpolatorNode]


def _read_pose_interpolator_directory(
    manager: PoseInterpolatorManagerNode, index: int = 0
) -> PoseInterpolatorDirectory:
    directory = manager.pose_interpolator_directory[index]
    children: list[PoseInterpolatorDirectory | PoseInterpolatorNode] = []
    for child_index in directory.child_indices.get():
        if child_index < 0:
            children.append(_read_pose_interpolator_directory(manager, -child_index))
        else:
            parent = manager.pose_interpolator_parent[child_index]
            source = parent.get_input()
            if source is None:
                raise RuntimeError(f"No pose interpolator connected to {parent}")
            children.append(resolve_pose_interpolator_node(str(source).split(".", 1)[0]))
    return PoseInterpolatorDirectory(directory.directory_name.get(), children)


def _walk_pose_interpolator_directories(
    directory: PoseInterpolatorDirectory, path: str = ""
) -> Iterator[tuple[str, PoseInterpolatorDirectory]]:
    yield path, directory
    for child in directory.children:
        if isinstance(child, PoseInterpolatorDirectory):
            child_path = f"{path}/{child.name}" if path else child.name
            yield from _walk_pose_interpolator_directories(child, child_path)


def _filter_pose_interpolator_directory(
    directory: PoseInterpolatorDirectory,
    selected_directories: set[PoseInterpolatorDirectory],
    selected_interpolators: set[str],
) -> PoseInterpolatorDirectory | None:
    if directory in selected_directories:
        return directory

    children: list[PoseInterpolatorDirectory | PoseInterpolatorNode] = []
    for child in directory.children:
        if isinstance(child, PoseInterpolatorDirectory):
            branch = _filter_pose_interpolator_directory(
                child, selected_directories, selected_interpolators
            )
            if branch is not None:
                children.append(branch)
        elif child.name in selected_interpolators:
            children.append(child)
    return replace(directory, children=children) if children else None


def collect_pose_interpolator_directory(
    manager: PoseInterpolatorManagerNode,
    *,
    directories: Iterable[str] | None = None,
    pose_interpolators: Iterable[str] | None = None,
) -> PoseInterpolatorDirectory:
    """Collect selected subtrees and their ancestors.

    Directories accept unique names or root-relative paths. Interpolators accept
    shape or transform names. Omit both filters for everything.
    """
    root = _read_pose_interpolator_directory(manager)
    if directories is None and pose_interpolators is None:
        return root

    directory_entries = list(_walk_pose_interpolator_directories(root))
    selected_directories: set[PoseInterpolatorDirectory] = set()
    for name in directories or ():
        matches = [
            directory
            for path, directory in directory_entries
            if name.strip("/") in {path, directory.name}
        ]
        if not matches:
            raise ValueError(f"Directory not found: {name!r}")
        if len(matches) > 1:
            raise ValueError(f"Ambiguous directory {name!r}; use a root-relative path.")
        selected_directories.add(matches[0])

    selected_interpolators = {
        resolve_pose_interpolator_node(name).name for name in pose_interpolators or ()
    }
    available_interpolators = {
        child.name
        for _, directory in directory_entries
        for child in directory.children
        if isinstance(child, PoseInterpolatorNode)
    }
    if missing := selected_interpolators - available_interpolators:
        raise ValueError(f"Interpolators not found in manager: {', '.join(sorted(missing))}")

    filtered = _filter_pose_interpolator_directory(
        root, selected_directories, selected_interpolators
    )
    return filtered if filtered is not None else replace(root, children=[])


def _define_pose_interpolator_directory_prim(
    stage: Usd.Stage, path: Sdf.Path, name: str
) -> Usd.Prim:
    prim = define_prim(stage, path, "Scope")
    if path.name != name:
        set_metadata(prim, "displayName", name)
    return prim


def _define_pose_interpolator_directory_tree(
    stage: Usd.Stage, path: Sdf.Path, directory: PoseInterpolatorDirectory
) -> Usd.Prim:
    prim = _define_pose_interpolator_directory_prim(stage, path, directory.name)
    names = [
        child.name
        if isinstance(child, PoseInterpolatorDirectory)
        else _get_pose_interpolator_export_name(child)
        for child in directory.children
    ]
    prim_names = [Tf.MakeValidIdentifier(name.rsplit("|", 1)[-1]) for name in names]
    if len(prim_names) != len(set(prim_names)):
        raise ValueError(f"Children of {path} have conflicting USD prim names.")
    for prim_name, child in zip(prim_names, directory.children, strict=True):
        child_path = path.AppendChild(prim_name)
        if isinstance(child, PoseInterpolatorDirectory):
            _define_pose_interpolator_directory_tree(stage, child_path, child)
        else:
            define_prim_from_pose_interpolator(stage, child_path, child)
    deactivate_missing_children(prim, prim_names)
    return prim


def _get_pose_interpolator_export_name(pose_interpolator: PoseInterpolatorNode) -> str:
    transform = get_transform(pose_interpolator.name)
    return transform if transform is not None else pose_interpolator.name


def define_prim_from_pose_interpolator_directory(
    stage: Usd.Stage,
    path: Sdf.Path | str,
    *,
    directories: Iterable[str] | None = None,
    pose_interpolators: Iterable[str] | None = None,
) -> Usd.Prim:
    """Write all or selected manager contents, retaining ancestor directories."""
    manager = PoseInterpolatorManagerNode.from_existing("poseInterpolatorManager")
    directory = collect_pose_interpolator_directory(
        manager, directories=directories, pose_interpolators=pose_interpolators
    )
    path = Sdf.Path(path)
    return _define_pose_interpolator_directory_tree(stage, path, replace(directory, name=path.name))


def define_prim_from_pose_interpolator(
    stage: Usd.Stage, path: Sdf.Path | str, pose_interpolator: PoseInterpolatorNode
) -> Usd.Prim:
    pose_interpolator_prim = define_prim(stage, path, "PoseInterpolator")

    create_attr_sparse(
        pose_interpolator_prim,
        "allowNegativeWeights",
        Sdf.ValueTypeNames.Bool,
        pose_interpolator.allow_negative_weights.get(),
    )
    create_attr_sparse(
        pose_interpolator_prim,
        "enableRotation",
        Sdf.ValueTypeNames.Bool,
        pose_interpolator.enable_rotation.get(),
    )
    create_attr_sparse(
        pose_interpolator_prim,
        "enableTranslation",
        Sdf.ValueTypeNames.Bool,
        pose_interpolator.enable_translation.get(),
    )

    create_attr_sparse(
        pose_interpolator_prim,
        "interpolation",
        Sdf.ValueTypeNames.Token,
        pose_interpolator.interpolation.get().usd_token,
    )
    create_attr_sparse(
        pose_interpolator_prim,
        "outputSmoothing",
        Sdf.ValueTypeNames.Float,
        pose_interpolator.output_smoothing.get(),
    )
    create_attr_sparse(
        pose_interpolator_prim,
        "regularization",
        Sdf.ValueTypeNames.Double,
        pose_interpolator.regularization.get(),
    )

    drivers = []
    driver_euler_twists = []
    driver_twist_axes = []
    controller_indices = []
    controllers = []
    for driver_index in pose_interpolator.driver.get_indices():
        driver_attr = pose_interpolator.driver[driver_index]
        driver_matrix_input = driver_attr.driver_matrix.get_input()
        if driver_matrix_input is None:
            continue
        drivers.append(str(driver_matrix_input))
        driver_euler_twists.append(driver_attr.driver_euler_twist.get())
        driver_twist_axes.append(driver_attr.driver_twist_axis.get().usd_token)

        for controller_index in driver_attr.driver_controller.get_indices():
            controller_attr = driver_attr.driver_controller[controller_index]
            controller_input = controller_attr.get_input()
            if controller_input is None:
                log.warning(
                    f"The controller attribute {controller_attr} had no input and is being skipped. "
                    "This may result in incorrect poseInterpolator data!"
                )
                continue
            controller_indices.append((driver_index, controller_index))
            controllers.append(str(controller_input))

    create_attr_sparse(pose_interpolator_prim, "drivers", Sdf.ValueTypeNames.StringArray, drivers)
    create_attr_sparse(
        pose_interpolator_prim,
        "driverEulerTwists",
        Sdf.ValueTypeNames.BoolArray,
        driver_euler_twists,
    )
    create_attr_sparse(
        pose_interpolator_prim, "driverTwistAxes", Sdf.ValueTypeNames.TokenArray, driver_twist_axes
    )

    if controller_indices:
        create_attr_sparse(
            pose_interpolator_prim,
            "driverControllerIndices",
            Sdf.ValueTypeNames.Int2Array,
            controller_indices,
        )
        create_attr_sparse(
            pose_interpolator_prim, "driverControllers", Sdf.ValueTypeNames.StringArray, controllers
        )

    pose_names = [pose.pose_name.get() for pose in pose_interpolator.pose]
    normalized_pose_names = [Tf.MakeValidIdentifier(pose_name) for pose_name in pose_names]
    if len(normalized_pose_names) != len(set(normalized_pose_names)):
        raise RuntimeError("Pose names must be unique when converted to prim names.")
    pose_paths = [Sdf.Path(path).AppendChild(pose_name) for pose_name in normalized_pose_names]
    for pose_index, pose_path in zip(pose_interpolator.pose.get_indices(), pose_paths, strict=True):
        define_prim_from_pose_interpolator_pose(stage, pose_path, pose_interpolator, pose_index)
    deactivate_missing_children(pose_interpolator_prim, [path.name for path in pose_paths])
    return pose_interpolator_prim


def define_prim_from_pose_interpolator_pose(
    stage: Usd.Stage,
    path: Sdf.Path,
    pose_interpolator: PoseInterpolatorNode,
    pose_index: int,
) -> Usd.Prim:
    pose_prim = define_prim(stage, path, "PoseInterpolatorPose")

    pose_attr = pose_interpolator.pose[pose_index]

    name = pose_attr.pose_name.get()
    if Sdf.Path(path).name != name:
        set_metadata(pose_prim, "displayName", name)

    create_attr_sparse(pose_prim, "isEnabled", Sdf.ValueTypeNames.Bool, pose_attr.is_enabled.get())
    create_attr_sparse(
        pose_prim, "isIndependent", Sdf.ValueTypeNames.Bool, pose_attr.is_independent.get()
    )
    create_attr_sparse(
        pose_prim, "poseType", Sdf.ValueTypeNames.Token, pose_attr.pose_type.get().usd_token
    )
    create_attr_sparse(
        pose_prim, "gaussianFalloff", Sdf.ValueTypeNames.Float, pose_attr.pose_falloff.get()
    )

    if pose_interpolator.enable_rotation.get():
        create_attr_sparse(
            pose_prim,
            "poseRotationFalloff",
            Sdf.ValueTypeNames.Float,
            pose_attr.pose_rotation_falloff.get(),
        )

        pose_rotations = Vt.QuatdArray(
            [
                Gf.Quatd(q[3], q[0], q[1], q[2])
                for pose_rotation in pose_attr.pose_rotation
                for q in (pose_rotation.get(),)
            ]
        )
        create_attr_sparse(
            pose_prim, "poseRotations", Sdf.ValueTypeNames.QuatdArray, pose_rotations
        )
    if pose_interpolator.enable_translation.get():
        create_attr_sparse(
            pose_prim,
            "poseTranslationFalloff",
            Sdf.ValueTypeNames.Float,
            pose_attr.pose_translation_falloff.get(),
        )

        pose_translations = Vt.Vec3dArray(
            [
                Gf.Vec3d(v[0], v[1], v[2])
                for pose_translation in pose_attr.pose_translation
                for v in (pose_translation.get(),)
            ]
        )
        create_attr_sparse(
            pose_prim, "poseTranslations", Sdf.ValueTypeNames.Point3dArray, pose_translations
        )

    controller_indices = []
    controller_names = []
    controller_types = []
    controller_values = []
    for driver_index in pose_attr.pose_controller_data.get_indices():
        controller_data_attr = pose_attr.pose_controller_data[driver_index]
        for controller_index in controller_data_attr.pose_controller_data_item.get_indices():
            controller_item_attr = controller_data_attr.pose_controller_data_item[controller_index]
            controller_type_enum = controller_item_attr.pose_controller_data_item_type.get()
            if controller_type_enum in {
                PoseInterpolatorPoseControllerDataItemType.MOBJECT,
                PoseInterpolatorPoseControllerDataItemType.STRING,
            }:
                raise RuntimeError("String and mObject typed controllers are not supported.")
            controller_type = controller_type_enum.usd_token
            controller_value = controller_item_attr.pose_controller_data_item_value.get()
            controller_indices.append((driver_index, controller_index))
            controller_names.append(controller_item_attr.pose_controller_data_item_name.get())
            controller_types.append(controller_type)
            controller_values.append(float(controller_value))

    if controller_indices:
        create_attr_sparse(
            pose_prim, "controllerIndices", Sdf.ValueTypeNames.Int2Array, controller_indices
        )
        create_attr_sparse(
            pose_prim, "controllerNames", Sdf.ValueTypeNames.StringArray, controller_names
        )
        create_attr_sparse(
            pose_prim, "controllerTypes", Sdf.ValueTypeNames.TokenArray, controller_types
        )
        create_attr_sparse(
            pose_prim, "controllerValues", Sdf.ValueTypeNames.DoubleArray, controller_values
        )

    pose_output = pose_interpolator.output[pose_index]
    outputs = pose_output.get_outputs()
    create_attr_sparse(
        pose_prim, "outputs", Sdf.ValueTypeNames.StringArray, [str(out) for out in outputs]
    )
    return pose_prim
