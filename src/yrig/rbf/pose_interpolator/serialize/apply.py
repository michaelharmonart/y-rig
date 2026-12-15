import logging
import math
from collections.abc import Iterable
from enum import StrEnum

from maya import cmds
from pxr import Gf, Usd, Vt

from yrig.maya_api.attribute import Attribute
from yrig.maya_api.enum import (
    PoseInterpolatorInterpolation,
    PoseInterpolatorPoseControllerDataItemType,
    PoseInterpolatorPoseType,
    UnsignedAxis,
)
from yrig.maya_api.node import PoseInterpolatorManagerNode, PoseInterpolatorNode
from yrig.name import get_short_name
from yrig.rbf.pose_interpolator.core import (
    create_pose_interpolator,
    resolve_pose_interpolator_node,
    resolve_pose_interpolator_shape,
)
from yrig.rbf.pose_interpolator.serialize.directory import (
    filter_pose_interpolator_directory_data,
    find_child_directory_index,
    get_directory_indices,
)
from yrig.transform import create_transform, get_transform

from .data import (
    PoseInterpolatorData,
    PoseInterpolatorDirectoryData,
)

log = logging.getLogger(__name__)


class ExistingPolicy(StrEnum):
    UPDATE = "update"
    SKIP = "skip"
    DUPLICATE = "duplicate"


IDENTITY_ROTATION = (0.0, 0.0, 0.0, 1.0)
IDENTITY_TRANSLATION = (0.0, 0.0, 0.0)


def _apply_attribute(
    attribute: Attribute,
    source: Attribute | str,
    value: object,
) -> None:
    """Connect an attribute when possible, otherwise set its value."""
    try:
        attribute.connect_from(source)
    except Exception:
        attribute.set(value)


def apply_pose_interpolator_data(
    pose_interpolator: str | PoseInterpolatorNode,
    data: PoseInterpolatorData,
) -> None:
    node = resolve_pose_interpolator_node(pose_interpolator)

    node.allow_negative_weights.set(data.allow_negative_weights)
    node.enable_rotation.set(data.enable_rotation)
    node.enable_translation.set(data.enable_translation)
    node.interpolation.set(data.interpolation)
    node.output_smoothing.set(data.output_smoothing)
    node.regularization.set(data.regularization)

    num_drivers = len(data.drivers)

    node.driver.clear()
    for index, driver_data in enumerate(data.drivers):
        driver = node.driver[index]

        driver_node = driver_data.matrix.split(".", 1)[0]
        try:
            driver.driver_matrix.connect_from(driver_data.matrix)
        except Exception:
            log.warning(
                "Couldn't connect %s to from the source attribute specified in the data: %s",
                driver.driver_matrix,
                driver_data.matrix,
            )
        _apply_attribute(driver.driver_orient, f"{driver_node}.jointOrient", driver_data.orient)
        _apply_attribute(
            driver.driver_rotate_axis, f"{driver_node}.rotateAxis", driver_data.rotate_axis
        )
        driver.driver_twist_axis.set(driver_data.twist_axis)
        _apply_attribute(
            driver.driver_rotate_order, f"{driver_node}.rotateOrder", driver_data.rotate_order
        )
        driver.driver_euler_twist.set(driver_data.euler_twist)

        for controller_index, value in driver_data.controllers.items():
            driver_controller = driver.driver_controller[controller_index]
            try:
                driver_controller.connect_from(value)
            except Exception:
                log.warning(
                    "Couldn't connect %s from the source attribute specified in the data: %s",
                    driver_controller,
                    value,
                )

    node.pose.clear()
    for index, pose_data in enumerate(data.poses):
        pose = node.pose[index]
        pose.pose_name.set(pose_data.name)
        if pose_data.rotations:
            for index, rotation in enumerate(pose_data.rotations):
                pose.pose_rotation[index].set(rotation)
        else:
            for index in range(num_drivers):
                pose.pose_rotation[index].set((0, 0, 0, 1))
        if pose_data.translations:
            for index, translation in enumerate(pose_data.translations):
                pose.pose_translation[index].set(translation)
        else:
            for index in range(num_drivers):
                pose.pose_translation[index].set((0, 0, 0))
        pose.is_independent.set(pose_data.independent)
        pose.pose_rotation_falloff.set(pose_data.rotation_falloff)
        if not math.isclose(pose_data.translation_falloff, 0):
            pose.pose_translation_falloff.set(pose_data.translation_falloff)
        pose.pose_type.set(pose_data.pose_type)
        pose.pose_falloff.set(pose_data.gaussian_falloff)
        pose.is_enabled.set(pose_data.is_enabled)

        for controller_index, controller_data in pose_data.controller_data.items():
            controller = pose.pose_controller_data[controller_index]

            for item_index, item_data in controller_data.items.items():
                item = controller.pose_controller_data_item[item_index]
                item.pose_controller_data_item_name.set(item_data.name)
                item.pose_controller_data_item_type.set(item_data.type)
                item.pose_controller_data_item_value.set(item_data.value)

    for index, output in enumerate(data.outputs):
        output_attr = node.output[index]
        desired_connections = set(output)
        current_connections = {str(attr) for attr in output_attr.get_outputs()}
        for destination in current_connections - desired_connections:
            output_attr.disconnect_to(destination)

        for destination in desired_connections - current_connections:
            try:
                output_attr.connect_to(destination)
            except Exception:
                log.warning(
                    "Couldn't connect %s to the destination specified in the data: %s",
                    output_attr,
                    destination,
                )


def add_pose_interpolator(
    manager: PoseInterpolatorManagerNode,
    data: PoseInterpolatorData,
    parent: str | None = None,
    parent_directory_index: int = 0,
) -> tuple[str, PoseInterpolatorNode]:
    """Add poseInterpolator to manager and apply data. Returns the transform and shape node of the created poseInterpolator."""
    pose_interpolator_transform, pose_interpolator = create_pose_interpolator(
        manager, data.name.removesuffix("Shape"), data.name, parent, parent_directory_index
    )
    apply_pose_interpolator_data(pose_interpolator, data)
    return pose_interpolator_transform, pose_interpolator


def find_child_pose_interpolator(
    manager: PoseInterpolatorManagerNode,
    parent_directory_index: int,
    name: str,
) -> PoseInterpolatorNode | None:
    """Return the poseInterpolator called ``name`` directly inside the directory, or None."""
    child_indices = manager.pose_interpolator_directory[parent_directory_index].child_indices.get()
    for child_index in child_indices:
        if child_index < 0:  # negative entries are directories
            continue
        parent_attr = manager.pose_interpolator_parent[child_index]
        source_attr = parent_attr.get_input()
        if source_attr is None:
            raise RuntimeError(f"Couldn't find a poseInterpolator connected to {source_attr}")
        source_node = str(source_attr).split(".", 1)[0]
        pose_interpolator_shape = resolve_pose_interpolator_shape(source_node)
        pose_interpolator_transform = get_transform(pose_interpolator_shape)
        if name in {
            get_short_name(pose_interpolator_shape),
            get_short_name(pose_interpolator_transform),
        }:
            source_node = str(source_attr).split(".", 1)[0]
            resolve_pose_interpolator_shape(source_node)
            return PoseInterpolatorNode.from_existing(source_node)
    return None


def merge_pose_interpolator(
    manager: PoseInterpolatorManagerNode,
    data: PoseInterpolatorData,
    parent: str | None,
    parent_directory_index: int,
    existing_policy: ExistingPolicy = ExistingPolicy.UPDATE,
) -> tuple[str, PoseInterpolatorNode] | None:
    """
    Add the poseInterpolator, or reuse an existing one with the same name in the directory.
    Returns None if it already exists and the policy is "skip".
    """
    if existing_policy != "duplicate":
        existing = find_child_pose_interpolator(manager, parent_directory_index, data.name)
        if existing is not None:
            if existing_policy == "skip":
                return None
            apply_pose_interpolator_data(existing, data)
            transform = get_transform(str(existing))
            if parent is not None:
                current_parent = cmds.listRelatives(transform, parent=True, fullPath=True)
                if not current_parent or current_parent[0] != cmds.ls(parent, long=True)[0]:
                    transform = cmds.parent(transform, parent)[0]
            return transform, existing

    return add_pose_interpolator(manager, data, parent, parent_directory_index)


def add_pose_interpolator_directory(
    manager: PoseInterpolatorManagerNode,
    name: str,
    parent_directory_index: int,
) -> int:
    """Add poseInterpolator directory to manager and apply data. Returns the index at which the poseInterpolator directory was added."""
    directory_index = manager.pose_interpolator_directory.next_available_index()
    directory = manager.pose_interpolator_directory[directory_index]

    directory.directory_name.set(name)
    directory.parent_index.set(parent_directory_index)
    parent_directory_child_indices = manager.pose_interpolator_directory[
        parent_directory_index
    ].child_indices.get()

    new_child_indices = [*parent_directory_child_indices, -directory_index]
    manager.pose_interpolator_directory[parent_directory_index].child_indices.set(new_child_indices)
    return directory_index


def _get_or_create_folder(name: str, parent: str | None) -> str:
    named = f"{name}_rbf"
    path = f"{parent}|{named}" if parent else f"|{named}"
    if cmds.objExists(path):
        return cmds.ls(path, long=True)[0]
    return create_transform(named, parent=parent)


def _import_directory(
    manager: PoseInterpolatorManagerNode,
    data: PoseInterpolatorDirectoryData,
    parent_directory_index: int,
    parent: str | None,
    create_folders: bool = False,
    merge_directories: bool = True,
    existing_policy: ExistingPolicy = ExistingPolicy.UPDATE,
) -> list[tuple[str, PoseInterpolatorNode]]:
    """Create a directory (and everything below it) under parent_directory_index."""
    directory_index = None
    if merge_directories:
        directory_index = find_child_directory_index(manager, parent_directory_index, data.name)
    if directory_index is None:
        directory_index = add_pose_interpolator_directory(
            manager, data.name, parent_directory_index
        )

    if create_folders:
        child_parent = (
            _get_or_create_folder(data.name, parent)
            if merge_directories
            else create_transform(data.name, parent=parent)
        )
    else:
        child_parent = parent

    return _import_directory_contents(
        manager,
        data,
        directory_index,
        parent=child_parent,
        existing_policy=existing_policy,
        create_folders=create_folders,
    )


def _import_directory_contents(
    manager: PoseInterpolatorManagerNode,
    data: PoseInterpolatorDirectoryData,
    parent_directory_index: int,
    parent: str | None,
    create_folders: bool = False,
    merge_directories: bool = True,
    existing_policy: ExistingPolicy = ExistingPolicy.UPDATE,
) -> list[tuple[str, PoseInterpolatorNode]]:
    created = []
    for child in data.directories:
        created.extend(
            _import_directory(
                manager,
                child,
                parent_directory_index,
                parent,
                create_folders,
                merge_directories,
                existing_policy,
            )
        )
    for pose_interpolator_data in data.pose_interpolators:
        result = merge_pose_interpolator(
            manager, pose_interpolator_data, parent, parent_directory_index, existing_policy
        )
        if result is not None:
            created.append(result)
    return created


def apply_pose_interpolator_directory_data(
    data: PoseInterpolatorDirectoryData,
    *,
    directories: Iterable[str] | None = None,
    pose_interpolators: Iterable[str] | None = None,
    parent_directory: str | None = None,
    parent: str | None = None,
    create_folders: bool = False,
    merge_directories: bool = True,
    existing_policy: ExistingPolicy = ExistingPolicy.UPDATE,
) -> list[tuple[str, PoseInterpolatorNode]]:
    """
    Import directory data into the poseInterpolatorManager.

    Args:
        data: Root directory data loaded from a file.
        directories: Directory names to import (with everything below them).
        pose_interpolators: poseInterpolator names (shape or transform) to import.
        parent_directory: Manager directory to import into. Defaults to the root.
        parent: Optional DAG parent for the created poseInterpolator transforms.

    If neither ``directories`` nor ``pose_interpolators`` is given, everything in
    the file is imported.

    Returns:
        The (transform, shape node) pair of every created poseInterpolator.
    """
    manager = PoseInterpolatorManagerNode.from_existing("poseInterpolatorManager")

    parent_directory_index = 0
    if parent_directory is not None:
        parent_directory_index = get_directory_indices(manager, {parent_directory})[
            parent_directory
        ]

    directory_names = set(directories) if directories is not None else None
    pose_interpolator_names = set(pose_interpolators) if pose_interpolators is not None else None

    filtered_data = filter_pose_interpolator_directory_data(
        data, directory_names, pose_interpolator_names
    )
    created = _import_directory_contents(
        manager,
        filtered_data,
        parent_directory_index,
        parent,
        create_folders,
        merge_directories,
        existing_policy,
    )
    return created


def import_directory_from_prim(
    manager: PoseInterpolatorManagerNode | None,
    prim: Usd.Prim,
    parent_directory_index: int,
    parent: str | None,
    create_folders: bool = False,
    merge_directories: bool = True,
) -> list[tuple[str, PoseInterpolatorNode]]:
    """Create a directory (and everything below it) under parent_directory_index."""
    resolved_manager = (
        PoseInterpolatorManagerNode.from_existing("poseInterpolatorManager")
        if manager is None
        else manager
    )
    directory_index = None
    name = prim.GetDisplayName() or prim.GetName()
    if merge_directories:
        directory_index = find_child_directory_index(resolved_manager, parent_directory_index, name)
    if directory_index is None:
        directory_index = add_pose_interpolator_directory(
            resolved_manager, name, parent_directory_index
        )

    if create_folders:
        child_parent = (
            _get_or_create_folder(name, parent)
            if merge_directories
            else create_transform(name, parent=parent)
        )
    else:
        child_parent = parent

    return import_pose_interpolator_directory_contents_from_prim(
        resolved_manager,
        prim,
        directory_index,
        parent=child_parent,
        create_folders=create_folders,
    )


def import_pose_interpolator_directory_contents_from_prim(
    manager: PoseInterpolatorManagerNode | None,
    prim: Usd.Prim,
    parent_directory_index: int,
    parent: str | None,
    create_folders: bool = False,
) -> list[tuple[str, PoseInterpolatorNode]]:
    resolved_manager = (
        PoseInterpolatorManagerNode.from_existing("poseInterpolatorManager")
        if manager is None
        else manager
    )
    created = []
    for child in prim.GetChildren():
        child: Usd.Prim = child  # noqa
        if child.IsA("Scope"):
            import_directory_from_prim(
                manager, child, parent_directory_index, parent, create_folders
            )
        if (child.GetTypeName() == "PoseInterpolator") or child.IsA("PoseInterpolator"):
            result = import_pose_interpolator_from_prim(
                resolved_manager, child, parent, parent_directory_index
            )
            if result is not None:
                created.append(result)
    return created


def import_pose_interpolator_from_prim(
    manager: PoseInterpolatorManagerNode,
    prim: Usd.Prim,
    parent: str | None,
    parent_directory_index: int,
) -> tuple[str, PoseInterpolatorNode] | None:
    """
    Add the poseInterpolator, or reuse an existing one with the same name in the directory.
    """
    pose_interpolator_transform = prim.GetDisplayName() or prim.GetName()
    pose_interpolator_shape_name = f"{pose_interpolator_transform}Shape"
    existing: PoseInterpolatorNode | None = find_child_pose_interpolator(
        manager, parent_directory_index, pose_interpolator_shape_name
    )
    if not existing:
        _, node = create_pose_interpolator(
            manager,
            pose_interpolator_transform,
            pose_interpolator_shape_name,
            parent,
            parent_directory_index,
        )
    else:
        node = existing

    apply_pose_interpolator_data_from_prim(prim, node)
    return (pose_interpolator_transform, node)


def apply_pose_interpolator_data_from_prim(
    prim: Usd.Prim, pose_interpolator: PoseInterpolatorNode
) -> None:
    node = pose_interpolator

    allow_negative_weights_attr = prim.GetAttribute("allowNegativeWeights")
    negative_weights: bool = allow_negative_weights_attr.Get()
    node.allow_negative_weights.set(negative_weights)
    enable_rotation_attr = prim.GetAttribute("enableRotation")
    enable_rotation: bool = enable_rotation_attr.Get()
    node.enable_rotation.set(enable_rotation)
    enable_translation_attr = prim.GetAttribute("enableTranslation")
    enable_translation: bool = enable_translation_attr.Get()
    node.enable_translation.set(enable_translation)
    interpolation_attr = prim.GetAttribute("interpolation")
    interpolation: str = interpolation_attr.Get()
    node.interpolation.set(PoseInterpolatorInterpolation.from_usd_token(interpolation))
    output_smoothing_attr = prim.GetAttribute("outputSmoothing")
    output_smoothing: float = output_smoothing_attr.Get()
    node.output_smoothing.set(output_smoothing)
    regularization_attr = prim.GetAttribute("regularization")
    regularization: float = regularization_attr.Get()
    node.regularization.set(regularization)

    drivers_attr = prim.GetAttribute("drivers")
    drivers: Vt.StringArray = drivers_attr.Get()
    driver_euler_twists_attr = prim.GetAttribute("driverEulerTwists")
    driver_euler_twists: Vt.BoolArray = driver_euler_twists_attr.Get()
    driver_orients_attr = prim.GetAttribute("driverOrients")
    if driver_orients_attr:
        driver_orients: Vt.Vec3dArray = driver_orients_attr.Get()
    else:
        driver_orients = None
    driver_rotate_axes_attr = prim.GetAttribute("driverRotateAxes")
    if driver_rotate_axes_attr:
        driver_rotate_axes: Vt.Vec3dArray = driver_rotate_axes_attr.Get()
    else:
        driver_rotate_axes = None
    driver_twist_axes_attr = prim.GetAttribute("driverTwistAxes")
    driver_twist_axes: Vt.StringArray = driver_twist_axes_attr.Get()

    node.driver.clear()
    for driver_index, (driver, euler_twist, twist_axis) in enumerate(
        zip(drivers, driver_euler_twists, driver_twist_axes, strict=True)
    ):
        driver_attr = node.driver[driver_index]
        try:
            driver_attr.driver_matrix.connect_from(driver)
        except Exception:
            log.warning(
                "Couldn't connect %s to from the source attribute specified in the data: %s",
                driver_attr.driver_matrix,
                driver,
            )
        driver_attr.driver_euler_twist.set(euler_twist)
        driver_attr.driver_twist_axis.set(UnsignedAxis.from_usd_token(twist_axis))
        driver_node: str = driver.split(".", 1)[0]
        try:
            driver_attr.driver_orient.connect_from(f"{driver_node}.jointOrient")
        except Exception:
            if driver_orients is not None:
                driver_attr.driver_orient.set(driver_orients[driver_index])
            else:
                log.warning(
                    f"Couldn't connect orient to {driver_node}, and no stored orient was found to apply!"
                )
        try:
            driver_attr.driver_rotate_axis.connect_from(f"{driver_node}.rotateAxis")
        except Exception:
            if driver_rotate_axes is not None:
                driver_attr.driver_rotate_axis.set(driver_rotate_axes[driver_index])
            else:
                log.warning(
                    f"Couldn't connect rotate axis to {driver_node}, and no stored rotate axis was found to apply!"
                )

    driver_controller_indices_attr = prim.GetAttribute("driverControllerIndices")
    if driver_controller_indices_attr:
        controller_indices: Vt.Vec2iArray = driver_controller_indices_attr.Get()
        driver_controllers_attr = prim.GetAttribute("driverControllers")
        driver_controllers: Vt.StringArray = driver_controllers_attr.Get()
        for controller_index, driver_controller_input in zip(
            controller_indices, driver_controllers, strict=True
        ):
            driver_controller = pose_interpolator.driver[controller_index[0]].driver_controller[
                controller_index[1]
            ]
            try:
                driver_controller.connect_from(driver_controller_input)
            except Exception:
                log.warning(
                    "Couldn't connect %s from the source attribute specified in the data: %s",
                    driver_controller,
                    driver_controller_input,
                )

    node.pose.clear()
    pose_index = 0
    for child_prim in Usd.PrimRange(prim):
        if (child_prim.GetTypeName() == "PoseInterpolatorPose") or child_prim.IsA(
            "PoseInterpolatorPose"
        ):
            apply_pose_interpolator_pose_from_prim(child_prim, pose_interpolator, pose_index)
            pose_index += 1


def apply_pose_interpolator_pose_from_prim(
    prim: Usd.Prim, pose_interpolator: PoseInterpolatorNode, pose_index: int
) -> None:
    pose = pose_interpolator.pose[pose_index]

    # The Pose Editor reads this string directly when a pose is selected. Leaving
    # it uninitialized can crash Maya even though the node evaluates correctly.
    pose.pose_name.set(prim.GetDisplayName() or prim.GetName())

    gaussian_falloff_attr = prim.GetAttribute("gaussianFalloff")
    gaussian_falloff: float = gaussian_falloff_attr.Get()
    pose.pose_falloff.set(gaussian_falloff)
    is_enabled_attr = prim.GetAttribute("isEnabled")
    is_enabled: bool = is_enabled_attr.Get()
    pose.is_enabled.set(is_enabled)
    is_independent_attr = prim.GetAttribute("isIndependent")
    is_independent: bool = is_independent_attr.Get()
    pose.is_independent.set(is_independent)
    rotation_falloff_attr = prim.GetAttribute("poseRotationFalloff")
    if rotation_falloff_attr:
        rotation_falloff: float = rotation_falloff_attr.Get()
        pose.pose_rotation_falloff.set(rotation_falloff)
    translation_falloff_attr = prim.GetAttribute("poseTranslationFalloff")
    if translation_falloff_attr:
        translation_falloff: float = translation_falloff_attr.Get()
        if not math.isclose(translation_falloff, 0):
            pose.pose_translation_falloff.set(translation_falloff)
    pose_type_attr = prim.GetAttribute("poseType")
    pose_type = PoseInterpolatorPoseType.from_usd_token(pose_type_attr.Get())
    pose.pose_type.set(pose_type)

    num_drivers = len(pose_interpolator.driver.get_indices())

    pose_rotations_attr = prim.GetAttribute("poseRotations")
    if pose_rotations_attr:
        pose_rotations: Vt.QuatdArray = pose_rotations_attr.Get()
        for index, rotation in enumerate(pose_rotations):
            rotation: Gf.Quatd = rotation  # noqa
            r = rotation.imaginary
            rotation_tuple: tuple[float, float, float, float] = (r[0], r[1], r[2], rotation.real)  # type: ignore
            pose.pose_rotation[index].set(rotation_tuple)
    else:
        for index in range(num_drivers):
            pose.pose_rotation[index].set((0, 0, 0, 1))
    pose_translations_attr = prim.GetAttribute("poseTranslations")
    if pose_translations_attr:
        pose_translations: Vt.Vec3dArray = pose_translations_attr.Get()
        for index, translation in enumerate(pose_translations):
            pose.pose_translation[index].set(translation)
    else:
        for index in range(num_drivers):
            pose.pose_translation[index].set((0, 0, 0))

    controller_indices_attr = prim.GetAttribute("controllerIndices")
    if controller_indices_attr:
        controller_indices: Vt.Vec2iArray = controller_indices_attr.Get()
        controller_names_attr = prim.GetAttribute("controllerNames")
        controller_names: Vt.StringArray = controller_names_attr.Get()
        controller_types_attr = prim.GetAttribute("controllerTypes")
        controller_types: Vt.TokenArray = controller_types_attr.Get()
        controller_values_attr = prim.GetAttribute("controllerValues")
        controller_values: Vt.TokenArray = controller_values_attr.Get()
        for controller_index, controller_name, controller_type, controller_value in zip(
            controller_indices, controller_names, controller_types, controller_values, strict=True
        ):
            controller_attr = pose.pose_controller_data[
                controller_index[0]
            ].pose_controller_data_item[controller_index[1]]
            controller_attr.pose_controller_data_item_name.set(controller_name)
            controller_attr.pose_controller_data_item_type.set(
                PoseInterpolatorPoseControllerDataItemType.from_usd_token(controller_type)
            )
            controller_attr.pose_controller_data_item_value.set(controller_value)

    outputs_attr = prim.GetAttribute("outputs")
    outputs: Vt.StringArray = outputs_attr.Get()
    output_attr = pose_interpolator.output[pose_index]
    desired_connections = set(outputs)
    current_connections = {str(attr) for attr in output_attr.get_outputs()}
    for destination in current_connections - desired_connections:
        output_attr.disconnect_to(destination)

    for destination in desired_connections - current_connections:
        try:
            output_attr.connect_to(destination)
        except Exception:
            log.warning(
                "Couldn't connect %s to the destination specified in the data: %s",
                output_attr,
                destination,
            )
