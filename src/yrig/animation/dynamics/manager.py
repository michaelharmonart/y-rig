from collections.abc import Sequence
from dataclasses import replace
from typing import Any

from maya import cmds

from yrig.io.json import dumps_json, loads_json
from yrig.transform.matrix import set_world_matrix

from .chain import DynamicChain
from .preview import DynamicsPreview
from .settings import DynamicsSettings

DYNAMICS_TAG = "yrigDynamicChain"


def _connect_messages(
    node: str,
    attribute: str,
    objects: Sequence[str],
) -> None:

    if not cmds.attributeQuery(
        attribute,
        node=node,
        exists=True,
    ):
        cmds.addAttr(
            node,
            longName=attribute,
            attributeType="message",
            multi=True,
        )

    for index, obj in enumerate(objects):
        cmds.connectAttr(
            f"{obj}.message",
            f"{node}.{attribute}[{index}]",
            force=True,
        )


def _get_messages(
    node: str,
    attribute: str,
) -> list[str]:

    plug = f"{node}.{attribute}"

    indices = (
        cmds.getAttr(
            plug,
            multiIndices=True,
        )
        or []
    )

    result = []

    for index in sorted(indices):
        connections = (
            cmds.listConnections(
                f"{plug}[{index}]",
                source=True,
                destination=False,
            )
            or []
        )

        if connections:
            result.append(cmds.ls(connections[0], long=True)[0])

    return result


def get_dynamic_chains() -> list[str]:
    """Find all registered dynamics systems in the scene."""

    return [
        node
        for node in cmds.ls(type="network") or []
        if cmds.attributeQuery(
            DYNAMICS_TAG,
            node=node,
            exists=True,
        )
        and cmds.getAttr(f"{node}.{DYNAMICS_TAG}")
    ]


def get_settings(node: str) -> DynamicsSettings:
    """Retrieve the stored dynamics settings."""

    return loads_json(
        cmds.getAttr(f"{node}.settings"),
        type=DynamicsSettings,
    )


def set_settings(
    node: str,
    settings: DynamicsSettings,
) -> None:
    """Store the dynamics settings on the metadata node."""

    cmds.setAttr(
        f"{node}.settings",
        dumps_json(settings),
        type="string",
    )


def register_chain(
    preview: DynamicsPreview,
) -> str:
    """Register a preview before connecting it to the rig."""

    if not preview.transforms:
        raise RuntimeError("Preview has not been built.")

    sources = preview.chain.transforms

    # This version supports unanimated rotation channels.
    for source in sources:
        for axis in "XYZ":
            plug = f"{source}.rotate{axis}"

            if not cmds.getAttr(plug, settable=True):
                raise RuntimeError(f"Rotation channel is not writable: {plug}")

            if cmds.listConnections(
                plug,
                source=True,
                destination=False,
            ):
                raise RuntimeError(f"Rotation channel already has input: {plug}")

    node = cmds.createNode(
        "network",
        name=f"{preview.name}_dynamics_META",
    )

    cmds.addAttr(
        node,
        longName=DYNAMICS_TAG,
        attributeType="bool",
    )

    cmds.setAttr(f"{node}.{DYNAMICS_TAG}", True)  # type:ignore

    for attribute in ("settings", "restRotations", "restTranslations"):
        cmds.addAttr(
            node,
            longName=attribute,
            dataType="string",
        )

    rotations = [cmds.getAttr(f"{source}.rotate")[0] for source in sources]

    cmds.setAttr(
        f"{node}.restRotations",
        dumps_json(rotations),
        type="string",
    )

    translations = [cmds.getAttr(f"{source}.translate")[0] for source in sources]

    cmds.setAttr(
        f"{node}.restTranslations",
        dumps_json(translations),
        type="string",
    )

    set_settings(node, preview.chain.settings)

    _connect_messages(
        node,
        "sources",
        sources,
    )

    _connect_messages(
        node,
        "outputs",
        preview.transforms,
    )

    _connect_messages(
        node,
        "constraints",
        [],
    )

    _connect_messages(
        node,
        "previewGroup",
        [preview.group] if preview.group else [],
    )

    return node


def disconnect_chain(node: str) -> None:
    """Remove simulation constraints and restore the source pose."""

    constraints = _get_messages(
        node,
        "constraints",
    )

    if constraints:
        cmds.delete(constraints)  # type:ignore

    sources = _get_messages(
        node,
        "sources",
    )

    rotations = loads_json(
        cmds.getAttr(f"{node}.restRotations"),
        type=list[tuple[float, float, float]],
    )

    for source, rotation in zip(
        sources,
        rotations,
        strict=True,
    ):
        cmds.setAttr(
            f"{source}.rotate",
            *rotation,  # type:ignore
        )
    if cmds.attributeQuery(
        "restTranslations",
        node=node,
        exists=True,
    ):
        translations = loads_json(
            cmds.getAttr(f"{node}.restTranslations"),
            type=list[tuple[float, float, float]],
        )

        for source, translation in zip(
            sources,
            translations,
            strict=True,
        ):
            cmds.setAttr(
                f"{source}.translate",
                *translation,  # type:ignore
            )


def connect_chain(node: str) -> None:
    """Connect simulation outputs to their source transforms."""

    sources = _get_messages(node, "sources")
    outputs = _get_messages(node, "outputs")

    settings = get_settings(node)

    if _get_messages(node, "constraints"):
        raise RuntimeError(f"Chain is already connected: {node}")

    constraints: list[str] = []

    for source, output in zip(
        sources,
        outputs,
        strict=True,
    ):
        if settings.simulate_translate:
            constraints.extend(
                cmds.pointConstraint(  # type:ignore
                    output,
                    source,
                    maintainOffset=False,
                )
            )

        if settings.simulate_rotate:
            constraints.extend(
                cmds.orientConstraint(  # type:ignore
                    output,
                    source,
                    maintainOffset=False,
                )
            )

    _connect_messages(
        node,
        "constraints",
        constraints,
    )


def _resimulate(
    node: str,
    start: int,
    end: int,
) -> None:
    """Simulate a disconnected dynamic chain."""

    sources = _get_messages(node, "sources")
    outputs = _get_messages(node, "outputs")

    if not sources or len(sources) != len(outputs):
        raise RuntimeError(f"Invalid dynamic chain: {node}")

    settings = get_settings(node)

    chain = DynamicChain(
        transforms=sources,
        settings=settings,
    )

    # Remove the previous preview bake.
    cmds.cutKey(
        outputs,  # type:ignore
        attribute=[
            "translate",
            "rotate",
            "scale",
            "shear",
        ],
        clear=True,
    )

    cmds.currentTime(start)

    chain.initialize()

    for frame in range(start, end + 1):
        cmds.currentTime(frame)

        if frame == start:
            matrices = chain.sample_matrices()
        else:
            matrices = chain.step_matrices()

        for output, matrix in zip(
            outputs,
            matrices,
            strict=True,
        ):
            set_world_matrix(
                transform=output,
                matrix=matrix,
            )

            cmds.setKeyframe(
                output,
                attribute=[
                    "translate",
                    "rotate",
                    "scale",
                    "shear",
                ],
                time=frame,
            )

    curves = (
        cmds.listConnections(
            outputs,  # type:ignore
            source=True,
            destination=False,
            type="animCurveTA",
        )
        or []
    )

    if curves:
        cmds.filterCurve(list(set(curves)))  # type:ignore


def resimulate_all(
    start: int | None = None,
    end: int | None = None,
    nodes: Sequence[str] | None = None,
) -> None:
    """Re-simulate registered dynamic chains."""

    nodes = get_dynamic_chains() if nodes is None else list(nodes)

    if not nodes:
        cmds.warning("No dynamic chains found.")
        return

    if start is None:
        start = int(
            cmds.playbackOptions(
                query=True,
                minTime=True,
            )
        )

    if end is None:
        end = int(
            cmds.playbackOptions(
                query=True,
                maxTime=True,
            )
        )

    if end < start:
        raise ValueError("Invalid simulation range.")

    original_time = cmds.currentTime(query=True)

    cmds.undoInfo(
        openChunk=True,
        chunkName="Resimulate Dynamics",
    )

    try:
        # Disconnect ALL selected systems first.
        for node in nodes:
            disconnect_chain(node)

        # Generate the simulations.
        for node in nodes:
            _resimulate(
                node=node,
                start=start,
                end=end,
            )

        # Reconnect only after sampling is complete.
        cmds.currentTime(start)

        for node in nodes:
            connect_chain(node)

    finally:
        cmds.currentTime(original_time)

        cmds.undoInfo(closeChunk=True)

    # print(f"Resimulated {len(nodes)} dynamic chain(s).")


def resimulate(
    node: str,
    start: int | None = None,
    end: int | None = None,
) -> None:

    resimulate_all(
        start=start,
        end=end,
        nodes=[node],
    )


def delete_dynamic_chain(node: str) -> None:
    """
    Delete a dynamic chain and restore its original controls.

    Removes:
        - Simulation constraints
        - Preview hierarchy
        - Preview animation curves
        - Metadata node

    Preserves:
        - Original rig controls
        - Primary animation
        - Original local rotations
    """

    if node not in get_dynamic_chains():
        raise ValueError(f"Not a registered dynamic chain: {node}")

    cmds.undoInfo(
        openChunk=True,
        chunkName="Delete Dynamic Chain",
    )

    try:
        outputs = _get_messages(node, "outputs")
        groups = _get_messages(node, "previewGroup")

        # Restore original controls.
        disconnect_chain(node)

        # Find animation curves owned by the preview.
        curves = (
            cmds.listConnections(
                outputs,  # type:ignore
                source=True,
                destination=False,
                type="animCurve",
            )
            or []
        )

        if curves:
            cmds.delete(list(set(curves)))  # type:ignore

        # Delete the simulation hierarchy.
        for group in groups:
            if cmds.objExists(group):
                cmds.delete(group)

        # Delete any remaining preview transforms.
        for output in reversed(outputs):
            if cmds.objExists(output):
                cmds.delete(output)

        # Delete the metadata.
        cmds.delete(node)

    finally:
        cmds.undoInfo(closeChunk=True)


def delete_all_dynamic_chains() -> None:
    """Delete every registered dynamic chain in the scene."""

    nodes = get_dynamic_chains()

    cmds.undoInfo(
        openChunk=True,
        chunkName="Delete All Dynamic Chains",
    )

    try:
        for node in nodes:
            delete_dynamic_chain(node)

    finally:
        cmds.undoInfo(closeChunk=True)


def update_settings(
    node: str,
    simulate: bool = True,
    **kwargs: Any,  # noqa: ANN401
) -> DynamicsSettings:
    """
    Update individual simulation settings.

    Unspecified settings remain unchanged.

    Args:
        node: Dynamics metadata node.
        simulate: Re-simulate after updating settings.
        **kwargs: DynamicsSettings fields to update.

    Returns:
        Updated dynamics settings.
    """

    settings = get_settings(node)

    settings = replace(settings, **kwargs)

    set_settings(node, settings)

    if simulate:
        resimulate(node)

    return settings


def update_all_settings(
    simulate: bool = True,
    **kwargs: Any,  # noqa: ANN401
) -> None:
    """Update settings across all registered dynamic chains."""

    nodes = get_dynamic_chains()

    for node in nodes:
        update_settings(
            node,
            simulate=False,
            **kwargs,
        )

    if simulate and nodes:
        resimulate_all()


def get_selected_dynamic_chains() -> list[str]:
    """Find dynamic chains associated with selected objects."""

    selection = set(cmds.ls(selection=True, long=True) or [])

    result = []

    for node in get_dynamic_chains():
        sources = _get_messages(node, "sources")
        outputs = _get_messages(node, "outputs")
        groups = _get_messages(node, "previewGroup")

        members = {
            node,
            *sources,
            *outputs,
            *groups,
        }

        if selection.intersection(members):
            result.append(node)

    return result


def create_dynamic_chain(
    transforms: Sequence[str],
    name: str = "dynamics",
    settings: DynamicsSettings | None = None,
    simulate: bool = True,
) -> str:
    """Create, register and optionally simulate a dynamic chain."""

    chain = DynamicChain(
        transforms=transforms,
        settings=settings,
    )

    preview = DynamicsPreview(
        chain=chain,
        name=name,
    )

    preview.initialize()

    try:
        node = register_chain(preview)
    except Exception:
        preview.delete()
        raise

    if simulate:
        resimulate(node)

    return node


def delete_selected_dynamic_chains() -> None:

    for node in get_selected_dynamic_chains():
        delete_dynamic_chain(node)


def resimulate_selected() -> None:

    nodes = get_selected_dynamic_chains()

    if nodes:
        resimulate_all(nodes=nodes)


def update_selected_settings(
    simulate: bool = True,
    **kwargs: Any,  # noqa: ANN401
) -> None:

    nodes = get_selected_dynamic_chains()

    for node in nodes:
        update_settings(
            node,
            simulate=False,
            **kwargs,
        )

    if simulate and nodes:
        resimulate_all(nodes=nodes)
