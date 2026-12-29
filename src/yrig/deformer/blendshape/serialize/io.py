import logging
from collections.abc import Callable, Collection, Iterable, Sequence
from pathlib import Path

from pxr import Sdf

from yrig.deformer.blendshape.core import connect_to_psd_network
from yrig.io import confirm_overwrite
from yrig.io.json import export_json, load_json
from yrig.maya_api.node import BlendShapeNode
from yrig.progress import progress_step
from yrig.shape import get_shape
from yrig.usd import compose_layers
from yrig.usd.compose import create_export_stage

from .apply import (
    apply_blendshape_data,
    import_blendshape_target_group_directory_contents_from_prim,
)
from .data import BlendShapeData
from .get import define_prim_from_blendshape_target_group_directory, get_blendshape_data

log = logging.getLogger(__name__)


def import_blendshape(
    filepath: Path,
    blendshape: str | BlendShapeNode,
    *,
    directories: Collection[str] | None = None,
    targets: Collection[str] | None = None,
    parent_directory: str | None = None,
    psd_network: str | None = None,
) -> None:
    """
    Import blendShape target data from a `.yshape` file.

    Args:
        filepath: Source `.yshape` file containing serialized blendShape data.
        blendshape: BlendShape node to modify.
        directories: Specify target directories to import.
        targets: Specify target names to import.
    """
    data = load_json(filepath, BlendShapeData)
    apply_blendshape_data(
        blendshape,
        data,
        directories=directories,
        targets=targets,
        parent_directory=parent_directory,
    )
    log.info(f"Imported shapes from {filepath}")
    if psd_network:
        connect_to_psd_network(blendshape, psd_network)


def export_blendshape(
    filepath: Path,
    blendshape: str | BlendShapeNode,
    *,
    directories: Collection[str] | None = None,
    targets: Iterable[str | int] | None = None,
    force: bool = False,
) -> bool:
    """
    Export blendShape target data to a `.yshape` file.

    Args:
        filepath: Destination `.yshape` file.
        blendshape: BlendShape node to export.
        directories: Specify target directories to import.
        targets: Specify target names or indices to export.
        parent_directory: Parent directory for the specified directories and targets,
            or the directory to parent the entire imported structure on if neither are specified.
        force: Whether to overwrite an existing file without confirmation.

    Returns:
        ``True`` if the blendShape was exported, or ``False``
        if the export was cancelled."""
    if filepath.suffix != ".yshape":
        raise ValueError("Blendshaspe files should use the .yshape extension.")
    if not confirm_overwrite(filepath, force):
        return False
    blendshape_data = get_blendshape_data(blendshape, directories, targets)
    export_json(filepath, blendshape_data)
    log.info(f"Exported shapes to {filepath}")
    return True


def import_blendshapes_from_directories(
    directories: Sequence[Path],
    geometry: Sequence[str],
    geo_to_blendshape: Callable[[str], str | BlendShapeNode],
    *,
    geo_to_filename: Callable[[str], str] | None = None,
    psd_network: str | None = None,
) -> dict[str, Path | None]:
    geo_applied_files: dict[str, Path | None] = {}
    with progress_step("Import Blendshapes", total=len(geometry)):
        for geo in geometry:
            with progress_step(geo):
                applied: bool = False
                geo_mapped_file = geo_to_filename(geo) if geo_to_filename is not None else geo
                blendshape = geo_to_blendshape(geo)
                for directory in directories:
                    yshape_filepath: Path = directory / f"{geo_mapped_file}.yshape"
                    if yshape_filepath.exists():
                        import_blendshape(yshape_filepath, blendshape, psd_network=psd_network)
                        geo_applied_files[geo] = yshape_filepath
                        applied = True
                        break
                if not applied:
                    log.warning(
                        f"Couldn't find a .yshape file named '{geo_mapped_file}' for {geometry} in any of the checked directories: {directories}"
                    )
    return geo_applied_files


def batch_export_blendshapes(
    geometry: Iterable[str],
    directory: Path,
    geo_to_blendshape: Callable[[str], str | BlendShapeNode],
    *,
    force: bool = False,
    geo_to_filename: Callable[[str], str] | None = None,
    directories: Collection[str] | None = None,
    targets: Iterable[str | int] | None = None,
) -> dict[str, Path]:

    export_directory = directory
    export_directory.mkdir(parents=True, exist_ok=True)

    exported_files: dict[str, Path] = {}
    for geo in geometry:
        shape = get_shape(geo)
        if shape is None:
            log.warning(f"No shape found for {geo}, skipping blendshape export.")
            continue
        filename = geo_to_filename(geo) if geo_to_filename else geo
        filepath = export_directory / f"{filename}.yshape"
        blendshape = geo_to_blendshape(geo)
        export_blendshape(
            filepath, blendshape, force=force, directories=directories, targets=targets
        )
        exported_files[geo] = filepath
    return exported_files


def export_blendshapes_layer(
    blendshape: str | BlendShapeNode,
    filepath: Path,
    base_layer_paths: Iterable[Path] | None = None,
    *,
    include: Iterable[Sdf.Path | str] | None = None,
    force: bool = False,
) -> bool:
    stage = create_export_stage(base_layer_paths)
    root_path = Sdf.Path("/blendshapes")
    selected_paths = (
        None
        if include is None
        else {
            root_path.AppendPath(Sdf.Path(path).MakeRelativePath(Sdf.Path.absoluteRootPath))
            for path in include
        }
    )
    blendshape_node = (
        blendshape
        if isinstance(blendshape, BlendShapeNode)
        else BlendShapeNode.from_existing(blendshape)
    )
    root = define_prim_from_blendshape_target_group_directory(
        stage,
        root_path,
        blendshape_node,
        0,
        directory_index=0,
        include=selected_paths,
        directory_name="blendshapes",
    )
    if root is None:
        log.info(
            f"No blendShape targets chosen for export. No file written to {filepath}",
        )
        return False
    to_export = stage.GetEditTarget().GetLayer()
    if stage.GetDefaultPrim() != root:
        to_export.defaultPrim = root.GetName()
    if to_export.empty:
        log.info(
            f"No blendShape changes to export. No file written to {filepath}",
        )
        return False
    if not confirm_overwrite(filepath, force):
        return False
    to_export.Export(str(filepath), args={"format": "usda"})
    log.info(f"blendShape data exported to {filepath}")
    return True


def import_blendshapes_layers(
    blendshape: str | BlendShapeNode,
    layer_paths: Path | Iterable[Path],
    *,
    prim_paths: Iterable[str | Sdf.Path] | None = None,
    root_path: Sdf.Path | str | None = None,
    psd_network: str | None = None,
) -> None:
    blendshape_node = (
        blendshape
        if isinstance(blendshape, BlendShapeNode)
        else BlendShapeNode.from_existing(blendshape)
    )
    stage = compose_layers(layer_paths, prim_paths)
    pose_interpolators = import_blendshape_target_group_directory_contents_from_prim(
        stage.GetPrimAtPath("/blendshapes" if root_path is None else root_path),
        blendshape_node,
        0,
        0,
    )
    log.info(f"blendShape data imported from {layer_paths}")
    if psd_network:
        connect_to_psd_network(blendshape, psd_network)
    return pose_interpolators


def import_blendshapes_layers_from_directories(
    directories: Sequence[Path],
    geometry: Sequence[str],
    geo_to_blendshape: Callable[[str], str | BlendShapeNode],
    *,
    geo_to_filename: Callable[[str], str] | None = None,
    psd_network: str | None = None,
) -> None:
    with progress_step("Import Blendshapes", total=len(geometry)):
        for geo in geometry:
            with progress_step(geo):
                geo_mapped_file = geo_to_filename(geo) if geo_to_filename is not None else geo
                blendshape = geo_to_blendshape(geo)
                existing_filepaths = []
                for directory in directories:
                    usd_filepath: Path = directory / f"{geo_mapped_file}.usd"
                    if usd_filepath.exists():
                        existing_filepaths.append(usd_filepath)
                if existing_filepaths:
                    import_blendshapes_layers(
                        blendshape, existing_filepaths, psd_network=psd_network
                    )
                else:
                    log.warning(
                        f"Couldn't find a .usd file named '{geo_mapped_file}' for {geometry} in any of the checked directories: {directories}"
                    )


def batch_export_blendshapes_layers(
    geometry: Iterable[str],
    export_directory: Path,
    base_directories: Iterable[Path],
    geo_to_blendshape: Callable[[str], str | BlendShapeNode],
    *,
    force: bool = False,
    geo_to_filename: Callable[[str], str] | None = None,
    include: Iterable[Sdf.Path | str] | None = None,
) -> dict[str, Path]:
    exported_files: dict[str, Path] = {}
    for geo in geometry:
        shape = get_shape(geo)
        if shape is None:
            log.warning(f"No shape found for {geo}, skipping blendshape export.")
            continue
        filename = geo_to_filename(geo) if geo_to_filename else geo
        existing_filepaths = []
        for directory in base_directories:
            usd_filepath: Path = directory / f"{filename}.usd"
            if usd_filepath.exists():
                existing_filepaths.append(usd_filepath)
        filepath = export_directory / f"{filename}.usd"
        blendshape: str | BlendShapeNode = geo_to_blendshape(geo)
        export_blendshapes_layer(
            blendshape, filepath, existing_filepaths, force=force, include=include
        )
        exported_files[geo] = filepath
    return exported_files
