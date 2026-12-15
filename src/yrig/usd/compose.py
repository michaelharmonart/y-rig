from collections.abc import Iterable
from pathlib import Path

from pxr import Sdf, Usd


def compose_layers(
    layer_paths: Path | Iterable[Path], prim_paths: Iterable[str | Sdf.Path] | None = None
) -> Usd.Stage:
    """Compose saved data, refreshing file-backed layers shared by other stages."""
    if isinstance(layer_paths, Path):
        layer_paths = [layer_paths]

    root = Sdf.Layer.CreateAnonymous()
    root.subLayerPaths = [str(path.resolve()) for path in layer_paths]  # type: ignore

    if prim_paths is None:
        stage = Usd.Stage.Open(root)
    else:
        mask = Usd.StagePopulationMask()
        for path in prim_paths:
            mask.Add(Sdf.Path(path))
        stage = Usd.Stage.OpenMasked(root, mask)
    file_layers = [layer for layer in stage.GetUsedLayers() if not layer.anonymous]
    # USD keeps a process wide cache of all layers. For our usecase we always want to refresh if the file has changed.
    # When called with force = false (the default), Reload attempts to avoid reloading layers that have not changed on disk.
    # It does so by comparing the file's modification time (mtime) to when the file was loaded.
    Sdf.Layer.ReloadLayers(file_layers)
    return stage
