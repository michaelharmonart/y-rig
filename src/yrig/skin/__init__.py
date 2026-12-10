"""
Skinning utilities for Maya meshes.

Provides tools for querying and manipulating skinCluster weights, splitting
weights across joints using spline-based falloff, ngSkinTools2 integration,
and debug visualization of per-vertex influences.
"""

from . import apply, convert, core, export, ng, serialize, split, visualize
from .apply import (
    apply_ng_weights,
    apply_weights,
    apply_weights_file,
    bind_skin_from_directories,
    skin_and_apply_ng_weights,
    skin_and_apply_weights,
    skin_and_apply_weights_from_directories,
)
from .core import remove_unused_influences, skin_geometry
from .export import (
    batch_export_skin_data,
)
from .serialize import export_skin_data, export_skin_weights, import_skin_weights
from .transfer import transfer_skin

__all__ = [
    "apply",
    "apply_ng_weights",
    "apply_weights",
    "apply_weights_file",
    "batch_export_skin_data",
    "bind_skin_from_directories",
    "convert",
    "core",
    "export",
    "export_skin_data",
    "export_skin_weights",
    "import_skin_weights",
    "ng",
    "remove_unused_influences",
    "serialize",
    "skin_and_apply_ng_weights",
    "skin_and_apply_weights",
    "skin_and_apply_weights_from_directories",
    "skin_geometry",
    "split",
    "transfer_skin",
    "visualize",
]
