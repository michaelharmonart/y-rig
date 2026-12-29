"""
Serialize and restore Maya blendShape target data.

Notes for future adventures:
The names ``target``, ``group``, and ``item`` refer to Maya's internal
attribute hierarchy.

In particular:

* ``target`` refers to an input geometry slot on the blendShape..

* ``group`` refers to a blendShape weight/alias within that target slot.
  Despite being called a "group" by Maya, this is effectively the named
  blendShape target that an artist sees (for example, ``smile``).

* ``item`` These are the final leaf structures that hold the data to represent
the base target and in-between targets. The base target is stored at index 6000.
This is so that even with only a sparse array, you can write inbetween deltas for
weights from -5 to essentially infinity with 1% increments in precision.
5000 = -1 6000 = 1, 6500 = 1.5 7000 = 2 etc.

Overengineered and weird? Yep :)

The dataclass names intentionally mirror this Maya hierarchy so that the
serialized structure corresponds directly to the underlying attributes.
"""

from . import apply, data, directory, get, io, maya
from .get import get_blendshape_data
from .io import (
    batch_export_blendshapes,
    export_blendshape,
    export_blendshapes_layer,
    import_blendshape,
    import_blendshapes_from_directories,
    import_blendshapes_layers,
)
from .maya import export_maya_shape_file, import_maya_shape_file

__all__ = [
    "apply",
    "batch_export_blendshapes",
    "data",
    "directory",
    "export_blendshape",
    "export_blendshapes_layer",
    "export_maya_shape_file",
    "get",
    "get_blendshape_data",
    "import_blendshape",
    "import_blendshapes_from_directories",
    "import_blendshapes_layers",
    "import_maya_shape_file",
    "io",
    "maya",
]
