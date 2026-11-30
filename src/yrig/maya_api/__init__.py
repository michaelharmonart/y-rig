"""
Agnostic wrapper around Maya's Python APIs.

This package provides an abstraction layer over Maya's APIs so that y-rig code
can interact with Maya through nice typesafe Python interfaces rather
than depending directly on schnasty ``maya.cmds`` calls.

The goal is for this package to remain agnostic of higher-level rigging
workflows and external build systems. It is intended to eventually become its
own standalone library that can be used independently of y-rig.

Higher-level rigging helpers and general-purpose workflow logic belong in
:mod:`yrig`.
"""

from . import attribute, enum, node, utils, version
from .version import MAYA_API_VERSION, TARGET_API_VERSION

__all__ = [
    "MAYA_API_VERSION",
    "TARGET_API_VERSION",
    "attribute",
    "enum",
    "node",
    "utils",
    "version",
]
