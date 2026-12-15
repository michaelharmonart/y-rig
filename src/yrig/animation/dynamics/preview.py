from collections.abc import Sequence

import maya.cmds as cmds

from maya.api.OpenMaya import MMatrix

from yrig.transform.utils import create_transform
from yrig.transform.matrix import set_world_matrix

from .chain import DynamicChain

from yrig.transform.constraint import matrix_constraint
from yrig.name import get_short_name


class DynamicsPreview:
    def __init__(
        self,
        chain: DynamicChain,
        name: str = "dynamics",
    ):

        self.chain = chain
        self.name = name

        self.group: str | None = None
        self.transforms: list[str] = []

    def build(self) -> list[str]:

        self.delete()

        self.group = create_transform(
            name=f"{self.name}_preview_GRP",
        )

        parent = self.group

        for index, matrix in enumerate(self.chain.sample_matrices()):
            transform = create_transform(
                name=f"{self.name}_{index:02d}_SIM",
                parent=parent,
                transform=matrix,
            )

            cmds.createNode(
                "locator",
                name=f"{self.name}_{index:02d}_SIMShape",
                parent=transform,
                skipSelect=True,
            )

            transform = cmds.ls(
                transform,
                long=True,
            )[0]

            self.transforms.append(transform)

            parent = transform

        return self.transforms

    def apply_matrices(
        self,
        matrices: Sequence[MMatrix],
    ) -> None:

        if len(matrices) != len(self.transforms):
            raise ValueError("Matrix and preview transform counts must match.")

        # Apply in hierarchical order, from root to tip.
        for transform, matrix in zip(
            self.transforms,
            matrices,
            strict=True,
        ):
            set_world_matrix(
                transform=transform,
                matrix=matrix,
            )

    def initialize(self) -> None:

        self.chain.initialize()

        if not self.transforms:
            self.build()

        self.apply_matrices(self.chain.sample_matrices())

    def step(
        self,
        delta_time: float | None = None,
    ) -> list[MMatrix]:

        matrices = self.chain.step_matrices(
            delta_time=delta_time,
        )

        self.apply_matrices(matrices)

        return matrices

    def delete(self) -> None:

        if self.group and cmds.objExists(self.group):
            cmds.delete(self.group)

        self.transforms.clear()
        self.group = None

    def connect(self, translate: bool = False) -> None:
        """Drive the original chain from the simulated preview."""

        if not self.transforms:
            raise RuntimeError("Preview has not been built.")

        for source, driven in zip(
            self.transforms,
            self.chain.transforms,
            strict=True,
        ):
            matrix_constraint(
                source,
                driven,
                translate=translate,
                rotate=True,
                scale=False,
                shear=False,
            )
