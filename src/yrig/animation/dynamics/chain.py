from collections.abc import Sequence

from maya.api.OpenMaya import (
    MMatrix,
    MTime,
    MVector,
)

from yrig.transform.matrix import get_world_matrix

from .collider import sample_colliders
from .rotation import (
    create_virtual_tip_matrix,
    get_matrix_position,
    reconstruct_chain_matrices,
    set_matrix_position,
)
from .settings import DynamicsSettings
from .solver import DynamicsSolver


class DynamicChain:
    def __init__(
        self,
        transforms: Sequence[str],
        settings: DynamicsSettings | None = None,
    ):

        self.transforms = list(transforms)
        self.settings = settings or DynamicsSettings()

        self.solver: DynamicsSolver | None = None

    @property
    def is_single_control(self) -> bool:
        return len(self.transforms) == 1

    def sample_simulation_matrices(self) -> list[MMatrix]:
        """Sample source matrices, adding a virtual tip if needed."""

        matrices = self.sample_matrices()

        if self.is_single_control:
            matrices.append(
                create_virtual_tip_matrix(
                    matrix=matrices[0],
                    length=self.settings.tip_length,
                    axis=self.settings.tip_axis,
                )
            )

        return matrices

    @property
    def delta_time(self) -> float:

        return MTime(
            1.0,
            MTime.uiUnit(),
        ).asUnits(MTime.kSeconds)

    def sample_matrices(self) -> list[MMatrix]:

        return [get_world_matrix(transform) for transform in self.transforms]

    def sample_positions(self) -> list[MVector]:

        return [get_matrix_position(matrix) for matrix in self.sample_simulation_matrices()]

    def initialize(self) -> None:

        self.solver = DynamicsSolver(
            positions=self.sample_positions(),
            settings=self.settings,
        )

    def reset(self) -> None:

        if self.solver is None:
            self.initialize()
            return

        self.solver.reset(self.sample_positions())

    def step(
        self,
        delta_time: float | None = None,
    ) -> list[MVector]:

        if self.solver is None:
            raise RuntimeError("Dynamic chain has not been initialized.")

        self.solver.set_colliders(sample_colliders() if self.settings.collision_enabled else [])

        return self.solver.step(
            delta_time=(self.delta_time if delta_time is None else delta_time),
            targets=self.sample_positions(),
        )

    def step_matrices(
        self,
        delta_time: float | None = None,
    ) -> list[MMatrix]:

        if self.solver is None:
            raise RuntimeError("Dynamic chain has not been initialized.")

        animated_matrices = self.sample_simulation_matrices()

        animated_positions = [get_matrix_position(matrix) for matrix in animated_matrices]

        self.solver.set_colliders(sample_colliders() if self.settings.collision_enabled else [])

        self.solver.step(
            delta_time=(self.delta_time if delta_time is None else delta_time),
            targets=animated_positions,
        )

        simulated_positions = self.solver.positions

        matrices = reconstruct_chain_matrices(
            animated_matrices=animated_matrices,
            simulated_positions=simulated_positions,
            strength=self.settings.strength,
        )

        result: list[MMatrix] = []

        for index, matrix in enumerate(matrices):
            animated_matrix = animated_matrices[index]

            if not self.settings.simulate_rotate:
                matrix = set_matrix_position(
                    animated_matrix,
                    get_matrix_position(matrix),
                )

                # Translation-only output uses the particle's
                # position directly.
                position = (
                    animated_positions[index]
                    + (simulated_positions[index] - animated_positions[index])
                    * self.settings.strength
                )

                matrix = set_matrix_position(
                    matrix,
                    position,
                )

            if self.is_single_control and not self.settings.simulate_translate:
                matrix = set_matrix_position(
                    matrix,
                    animated_positions[index],
                )

            result.append(matrix)

        # Never output the virtual tip to the actual rig.
        return result[: len(self.transforms)]
