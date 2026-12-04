from yrig.control import set_override_color
from dataclasses import dataclass
from typing import Literal, cast

from maya import cmds

from yrig.component.workshop_modules.display_line import create_connection_curve
from yrig.component.workshop_modules.ik import (
    IKData,
    create_IK_rotate_plane,
    create_IK_single_chain,
)
from yrig.component.workshop_modules.module_shared import fkik_switch, module_prep, module_space
from yrig.component.workshop_modules.twist import create_twist
from yrig.control.core import Control, create_control
from yrig.joint import create_joint
from yrig.transform.constraint import matrix_constraint
from yrig.transform.utils import create_transform

from .stretch import build_stretchy_ik

Axis = Literal["X", "Y", "Z"]
ControlDirection = Literal["x", "y", "z", "-x", "-y", "-z"]


@dataclass
class LimbMoudleInfo:
    fk_root: Control
    ik_root: Control
    fk_ik_switch: str
    end_ik_hook: list
    ik_controls: list
    fk_controls: list
    ik_len: list
    ik_stretch_attr: str
    ik_joints: list
    fk_joints: list
    switch_joints: list
    bind_joints: list
    controls: list
    ik_main_handle: IKData
    ik_singlechain: IKData | None
    ik_len_joints: list
    fk_hook: str
    upper_sub_joints: list
    lower_sub_joints: list
    auto_pv_driven: str | None
    swing: str


class BipedLimb:
    def __init__(
        self,
        guides: list,
        control_color: tuple,
        fk_control_space: list,
        ik_root_control_space: list,
        ik_pv_control_space: list,
        ik_end_control_space: list,
        part: str = "leg",
        side: str = "L",
        parent: str = "rig",
        joint_parent: str = "ske",
        rig_size: float = 1.0,
        ik_end_control: bool = False,
        ikfk_blend: float = 1,
        ik_length: bool = False,
        split: str | None = "single_twist",
        fk_shape_twist: float = 0.0,
        fk_ctrl_shapes: str = "circle",
        ik_ctrl_shapes: str = "cube",
        pv_ctrl_shapes: str = "sphere",
        bendy_control_shape: str = "round_square",
        twist_count: int = 4,
        auto_pv_space: bool = False,
        twist_joints: bool = True,
        primary_axis: Axis = "X",
        secondary_axis: Axis = "Y",
    ):
        self.part: str = part
        self.side: str = side
        self.parent: str = parent
        self.rig_size: float = rig_size
        self.guides: list = guides
        self.ik_end_control = ik_end_control
        self.fk_control_space = fk_control_space
        self.ik_root_control_space = ik_root_control_space
        self.ik_pv_control_space = ik_pv_control_space
        self.ik_end_control_space = ik_end_control_space
        self.main_control_color = "Left" if self.side == "L" else "Right"
        self.ikfk_blend = ikfk_blend
        self.ik_length = ik_length
        self.joint_parent = joint_parent
        self.split = split
        self.fk_shape_twist = fk_shape_twist
        self.fk_ctrl_shapes = fk_ctrl_shapes
        self.ik_ctrl_shapes = ik_ctrl_shapes
        self.pv_ctrl_shapes = pv_ctrl_shapes
        self.bendy_control_shape = bendy_control_shape
        self.twist_count = twist_count
        self.auto_pv_space = auto_pv_space
        self.twist_joints = twist_joints
        self.primary_axis: Axis = primary_axis
        self.secondary_axis: Axis = secondary_axis
        self.control_color = control_color

        self.control_direction = cast(
            ControlDirection,
            self.primary_axis.lower(),
        )

    def build(self) -> LimbMoudleInfo:

        # module prep

        prep = module_prep(
            part=self.part, parent=self.parent, side=self.side, fkik=True, bendy=True
        )
        self.main_grp = prep.main_grp
        self.control_grp = prep.control_grp
        self.guts = prep.guts
        self.ik_control_grp = prep.ik_grp
        self.fk_control_grp = prep.fk_grp
        self.bend_control_grp = prep.bendy_grp

        self.controls = []
        self.bind_joints = []

        self.switch_joints = []
        jnt_par = self.guts

        # switch_joints
        for i, jnt in enumerate(self.guides):
            if not self.ik_end_control and i == len(self.guides) - 1:
                switch_jnt = create_joint(
                    name=f"switch_{jnt.descriptor}_solver",
                    transform=jnt.name,
                    parent=jnt_par,
                    connect=False,
                )
            else:
                switch_jnt = create_joint(
                    name=f"switch_{jnt.descriptor}",
                    transform=jnt.name,
                    parent=jnt_par,
                    connect=False,
                )
            self.switch_joints.append(switch_jnt)
            jnt_par = switch_jnt

        # fk_build

        self.fk_controls = []
        self.fk_joints = []

        jnt_par = self.guts
        ctrl_par = self.fk_control_grp
        for i, jnt in enumerate(self.guides):
            if not self.ik_end_control and i == len(self.guides) - 1:
                fk_jnt = create_joint(
                    name=f"FK_{jnt.descriptor}_solver",
                    transform=jnt.name,
                    parent=jnt_par,
                    connect=False,
                )
                self.fk_joints.append(fk_jnt)
                continue
            ctrl = create_control(
                name=f"FK_{jnt.descriptor}",
                parent=ctrl_par,
                transform=jnt.name,
                size=self.rig_size / 6,
                control_shape=self.fk_ctrl_shapes,
                direction=self.control_direction,
            )
            set_override_color(control=ctrl, color=self.control_color)

            fk_jnt = create_joint(
                name=f"FK_{jnt.descriptor}",
                transform=ctrl.transform,
                parent=jnt_par,
                connect=True,
            )

            self.fk_joints.append(fk_jnt)
            self.fk_controls.append(ctrl)
            self.controls.append(ctrl)
            jnt_par = fk_jnt
            ctrl_par = ctrl.transform
        fk_hook = self.fk_joints[-1]

        self.ik_joints = []
        self.ik_controls = []
        module_space(space_list=self.fk_control_space, control=self.fk_controls[0])
        jnt_par = self.guts

        # IK_build

        for i, jnt in enumerate(self.guides):
            jnt_name = jnt.descriptor
            if not self.ik_end_control and i == len(self.guides) - 1:
                jnt_name = f"{jnt.descriptor}_hook"
            ik_jnt = create_joint(
                name=f"IK_{jnt_name}",
                transform=jnt.name,
                parent=jnt_par,
                connect=False,
            )
            self.ik_joints.append(ik_jnt)
            jnt_par = ik_jnt

        self.ik_handle = create_IK_rotate_plane(
            name=f"{self.part}_{self.side}",
            start_joint=self.ik_joints[0],
            mid_joint=self.ik_joints[1],
            end_joint=self.ik_joints[2],
            auto_pv=True,
            pole_vector_guide="",
            mirror_pv=self.side == "R",
        )
        cmds.parent(self.ik_handle.handle, self.ik_handle.pole_vector, self.guts)
        self.ik_root_ctrl = create_control(
            name=f"IK_{self.guides[0].descriptor}",
            parent=self.ik_control_grp,
            transform=self.ik_handle.start_joint,
            size=self.rig_size / 8,
            control_shape=self.ik_ctrl_shapes,
            direction=self.control_direction,
        )
        set_override_color(control=self.ik_root_ctrl, color=self.control_color)
        module_space(space_list=self.ik_root_control_space, control=self.ik_root_ctrl)
        self.controls.append(self.ik_root_ctrl)
        self.ik_controls.append(self.ik_root_ctrl)

        # cmds.parentConstraint(self.ik_root_ctrl.transform, self.ik_handle.start_joint)
        matrix_constraint(self.ik_root_ctrl.transform, self.ik_handle.start_joint)

        self.ik_pv_ctrl = create_control(
            name=f"{self.part}_IK_PV_{self.side}",
            parent=self.ik_control_grp,
            transform=self.ik_handle.pole_vector,
            size=self.rig_size / 10,
            control_shape=self.pv_ctrl_shapes,
            direction=self.control_direction,
        )
        set_override_color(control=self.ik_pv_ctrl, color=self.control_color)

        if self.auto_pv_space:
            pv_driven = create_transform(
                name=f"{self.part}_IK_PV_{self.side}_auto_driven",
                transform=self.guides[2].name,
                parent=self.guts,
            )
            """for axis in ["X", "Y", "Z"]:
                cmds.setAttr(f'{pv_driven}.rotate{axis}', 0)
                cmds.setAttr(f'{pv_driven}.scale{axis}', 1)"""
            pv_space = [pv_driven, *self.ik_pv_control_space]
        else:
            pv_driven = None
            pv_space = self.ik_pv_control_space

        module_space(space_list=pv_space, control=self.ik_pv_ctrl)
        self.controls.append(self.ik_pv_ctrl)
        self.ik_controls.append(self.ik_pv_ctrl)
        matrix_constraint(self.ik_pv_ctrl.transform, self.ik_handle.pole_vector)

        if self.ik_end_control:
            self.ik_end_ctrl = create_control(
                name=f"IK_{self.guides[2].descriptor}",
                parent=self.ik_control_grp,
                transform=self.guides[2].name,
                size=self.rig_size / 8,
                control_shape=self.ik_ctrl_shapes,
                direction=self.control_direction,
            )
            cmds.parentConstraint(self.ik_end_ctrl.transform, self.ik_handle.handle)

            cmds.orientConstraint(
                self.ik_end_ctrl.transform, self.ik_joints[2], maintainOffset=True
            )  # REPLACE
            module_space(space_list=self.ik_end_control_space, control=self.ik_end_ctrl)
            self.controls.append(self.ik_end_ctrl)
            self.ik_controls.append(self.ik_end_ctrl)
            self.ik_hook = None
        else:
            self.ik_end_ctrl = create_control(
                name=f"IK_{self.part}_end_{self.side}",
                parent=self.ik_control_grp,
                transform=self.guides[2].name,
                size=self.rig_size / 8,
                control_shape=self.ik_ctrl_shapes,
                direction=self.control_direction,
            )
            cmds.parentConstraint(self.ik_end_ctrl.transform, self.ik_handle.handle)
            cmds.orientConstraint(
                self.ik_end_ctrl.transform, self.ik_joints[2], maintainOffset=True
            )  # REPLACE
            self.controls.append(self.ik_end_ctrl)
            self.ik_controls.append(self.ik_end_ctrl)
            cmds.hide(self.ik_end_ctrl.transform)
            self.ik_hook = self.ik_end_ctrl.transform

        set_override_color(control=self.ik_end_ctrl, color=self.control_color)

        # self.fkik_switch(controls=self.controls)
        self.FK_IK_Switch = fkik_switch(
            controls=self.controls,
            node_attr=self.main_grp,
            descriptor=self.part,
            fk_grp=self.fk_control_grp,
            ik_grp=self.ik_control_grp,
            fk_joints=self.fk_joints,
            ik_joints=self.ik_joints,
            switch_joints=self.switch_joints,
        )
        cmds.setAttr(self.FK_IK_Switch, self.ikfk_blend)  # type:ignore

        if self.ik_length:
            self.ik_len_joints = []
            jnt_par = self.guts
            for i, jnt in enumerate(self.guides):
                if i == 1:
                    pass
                else:
                    jnt_name = jnt.descriptor
                    ik_jnt = create_joint(
                        name=f"IK_len_{jnt_name}",
                        transform=jnt.name,
                        parent=jnt_par,
                        connect=False,
                    )
                    self.ik_len_joints.append(ik_jnt)
                    jnt_par = ik_jnt
            self.ik_len_chain = create_IK_single_chain(
                name=f"{self.part}_len_{self.side}",
                start_joint=self.ik_len_joints[0],
                end_joint=self.ik_len_joints[1],
            )
            cmds.parent(self.ik_len_chain.handle, self.guts)
            cmds.pointConstraint(self.ik_joints[0], self.ik_len_joints[0])
            ik_len = [self.ik_len_chain, self.ik_len_joints[0], self.ik_len_joints[1]]
        else:
            ik_len = []

        # stretch

        if not self.ik_end_control:
            end_pos_offset = create_transform(
                name=f"{self.guides[2].descriptor}_len_pos_offset",
                transform=self.guides[2].name,
                parent=self.guts,
            )
            end_pos_sdk = create_transform(
                name=f"{self.guides[2].descriptor}_len_pos_sdk",
                transform=self.guides[2].name,
                parent=end_pos_offset,
            )
            end_pos = create_transform(
                name=f"{self.guides[2].descriptor}_len_pos",
                transform=self.guides[2].name,
                parent=end_pos_sdk,
            )
            for attrs in [
                "rotateX",
                "rotateY",
                "rotateZ",
            ]:
                cmds.setAttr(f"{end_pos_offset}.{attrs}", 0)  # type:ignore
        else:
            end_pos = self.ik_end_ctrl.transform
            end_pos_offset = self.ik_end_ctrl.offset

            end_pos_sdk = create_transform(
                name=f"{self.guides[2].descriptor}_len_pos_sdk",
                transform=self.guides[2].name,
                parent=end_pos_offset,
            )
            cmds.parent(end_pos, end_pos_sdk)

        build_stretchy_ik(
            name=f"{self.guides[0].descriptor}",
            root_reference=self.ik_root_ctrl.transform,
            ik_control=end_pos,
            upper_joint=self.ik_joints[0],
            lower_joint=self.ik_joints[1],
            end_joint=self.ik_joints[2],
            stretch_attr="stretch",
            drive_length_joint=self.ik_length,
            len_joint=ik_len[2] if self.ik_length else "",  # type:ignore
        )

        jnt_par = self.joint_parent

        # bind chain
        for jnt in self.guides:
            bind_jnt = create_joint(
                name=f"{jnt.descriptor}",
                transform=jnt.name,
                parent=jnt_par,
                connect=False,
                dont_mirror=False,
            )
            self.bind_joints.append(bind_jnt)
            jnt_par = bind_jnt
            # constraint(drivers=[self.switch_joints[i]], driven=bind_jnt, parent=self.guts, constraint_type="parent")

        # --------------------------------------------------
        # Twist joints
        # --------------------------------------------------

        self.twists = []

        if self.twist_joints:
            for i in range(len(self.bind_joints) - 1):
                twist = create_twist(
                    start_driver=self.switch_joints[i],
                    end_driver=self.switch_joints[i + 1],
                    start_joint=self.bind_joints[i],
                    end_joint=self.bind_joints[i + 1],
                    twist_count=self.twist_count,
                    primary_axis="X",
                    cst_parent=self.guts,
                    mid_control=True,
                    control_parent=self.bend_control_grp,
                    rig_size=self.rig_size / 10,
                    control_shape=self.bendy_control_shape,
                )

                self.twists.append(twist)

        else:
            # Without twist joints, we still need to
            # constrain the bind joints to the switch chain.

            for switch_joint, bind_joint in zip(
                self.switch_joints,
                self.bind_joints,
                strict=True,
            ):
                matrix_constraint(switch_joint, bind_joint)

        if not self.ik_end_control:
            cmds.delete(self.bind_joints[-1])
            self.bind_joints.pop()

        pv_line = create_connection_curve(
            start=self.switch_joints[1],
            end=self.ik_pv_ctrl.transform,
            parent=self.ik_control_grp,
            name=f"{self.part}_{self.side}_pv_line",
        )

        mid = len(self.twists) // 2

        upper_twist_data = self.twists[:mid]
        lower_twist_data = self.twists[mid:]

        self.upper_twists = [joint for twist in upper_twist_data for joint in twist.twist_joints]

        self.lower_twists = [joint for twist in lower_twist_data for joint in twist.twist_joints]

        # --------------------------------------------------
        # Root swing joint
        # --------------------------------------------------

        self.swing_joint = create_joint(
            name=f"{self.part}_swing_{self.side}",
            transform=self.guides[0].name,
            parent=self.guts,
            connect=False,
        )

        # Static orientation reference.
        # Prevents the swing joint from inheriting root twist.
        swing_up = create_transform(
            name=f"{self.part}_swing_up_{self.side}",
            transform=self.guides[0].name,
            parent=self.guts,
        )

        # Match root translation.

        cmds.pointConstraint(self.switch_joints[0], self.swing_joint)

        # Determine the joint's primary direction.
        primary_sign = -1 if cmds.getAttr(f"{self.switch_joints[1]}.translateX") < 0 else 1

        # Aim toward the next joint, removing axial twist.
        cmds.aimConstraint(
            self.switch_joints[1],
            self.swing_joint,
            aimVector=(0, primary_sign, 0),
            upVector=(1, 0, 0),
            worldUpType="objectrotation",
            worldUpObject=swing_up,
            worldUpVector=(1, 0, 0),
            maintainOffset=False,
        )

        self.info = LimbMoudleInfo(
            fk_root=self.fk_controls[0],
            ik_root=self.ik_controls[0],
            fk_ik_switch=self.FK_IK_Switch,
            end_ik_hook=[self.ik_hook, self.ik_joints[-1], [end_pos, end_pos_sdk, end_pos_offset]],
            ik_controls=self.ik_controls,
            fk_controls=self.fk_controls,
            ik_len=ik_len,
            ik_stretch_attr=f"{end_pos}.stretch",
            fk_joints=self.fk_joints,
            ik_joints=self.ik_joints,
            switch_joints=self.switch_joints,
            bind_joints=self.bind_joints,
            controls=self.controls,
            ik_main_handle=self.ik_handle,
            ik_singlechain=self.ik_len_chain if self.ik_length else None,
            ik_len_joints=self.ik_len_joints if self.ik_length else [],
            fk_hook=fk_hook,
            upper_sub_joints=self.upper_twists,
            lower_sub_joints=self.lower_twists,
            auto_pv_driven=pv_driven,
            swing=self.swing_joint,
        )

        return self.info
