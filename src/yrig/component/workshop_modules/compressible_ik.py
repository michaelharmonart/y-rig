from dataclasses import dataclass

from maya import cmds

from yrig.component.workshop_modules.guide.core import GuideInfo
from yrig.component.workshop_modules.ik import (
    build_stretchy_single_chain_ik,
    create_IK_single_chain,
)
from yrig.control import create_control, set_override_color
from yrig.control.core import Control
from yrig.joint import create_joint

from .module_shared import fkik_switch, module_prep, module_space


@dataclass
class ModuleInfo:
    controls: list[Control]
    ik_controls: list[Control]
    fk_controls: list[Control]
    switch_joints: list[str]
    bind_joints: list[str]
    fk_joints: list[str]
    ik_joints: list[str]
    fkik_switch: str


class CompressableIK:
    def __init__(
        self,
        control_color: tuple,
        part: str = "chain",
        side: str = "M",
        parent: str = "components",
        control_parent: str | None = None,
        rig_size: float = 1.0,
        guides: list[GuideInfo] | None = None,
        joint_parent: str = "skel",
        ik_control_space: list | None = None,
        fk_control_space: list | None = None,
        main_control_shape: str = "circle",
        main_control_color: str | None = None,
        main_control_size_scale: float = 1 / 8,
        control_direction: str = "x",
    ):
        self.part: str = part
        self.side: str = side
        self.parent: str = parent
        self.control_parent: str | None = control_parent
        self.rig_size: float = rig_size
        self.guides: list = guides if guides is not None else []
        self.joint_parent = joint_parent
        self.ik_control_space = ik_control_space if ik_control_space is not None else []
        self.fk_control_space = fk_control_space if fk_control_space is not None else []
        self.main_control_shape = main_control_shape
        self.main_control_color = (
            main_control_color
            if main_control_color is not None
            else "Left"
            if self.side == "L"
            else "Right"
            if self.side == "R"
            else "Middle"
            if self.side == "M"
            else "MISC"
        )
        self.main_control_size_scale = main_control_size_scale
        self.control_direction = control_direction
        self.control_color = control_color

    # -------------------
    # Build steps
    # -------------------

    def build(self) -> ModuleInfo:

        # modeule prep work
        prep = module_prep(
            part=self.part, parent=self.parent, side=self.side, fkik=True, gut=True, bendy=False
        )
        self.main_grp = prep.main_grp
        self.control_grp = prep.control_grp
        self.guts = prep.guts
        self.fk_control_grp = prep.fk_grp
        self.ik_control_grp = prep.ik_grp
        fk_controls = []
        ik_controls = []
        controls = []
        switch_joints = []
        ik_joints = []
        fk_joints = []
        bind_joints = []

        # Switch Joints

        switch_par = self.guts
        for guide in self.guides:
            switch_jnt = create_joint(
                name=f"switch_{guide.descriptor}",
                transform=guide.name,
                parent=switch_par,
                connect=False,
            )
            switch_par = switch_jnt
            switch_joints.append(switch_jnt)

        # fk
        fk_ctrl_par = self.fk_control_grp
        fk_par = self.guts
        for guide in self.guides:
            fk_ctrl = create_control(
                name=f"fk_{guide.descriptor}",
                parent=fk_ctrl_par,
                transform=guide.name,
                size=self.rig_size,
                control_shape=self.main_control_shape,
                direction="x",
            )
            fk_jnt = create_joint(
                name=f"fk_{guide.descriptor}",
                transform=fk_ctrl.transform,
                parent=fk_par,
                connect=True,
            )
            fk_par = fk_jnt
            fk_joints.append(fk_jnt)
            fk_controls.append(fk_ctrl)
            controls.append(fk_ctrl)
            set_override_color(control=fk_ctrl, color=self.control_color)
            fk_ctrl_par = fk_ctrl.transform

        module_space(control=fk_controls[0], space_list=self.fk_control_space)

        # IK

        ik_par = self.guts

        for guide in self.guides:
            ik_jnt = create_joint(
                name=f"ik_{guide.descriptor}", transform=guide.name, parent=ik_par, connect=False
            )

            ik_par = ik_jnt
            ik_joints.append(ik_jnt)

        ik_solver = create_IK_single_chain(
            name=f"{self.part}_{self.side}",
            start_joint=ik_joints[0],
            end_joint=ik_joints[1],
        )

        cmds.parent(ik_solver.handle, self.guts)

        # Root control

        ik_root = create_control(
            name=f"ik_{self.guides[0].descriptor}",
            parent=self.ik_control_grp,
            transform=self.guides[0].name,
            size=self.rig_size,
            control_shape=self.main_control_shape,
            direction="x",
        )
        set_override_color(control=ik_root, color=self.control_color)

        cmds.parentConstraint(ik_root.transform, ik_joints[0])

        ik_controls.append(ik_root)
        controls.append(ik_root)

        module_space(
            control=ik_root,
            space_list=self.ik_control_space[::-1],
        )

        # End control

        ik_end = create_control(
            name=f"ik_{self.guides[1].descriptor}",
            parent=self.ik_control_grp,
            transform=self.guides[1].name,
            size=self.rig_size,
            control_shape=self.main_control_shape,
            direction="x",
        )
        set_override_color(control=ik_end, color=self.control_color)

        cmds.parentConstraint(ik_end.transform, ik_solver.handle)
        cmds.orientConstraint(ik_end.transform, ik_joints[1])

        ik_controls.append(ik_end)
        controls.append(ik_end)

        module_space(
            control=ik_end,
            space_list=self.ik_control_space,
        )

        # Stretch and compression

        stretch_ratio = build_stretchy_single_chain_ik(
            name=f"{self.part}_{self.side}",
            root_reference=ik_root.transform,
            ik_control=ik_end.transform,
            end_joint=ik_joints[1],
            default_stretch=0.5,
            default_compress=0.5,
            down_axis="X",
            scale_reference=self.parent,
        )

        fkik_switch_attr = fkik_switch(
            controls=controls,
            node_attr=self.main_grp,
            descriptor=self.part,
            fk_grp=self.fk_control_grp,
            ik_grp=self.ik_control_grp,
            fk_joints=fk_joints,
            ik_joints=ik_joints,
            switch_joints=switch_joints,
        )

        cmds.setAttr(fkik_switch_attr, 0)  # type:ignore

        bind_par = self.joint_parent
        for i, guide in enumerate(self.guides):
            bind_jnt = create_joint(
                name=f"{guide.descriptor}",
                transform=switch_joints[i],
                parent=bind_par,
                connect=True,
            )
            bind_par = bind_jnt
            bind_joints.append(bind_jnt)

        info = ModuleInfo(
            controls=controls,
            ik_controls=ik_controls,
            fk_controls=fk_controls,
            switch_joints=switch_joints,
            bind_joints=bind_joints,
            fk_joints=fk_joints,
            ik_joints=ik_joints,
            fkik_switch=fkik_switch_attr,
        )
        return info
