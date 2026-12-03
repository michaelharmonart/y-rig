from dataclasses import dataclass

from maya import cmds

from yrig.component.workshop_modules.biped_limb.core import LimbMoudleInfo
from yrig.control import create_control
from yrig.control.core import Control
from yrig.joint import create_joint
from yrig.transform import matrix_constraint

from .guide.core import GuideInfo
from .module_shared import fkik_switch, module_prep, module_space


@dataclass
class ModuleInfo:
    fk_control: Control
    ik_control: Control
    switch: str
    joint: str


class Hand:
    def __init__(
        self,
        arm_info: LimbMoudleInfo,
        guides: GuideInfo,
        joint_parent: str,
        part: str = "hand",
        side: str = "L",
        parent: str = "components",
        control_parent: str | None = None,
        rig_size: float = 1.0,
        fk_control_space: list | None = None,
        ik_control_space: list | None = None,
        ik_hook: list | None = None,
        fkik_switch_attr: str = "",
        fk_hook: str = "",
        ik_control_shape: str = "round_square",
        ik_offset_shape: str = "triangle",
        fk_control_shape: str = "circle",
        prop_shape: str = "cube",
        fk_control_size: float = 1 / 6,
        ik_control_size: float = 1 / 4,
        ik_offset_size: float = 1 / 16,
        prop_control_size: float = 1 / 32,
        ik_offset_position: tuple[float, float, float] = (0.0, 0.0, -0.4),
        prop_position: tuple[float, float, float] = (0.1, 0.0, 0.0),
        control_direction: str = "y",
        fk_control_name: str | None = None,
        ik_control_name: str | None = None,
        ik_offset_name: str | None = None,
        prop_control_name: str | None = None,
        main_control_color: str | None = None,
        sub_control_color: str | None = None,
        auto_pv_angle_range: tuple[float, float] = (-90.0, 90.0),
        auto_pv_distance: float = 0.1,
    ):
        self.arm_info = arm_info
        self.guides = guides
        self.joint_parent = joint_parent
        self.part = part
        self.side = side
        self.parent = parent
        self.control_parent = control_parent
        self.rig_size = rig_size
        self.fk_control_space = fk_control_space if fk_control_space is not None else []
        self.ik_control_space = ik_control_space if ik_control_space is not None else []
        self.ik_hook = ik_hook if ik_hook is not None else []
        self.fkik_switch_attr = fkik_switch_attr
        self.fk_hook = fk_hook
        self.ik_control_shape = ik_control_shape
        self.ik_offset_shape = ik_offset_shape
        self.fk_control_shape = fk_control_shape
        self.prop_shape = prop_shape
        self.fk_control_size = fk_control_size
        self.ik_control_size = ik_control_size
        self.ik_offset_size = ik_offset_size
        self.prop_control_size = prop_control_size
        self.ik_offset_position = ik_offset_position
        self.prop_position = prop_position
        self.control_direction = control_direction
        self.fk_control_name = fk_control_name or f"FK_{part}_{side}"
        self.ik_control_name = ik_control_name or f"IK_{part}_{side}"
        self.ik_offset_name = ik_offset_name or f"IK_{part}_off_{side}"
        self.prop_control_name = prop_control_name or f"prop_{side}"
        self.main_control_color = main_control_color or ("Left" if side == "L" else "Right")
        self.sub_control_color = sub_control_color or ("SubLeft" if side == "L" else "SubRight")
        self.auto_pv_angle_range = auto_pv_angle_range
        self.auto_pv_distance = auto_pv_distance

    @classmethod
    def preview(cls, part: str, side: str, guides: list[str], settings: dict) -> dict:
        if not guides:
            return {"controls": [], "joints": [], "output_control": None, "output_joint": None}
        fk = settings.get("fk_control_name") or f"FK_{part}_{side}"
        ik = settings.get("ik_control_name") or f"IK_{part}_{side}"
        ik_off = settings.get("ik_offset_name") or f"IK_{part}_off_{side}"
        prop = settings.get("prop_control_name") or f"prop_{side}"
        joints = [f"def_{part}_{side}_jnt"]
        controls = [f"{name}_ctrl" for name in (fk, ik, ik_off, prop)]
        return {
            "controls": controls,
            "joints": joints,
            "output_control": controls[2],
            "output_joint": joints[0],
        }

    def build(self) -> ModuleInfo:
        prep = module_prep(part=self.part, parent=self.parent, side=self.side, fkik=True, gut=True)
        self.main_grp = prep.main_grp
        self.control_grp = prep.control_grp
        self.guts = prep.guts
        self.ik_control_grp = prep.ik_grp
        self.fk_control_grp = prep.fk_grp

        self.controls = []
        self.switch_joints = []
        switch_jnt = create_joint(
            name=f"switch_{self.part}_{self.side}",
            transform=self.guides.name,
            parent=self.guts,
            connect=False,
        )
        self.switch_joints.append(switch_jnt)

        self.fk_controls = []
        self.fk_joints = []
        fk_ctrl = create_control(
            name=self.fk_control_name,
            parent=self.fk_control_grp,
            transform=self.guides.name,
            size=self.rig_size * self.fk_control_size,
            control_shape=self.fk_control_shape,
        )
        fk_jnt = create_joint(
            name=f"FK_{self.part}_{self.side}",
            transform=fk_ctrl.transform,
            parent=self.guts,
        )
        matrix_constraint(source_transform=fk_ctrl.transform, constrain_transform=self.fk_hook)
        # constraint(drivers=[fk_ctrl.transform], driven=self.fk_hook)
        self.fk_controls.append(fk_ctrl)
        self.fk_joints.append(fk_jnt)
        self.controls.append(fk_ctrl.transform)
        module_space(space_list=self.fk_control_space, control=fk_ctrl)

        self.ik_joints = []
        self.ik_controls = []
        ik_jnt = create_joint(
            name=f"IK_{self.part}_{self.side}",
            transform=self.guides.name,
            parent=self.guts,
            connect=False,
        )
        self.ik_joints.append(ik_jnt)
        self.ik_hand_piv = create_control(
            name=self.ik_control_name,
            parent=self.ik_control_grp,
            transform=self.guides.name,
            size=self.rig_size * self.ik_control_size,
            control_shape=self.ik_control_shape,
        )
        self.ik_controls.append(self.ik_hand_piv)
        self.controls.append(self.ik_hand_piv)
        self.ik_hand = create_control(
            name=self.ik_offset_name,
            parent=self.ik_hand_piv.transform,
            transform=self.guides.name,
            size=self.rig_size * self.ik_offset_size,
            control_shape=self.ik_offset_shape,
        )
        self.ik_controls.append(self.ik_hand)
        self.controls.append(self.ik_hand)
        module_space(space_list=self.ik_control_space, control=self.ik_hand_piv)

        self.FK_IK_Switch = fkik_switch(
            controls=self.controls,
            node_attr=self.main_grp,
            descriptor=self.part,
            fk_grp=self.fk_control_grp,
            ik_grp=self.ik_control_grp,
            fk_joints=self.fk_joints,
            ik_joints=self.ik_joints,
            switch_joints=self.switch_joints,
            connect_switch_attr=self.fkik_switch_attr,
        )

        self.prop = create_control(
            name=self.prop_control_name,
            parent=self.control_grp,
            transform=self.guides.name,
            size=self.rig_size * self.prop_control_size,
            control_shape=self.prop_shape,
        )
        matrix_constraint(
            source_transform=self.switch_joints[0], constrain_transform=self.prop.offset
        )

        self.controls.append(self.prop)

        matrix_constraint(self.ik_hand.transform, self.ik_hook[0])
        matrix_constraint(self.ik_hook[1], self.ik_joints[0])
        matrix_constraint(self.ik_hand.transform, self.ik_hook[2][-1])
        cmds.addAttr(
            self.ik_hand.transform, longName="stretch", proxy=f"{self.ik_hook[2][0]}.stretch"
        )

        self.bind_jnt = create_joint(
            name=f"def_{self.part}_{self.side}",
            transform=self.switch_joints[0],
            parent=self.joint_parent,
            connect=True,
        )

        return ModuleInfo(
            fk_control=self.fk_controls[0],
            ik_control=self.ik_controls[1],
            switch=self.switch_joints[0],
            joint=self.bind_jnt,
        )
