from dataclasses import dataclass

from maya import cmds

from yrig.control import create_control, set_override_color
from yrig.control.core import Control
from yrig.joint import create_joint
from yrig.skin.split.tag import tag_for_weight_split
from yrig.transform import create_transform

from .module_shared import module_prep, module_space


@dataclass
class ModuleInfo:
    control: list[Control]
    joint: list[str]


class Finger:
    def __init__(
        self,
        control_color: tuple,
        part: str = "chain",
        side: str = "M",
        parent: str = "components",
        control_parent: str | None = None,
        rig_size: float = 1.0,
        guides: list | None = None,
        joint_parent: str = "skel",
        control_space: list | None = None,
        main_control_shape: str = "circle",
        main_control_color: str | None = None,
        roll_control_shape: str = "circle",
        roll_control_color: str | None = None,
        roll: bool = True,
        driver_name: str = "curl",
        main_control_size_scale: float = 1 / 32,
        roll_control_size_scale: float = 1 / 64,
        roll_control_offset_scale: float = -1 / 16,
        control_direction: str = "x",
        split_weights: bool = False,
    ):
        self.part: str = part
        self.side: str = side
        self.parent: str = parent
        self.control_parent: str | None = control_parent
        self.rig_size: float = rig_size
        self.guides: list = guides if guides is not None else []
        self.joint_parent = joint_parent
        self.control_space = control_space if control_space is not None else []
        self.roll = roll
        self.main_control_shape = main_control_shape
        self.roll_control_shape = roll_control_shape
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
        self.roll_control_color = (
            roll_control_color
            if roll_control_color is not None
            else "SubLeft"
            if self.side == "L"
            else "SubRight"
            if self.side == "R"
            else "SubMiddle"
            if self.side == "M"
            else "MISC"
        )
        self.driver_name = driver_name
        self.main_control_size_scale = main_control_size_scale
        self.roll_control_size_scale = roll_control_size_scale
        self.roll_control_offset_scale = roll_control_offset_scale
        self.control_direction = control_direction
        self.split_weights = split_weights
        self.control_color = control_color

    # -------------------
    # Build steps
    # -------------------

    def build(self) -> ModuleInfo:

        # modeule prep work
        prep = module_prep(part=self.part, parent=self.parent, side=self.side, fkik=False, gut=True)
        self.main_grp = prep.main_grp
        self.control_grp = prep.control_grp
        self.guts = prep.guts
        self.chain_ctrls = []
        self.chain_joints = []

        if self.roll:
            self.roll_ctrl = create_control(
                name=f"{self.part}_{self.driver_name}_{self.side}",
                parent=self.control_grp,
                transform=self.guides[0].name,
                size=self.rig_size * self.roll_control_size_scale,
                control_shape=self.roll_control_shape,
                direction="x",
            )
            set_override_color(control=self.roll_ctrl, color=self.control_color)
            module_space(control=self.roll_ctrl, space_list=self.control_space)

        jnt_par = self.joint_parent
        ctrl_par = self.control_grp

        for i, guide in enumerate(self.guides):
            # controls
            ctrl = create_control(
                name=guide.descriptor,
                parent=ctrl_par,
                transform=guide.name,
                size=self.rig_size * self.main_control_size_scale,
                control_shape=self.main_control_shape,
                direction="x",
            )
            set_override_color(control=ctrl, color=self.control_color)
            sdk = create_transform(
                name=f"{guide.descriptor}_SDK", parent=ctrl.offset, transform=ctrl.transform
            )
            cmds.parent(ctrl.transform, sdk)
            self.chain_ctrls.append(ctrl)
            if self.roll:
                cmds.connectAttr(f"{self.roll_ctrl.transform}.rotateZ", f"{sdk}.rotateZ")
                if i == 0:
                    cmds.connectAttr(f"{self.roll_ctrl.transform}.rotateX", f"{sdk}.rotateX")
                    cmds.connectAttr(f"{self.roll_ctrl.transform}.rotateY", f"{sdk}.rotateY")
            # joints
            joint = create_joint(
                name=f"{guide.descriptor}",
                transform=ctrl.transform,
                connect=True,
                parent=jnt_par,
                dont_mirror=False,
            )
            self.chain_joints.append(joint)
            jnt_par = joint
            ctrl_par = ctrl.transform

        module_space(control=self.chain_ctrls[0], space_list=self.control_space)
        if self.split_weights:
            tag_for_weight_split(influence=self.chain_joints[0], split_influences=self.chain_joints)

        chain_info = ModuleInfo(control=self.chain_ctrls, joint=self.chain_joints)
        return chain_info
