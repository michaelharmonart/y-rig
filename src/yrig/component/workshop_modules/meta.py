from dataclasses import dataclass

from yrig.control import create_control, set_override_color
from yrig.control.core import Control
from yrig.joint import create_joint
from yrig.maya_api.node import BlendColorsNode
from yrig.transform import create_transform
from yrig.transform.utils import rotation_blend

from .module_shared import module_prep, module_space


@dataclass
class ModuleInfo:
    control: list[Control]
    joint: list[str]


class Metacarpal:
    def __init__(
        self,
        control_color: tuple,
        part: str = "metacarpal",
        side: str = "M",
        parent: str = "components",
        control_parent: str | None = None,
        rig_size: float = 1.0,
        guides: list | None = None,
        joint_parent: str = "skel",
        control_space: list | None = None,
        roll: bool = True,
        control_size: float = 1 / 32,
        control_shape: str = "circle",
        roll_control_size: float = 1 / 32,
        roll_control_shape: str = "circle",
        roll_control_offset: tuple[float, float, float] = (-1 / 16, 0.0, 0.0),
        roll_control_name: str = "expresion",
        control_direction: str = "x",
        main_control_color: str | None = None,
        sub_control_color: str | None = None,
    ):
        self.part = part
        self.side = side
        self.parent = parent
        self.control_parent = control_parent
        self.rig_size = rig_size
        self.guides = guides if guides is not None else []
        self.joint_parent = joint_parent
        self.control_space = control_space if control_space is not None else []
        self.roll = roll
        self.control_size = control_size
        self.control_shape = control_shape
        self.roll_control_size = roll_control_size
        self.roll_control_shape = roll_control_shape
        self.roll_control_offset = roll_control_offset
        self.roll_control_name = roll_control_name
        self.control_direction = control_direction
        self.main_control_color = main_control_color or ("Left" if side == "L" else "Right")
        self.sub_control_color = sub_control_color or ("SubLeft" if side == "L" else "SubRight")
        self.control_color = control_color

    def build(self) -> ModuleInfo:
        prep = module_prep(part=self.part, parent=self.parent, side=self.side, fkik=False, gut=True)
        self.main_grp = prep.main_grp
        self.control_grp = prep.control_grp
        self.guts = prep.guts
        self.metacarpal_ctrls = []
        self.metacarpal_joints = []

        weights: list[float] = []
        if self.roll:
            self.roll_ctrl = create_control(
                name=f"{self.part}_{self.roll_control_name}_{self.side}",
                parent=self.control_grp,
                transform=self.guides[0].name,
                size=self.rig_size * self.roll_control_size,
                control_shape=self.roll_control_shape,
                direction="x",
            )
            set_override_color(control=self.roll_ctrl, color=self.control_color)
            weights = (
                [i / (len(self.guides) - 1) for i in range(len(self.guides))]
                if len(self.guides) > 1
                else [1.0]
            )
            weights.reverse()
            module_space(control=self.roll_ctrl, space_list=self.control_space)

        for i, guide in enumerate(self.guides):
            ctrl = create_control(
                name=guide.descriptor,
                parent=self.control_grp,
                transform=guide.name,
                size=self.rig_size * self.control_size,
                control_shape=self.control_shape,
                direction="x",
            )
            set_override_color(control=ctrl, color=self.control_color)
            sdk = create_transform(
                name=f"{guide.descriptor}_SDK", parent=ctrl.offset, transform=ctrl.transform
            )
            self.metacarpal_ctrls.append(ctrl)

            if self.roll and i != 0:
                rotation_blend(
                    name=f"{ctrl.transform}_meta",
                    tfrom01=self.roll_ctrl.transform,
                    tform02=sdk,
                    weight=weights[i],
                    attr=True,
                )
                translate_blend = BlendColorsNode.create(name=f"{ctrl.transform}_meta_BC")
                translate_blend.color2.connect_from(f"{self.roll_ctrl.transform}.translate")
                translate_blend.blender.set(weights[i])
                translate_blend.output.connect_to(f"{sdk}.translate")

            joint = create_joint(
                name=f"{guide.descriptor}",
                transform=ctrl.transform,
                connect=True,
                parent=self.joint_parent,
                dont_mirror=False,
            )
            self.metacarpal_joints.append(joint)
            module_space(control=ctrl, space_list=self.control_space)

        return ModuleInfo(control=self.metacarpal_ctrls, joint=self.metacarpal_joints)
