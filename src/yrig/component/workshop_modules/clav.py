from dataclasses import dataclass

from yrig.control import create_control, set_override_color
from yrig.control.core import Control
from yrig.joint import create_joint

from .guide.core import GuideInfo
from .module_shared import module_prep, module_space


@dataclass
class ModuleInfo:
    control: Control
    joint: str


class Clav:
    def __init__(
        self,
        guides: GuideInfo,
        control_color: tuple,
        control_space: list,
        part: str = "clav",
        side: str = "L",
        parent: str = "components",
        control_parent: str | None = None,
        rig_size: float = 1.0,
        joint_parent: str = "skel",
        control_shape: str = "circle",
        control_size: float = 1 / 4,
        control_rot: tuple = (0, 90, 0),
        control_offset: tuple = (0, 1 / 10, 0),
    ):
        self.part: str = part
        self.side: str = side
        self.parent: str = parent
        self.control_parent: str | None = control_parent
        self.rig_size: float = rig_size
        self.guides = guides
        self.joint_parent = joint_parent
        self.main_control_color = "Left" if self.side == "L" else "Right"
        self.control_space = control_space
        self.control_shape = control_shape
        self.control_size = control_size
        self.control_rot = control_rot
        self.control_offset = control_offset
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

        # controls
        self.clav_ctrl = create_control(
            name=f"{self.part}_{self.side}",
            parent=self.control_grp,
            transform=self.guides.name,
            size=self.rig_size * self.control_size,
            control_shape=self.control_shape,
            direction="x",
        )
        set_override_color(control=self.clav_ctrl, color=self.control_color)

        # joints

        module_space(control=self.clav_ctrl, space_list=self.control_space)

        self.clav_joint = create_joint(
            name=f"{self.part}_{self.side}",
            transform=self.clav_ctrl.transform,
            connect=True,
            parent=self.joint_parent,
            dont_mirror=False,
        )

        clav_info = ModuleInfo(control=self.clav_ctrl, joint=self.clav_joint)
        return clav_info
