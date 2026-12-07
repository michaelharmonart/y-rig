from dataclasses import dataclass

from maya import cmds

from yrig.control import create_control
from yrig.control.core import Control
from yrig.joint import create_joint
from yrig.maya_api.node import MultiplyDivideNode
from yrig.skin.split.tag import tag_for_weight_split
from yrig.transform.utils import create_transform, get_distance_between

from .guide.core import GuideInfo, SplineGuideInfo
from .guide.curve import GuideCurve
from .ik import build_spline_controls, create_IK_spline
from .module_shared import create_module_switch, module_prep, module_space


@dataclass
class ModuleInfo:
    control: list[Control]
    joint: list[str]
    switch_joints: list[str]


class Neck:
    def __init__(
        self,
        guides: SplineGuideInfo,
        part: str = "neck",
        side: str = "M",
        parent: str = "components",
        control_parent: str | None = None,
        rig_size: float = 1.0,
        joint_parent: str = "skel",
        control_space: list | None = None,
        simple_fk: bool = False,
        divisions: int = 4,
        roll_control_name: str = "autohead",
        roll_control_shape: str = "round_square",
        main_control_shape: str = "circle",
        roll_control_size_scale: float = 0.2,
        main_control_size_scale: float = 0.125,
        roll_shape_offset_scale: float = 1.5,
        roll_shape_rotation: tuple[float, float, float] = (90, 0, 0),
        control_direction: str = "y",
        follow_divisor: float = 10.0,
    ):
        self.part: str = part
        self.side: str = side
        self.parent: str = parent
        self.control_parent: str | None = control_parent
        self.rig_size: float = rig_size
        self.guides = guides
        self.joint_parent = joint_parent
        self.simple_fk = simple_fk
        if divisions < 1:
            raise ValueError("Neck divisions must be at least 1")
        if follow_divisor == 0:
            raise ValueError("follow_divisor must be non-zero")
        self.divisions = divisions + 1
        self.roll_control_name = roll_control_name
        self.roll_control_shape = roll_control_shape
        self.main_control_shape = main_control_shape
        self.roll_control_size_scale = roll_control_size_scale
        self.main_control_size_scale = main_control_size_scale
        self.roll_shape_offset_scale = roll_shape_offset_scale
        self.roll_shape_rotation = roll_shape_rotation
        self.control_direction = control_direction
        self.follow_divisor = follow_divisor
        if self.side == "M":
            self.main_control_color = "Middle"
            self.sub_control_color = "SubMiddle"
        elif self.side == "L":
            self.main_control_color = "Left"
            self.sub_control_color = "SubLeft"
        else:
            self.main_control_color = "Right"
            self.sub_control_color = "SubRight"
        self.control_space = control_space if control_space is not None else []

    def align_guides(self, guide_01: GuideInfo, guide_02: GuideInfo, flip_y: bool = False) -> None:
        if guide_01.pos[2] > guide_02.pos[2]:
            mod = -1
        else:
            mod = 1
        ymod = -1 if flip_y else 1

        aim = cmds.aimConstraint(
            guide_02.name,
            guide_01.name,
            aimVector=(0, 1 * ymod, 0),  # Primary / aim axis = +X
            upVector=(0, 0, -1 * mod),  # Up axis = +Y
            worldUpType="vector",
            worldUpVector=(0, 1, 0),
            maintainOffset=False,
        )

        cmds.delete(aim)  # type:ignore

    # -------------------
    # Build steps
    # -------------------

    def build(self) -> ModuleInfo:

        # modeule prep work
        prep = module_prep(part=self.part, parent=self.parent, side=self.side, fkik=True, gut=True)
        self.main_grp = prep.main_grp
        self.control_grp = prep.control_grp
        self.guts = prep.guts
        self.fk_grp = prep.fk_grp
        self.ik_grp = prep.ik_grp

        self.controls = []
        self.bind_joints = []
        self.switch_joints = []
        self.fk_joints = []
        self.ik_joints = []

        defjnt_par = self.joint_parent
        control_par = self.fk_grp

        guide_names = []

        offset = get_distance_between(self.guides.lower.name, self.guides.upper.name)

        # switch joints ### & bind joints

        for i in range(self.divisions):
            guide_names.append(f"{self.part}_{self.side}_{i + 1:02d}")

        self.curve = GuideCurve(
            curve=self.guides.curve.name,
            resample_amount=self.divisions,
            output_names=guide_names,
            ignore_handles=True,
            align_normals=False,
            primary_axis="+y",
        )

        jnt_par = self.guts

        for i, guide in enumerate(self.curve.locator_list):
            if guide == self.curve.locator_list[-1]:
                self.align_guides(
                    guide_01=guide, guide_02=self.curve.locator_list[i - 1], flip_y=True
                )
                break
            else:
                self.align_guides(guide_01=guide, guide_02=self.curve.locator_list[i + 1])

            jnt = create_joint(
                name=f"switch_{guide.descriptor}",
                transform=guide.name,
                parent=jnt_par,
                connect=False,
            )
            self.switch_joints.append(jnt)
            jnt_par = jnt

            defjnt = create_joint(
                name=f"def_{guide.descriptor}",
                transform=guide.name,
                parent=defjnt_par,
                connect=False,
            )
            self.bind_joints.append(defjnt)
            defjnt_par = defjnt

            cmds.parentConstraint(jnt, defjnt)

        # fk build ###

        self.roll_ctrl = create_control(
            name=f"{self.roll_control_name}_{self.side}",
            parent=self.fk_grp,
            transform=self.guides.lower.name,
            size=self.rig_size * self.roll_control_size_scale,
            control_shape=self.roll_control_shape,
        )

        mult = (self.divisions / 2) / self.follow_divisor

        for attrs in ["X", "Y", "Z"]:
            cmds.setAttr(f"{self.roll_ctrl.offset}.rotate{attrs}", 0)  # type:ignore
        module_space(control=self.roll_ctrl, space_list=[self.control_space])
        self.rot_mult = MultiplyDivideNode.create(name="neck_rot_mult")
        self.trans_mult = MultiplyDivideNode.create(name="neck_trans_mult")
        # The original computed multiplier becomes an editable rig-time parameter.

        rot_follow = cmds.addAttr(
            self.roll_ctrl.transform,
            longName=f"{self.part}_{self.side}_rotation_follow",
            keyable=True,
            defaultValue=mult,
        )
        trans_follow = cmds.addAttr(
            self.roll_ctrl.transform,
            longName=f"{self.part}_{self.side}_translation_follow",
            keyable=True,
            defaultValue=mult,
        )

        for axis in "xyz":
            # Both follow attributes drive all three multiplier components.
            getattr(self.rot_mult.input2, axis).connect_from(rot_follow)
            getattr(self.trans_mult.input2, axis).connect_from(trans_follow)
        self.rot_mult.input1.connect_from(f"{self.roll_ctrl.transform}.rotate")
        self.trans_mult.input1.connect_from(f"{self.roll_ctrl.transform}.translate")

        jnt_par = self.guts

        for guide in self.curve.locator_list:
            if guide == self.curve.locator_list[-1]:
                break

            # controls
            ctrl = create_control(
                name=f"fk_{guide.descriptor}",
                parent=control_par,
                transform=guide.name,
                size=self.rig_size * self.main_control_size_scale,
                control_shape=self.main_control_shape,
            )
            sdk = create_transform(
                f"fk_{guide.descriptor}_sdk", transform=ctrl.offset, parent=ctrl.offset
            )
            self.controls.append(ctrl)
            control_par = ctrl.transform

            self.rot_mult.output.connect_to(f"{sdk}.rotate")
            self.trans_mult.output.connect_to(f"{sdk}.translate")

            jnt = create_joint(
                name=f"fk_{guide.descriptor}",
                transform=ctrl.transform,
                parent=jnt_par,
            )
            self.fk_joints.append(jnt)
            jnt_par = jnt

        module_space(control=self.controls[0], space_list=self.control_space)

        # ik ###

        jnt_par = create_transform(
            name=f"{self.part}_{self.side}_ik_joints_offset_grp", parent=self.guts
        )

        cmds.parentConstraint(self.control_space[0], jnt_par)

        for guide in self.curve.locator_list:
            if guide == self.curve.locator_list[-1]:
                break

            jnt = create_joint(
                name=f"ik_{guide.descriptor}",
                transform=guide.name,
                parent=jnt_par,
                connect=False,
            )
            self.ik_joints.append(jnt)
            jnt_par = jnt

        self.ik = create_IK_spline(
            name=f"{self.part}_{self.side}_ik",
            start_joint=self.ik_joints[0],
            end_joint=self.ik_joints[-1],
            curve=self.guides.curve.name,
            duplicate_curve=True,
            curve_parent=self.guts,
            cv_count=3,
        )

        spline_controls = build_spline_controls(
            name=f"ik_{self.part}_{self.side}",
            ik=self.ik,
            parent=self.ik_grp,
            guts=self.guts,
            control_size=self.rig_size * self.main_control_size_scale,
            control_space=self.control_space,
        )

        cmds.parent(self.ik.handle, self.guts)

        # switch ###

        self.spine_switch = create_module_switch(
            driven=self.switch_joints,
            drivers={
                "fk": {"joints": self.fk_joints, "visibility": [self.fk_grp]},
                "ik": {"joints": self.ik_joints, "visibility": [self.ik_grp]},
            },
            node_attr=self.main_grp,
            descriptor=f"{self.part}_{self.side}",
        )

        for control in [control.transform for control in spline_controls.controls]:
            cmds.addAttr(control, longName="FK_IK_Switch", proxy=self.spine_switch)  # type:ignore
        for control in [control.transform for control in self.controls]:
            cmds.addAttr(control, longName="FK_IK_Switch", proxy=self.spine_switch)  # type:ignore

        cmds.delete(self.curve.group)

        tag_for_weight_split(
            influence=self.bind_joints[0],  # <-- your SOURCE joint (must already exist)
            split_influences=self.bind_joints,  # <-- the ones you just created
        )

        neck_info = ModuleInfo(
            control=self.controls, joint=self.bind_joints, switch_joints=self.switch_joints
        )
        return neck_info
