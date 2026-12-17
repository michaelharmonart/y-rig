from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from . import FootGuides

from dataclasses import dataclass

from maya import cmds

from yrig.control import create_control
from yrig.control.core import Control
from yrig.maya_api.node import AddDLNode, ConditionNode, MultiplyDivideNode, RemapValueNode
from yrig.transform.utils import create_transform


@dataclass
class RollInfo:
    up_driver: str
    down_driver: str
    roll_ctrl: Control
    twist_ctrl: Control
    roll_grp: str
    height_calc: str
    pivot_transforms: list[str]


class Roll:
    def __init__(
        self,
        joints: list,
        guides: FootGuides,
        part: str = "roll",
        side: str = "l",
        parent: str = "components",
        control_parent: str | None = None,
        rig_size: float = 1.0,
        roll_size: float = 1 / 8,
        twist_size: float = 1 / 8,
        parent_part: str = "foot",
        roll_shape: str = "sphere",
        twist_shape: str = "roll",
        default_roll_angle: float = 70.0,
    ):
        self.part: str = part
        self.side: str = side
        self.parent: str = parent
        self.control_parent: str | None = control_parent
        self.rig_size: float = rig_size
        self.joints: list = joints
        self.main_control_color = "SubLeft" if self.side == "L" else "SubRight"
        self.guides = guides
        self.roll_size = roll_size
        self.twist_size = twist_size
        self.parent_part = parent_part
        self.roll_shape = roll_shape
        self.twist_shape = twist_shape
        self.default_roll_angle = default_roll_angle

    # -------------------
    # Build steps
    # -------------------

    def build(self) -> RollInfo:
        roll_tforms = []
        roll_group = create_transform(
            name=f"roll_{self.side}_grp",
            transform=self.guides.true_ball.name,
        )
        roll_tforms.append(roll_group)

        roll_ctrls = []
        self.smart_roll = create_control(
            name=f"{self.parent_part}_roll_{self.side}",
            parent=roll_group,
            transform=self.guides.true_foot.name,
            size=self.rig_size * self.roll_size,
            control_shape=self.roll_shape,
            direction="y",
        )
        roll_ctrls.append(self.smart_roll)

        cmds.transformLimits(
            self.smart_roll.transform,
            rz=(-45, 45),  # type:ignore
            erz=(True, True),  # type:ignore
        )

        # lock_tag(object=self.smart_roll.transform, rotate=(False, True, False), hide_tag=True)

        self.smart_twist = create_control(
            name=f"{self.parent_part}_twist_{self.side}",
            parent=roll_group,
            transform=self.guides.true_ball.name,
            size=self.rig_size * self.twist_size,
            control_shape=self.twist_shape,
            direction="y",
        )
        roll_ctrls.append(self.smart_twist)

        # lock_tag(
        #    object=self.smart_twist.transform,
        #    translate=(False, False, False),
        #    rotate=(True, False, True),
        #    hide_tag=True,
        # )

        for attr in [
            "roll_twist",
            "roll_sway",
            "roll_angle",
            "bank_width",
        ]:
            cmds.addAttr(
                self.smart_roll.transform, longName=attr, attributeType="double", keyable=True
            )

        cmds.addAttr(
            self.smart_roll.transform, longName=f"{self.side}_bank_sensitivity", defaultValue=1
        )
        dev_bank = f"{self.smart_roll.transform}.{self.side}_bank_sensitivity"

        cmds.setAttr(f"{self.smart_roll.transform}.roll_angle", self.default_roll_angle)  # type:ignore

        roll_center = create_transform(
            name=f"roll_{self.side}_center", transform=self.guides.true_ball.name
        )
        roll_tforms.append(roll_center)

        parent = roll_center
        back_tforms = []
        for guide in [
            self.guides.true_toe,
            self.guides.true_ball,
            self.guides.true_heel,
            self.guides.true_foot,
        ]:
            tform = create_transform(name=f"{guide.name}_back", transform=guide.name, parent=parent)
            parent = tform
            back_tforms.append(tform)
            roll_tforms.append(tform)

        # senstivity_mult

        sensitivty = MultiplyDivideNode.create(name=f"roll_{self.side}_md")
        sensitivty.input1.z.connect_from(f"{self.smart_roll.transform}.roll_angle")
        sensitivty.input2.z.set(-1)
        sensitivty.input1.x.connect_from(f"{self.smart_roll.transform}.rotateZ")
        sensitivty.input2.x.connect_from(dev_bank)

        # toe_tip_roll

        toe_tip_remap = RemapValueNode.create(name=f"toe_roll_{self.side}_remap")
        toe_tip_adl = AddDLNode.create(name=f"toe_roll_{self.side}_adl")
        toe_tip_adl.input_1.set(90)
        toe_tip_adl.input_2.connect_from(f"{self.smart_roll.transform}.roll_angle")
        toe_tip_remap.input_max.connect_from(toe_tip_adl.output)
        toe_tip_remap.input_min.connect_from(f"{self.smart_roll.transform}.roll_angle")
        toe_tip_remap.output_min.set(0)
        toe_tip_remap.output_max.set(90)
        toe_tip_remap.output.connect_to(f"{back_tforms[0]}.rotateX")
        toe_tip_remap.input_value.connect_from(f"{self.smart_roll.transform}.rotateX")

        # ball_roll

        ball_adl = AddDLNode.create(name=f"ball_roll_{self.side}_adl")
        ball_remap1 = RemapValueNode.create(name=f"ball_roll1_{self.side}_remap")
        ball_remap2 = RemapValueNode.create(name=f"ball_roll2_{self.side}_remap")

        ball_remap1.input_value.connect_from(f"{self.smart_roll.transform}.rotateX")
        ball_remap1.input_max.connect_from(f"{self.smart_roll.transform}.roll_angle")
        ball_remap1.output_max.connect_from(f"{self.smart_roll.transform}.roll_angle")

        ball_remap2.input_min.connect_from(f"{self.smart_roll.transform}.roll_angle")
        ball_remap2.input_max.connect_from(toe_tip_adl.output)
        ball_remap2.output_max.connect_from(sensitivty.output.z)
        ball_remap2.input_value.connect_from(f"{self.smart_roll.transform}.rotateX")

        ball_adl.input_1.connect_from(ball_remap1.output)
        ball_adl.input_2.connect_from(ball_remap2.output)
        ball_adl.output.connect_to(f"{back_tforms[1]}.rotateX")

        # heel_roll

        heel_remap = RemapValueNode.create(name=f"heel_roll_{self.side}_remap")
        heel_remap.input_max.set(-90)
        heel_remap.output_max.set(-90)
        heel_remap.input_value.connect_from(f"{self.smart_roll.transform}.rotateX")
        heel_remap.output.connect_to(f"{back_tforms[2]}.rotateX")

        front_tforms = []
        parent = roll_center
        for guide in [
            self.guides.true_heel,
            self.guides.true_toe,
            self.guides.true_ball,
        ]:
            tform = create_transform(
                name=f"{guide.name}_front", transform=guide.name, parent=parent
            )
            parent = tform
            front_tforms.append(tform)
            roll_tforms.append(tform)

        for axis in ["X", "Y", "Z"]:
            cmds.connectAttr(f"{back_tforms[2]}.rotate{axis}", f"{front_tforms[0]}.rotate{axis}")
            cmds.connectAttr(f"{back_tforms[0]}.rotate{axis}", f"{front_tforms[1]}.rotate{axis}")

        # bank_and roll_pivot
        twist_main = create_transform(
            name=f"{self.guides.true_ball.name}_twist",
            transform=self.guides.true_ball.name,
            parent=roll_group,
        )
        roll_tforms.append(twist_main)
        # twist_offset = create_transform(name=f"{self.guides.true_ball.name}_twist_offset", transform=self.guides.true_ball.name, parent=twist_main)

        bank_main = create_transform(
            name=f"{self.guides.true_ball.name}_bank_main",
            transform=self.guides.true_ball.name,
            parent=roll_group,
        )
        roll_tforms.append(bank_main)
        bank_twist_offset = create_transform(
            name=f"{self.guides.true_ball.name}_bank_twist_offset",
            transform=self.guides.true_ball.name,
            parent=bank_main,
        )
        roll_tforms.append(bank_twist_offset)

        # cmds.parentConstraint(twist_main, bank_main)

        inbank_main = create_transform(
            name=f"{self.guides.true_inbank.name}_main",
            transform=self.guides.true_inbank.name,
            parent=twist_main,
        )
        roll_tforms.append(inbank_main)
        inbank_offset = create_transform(
            name=f"{self.guides.true_inbank.name}_offset",
            transform=self.guides.true_ball.name,
            parent=inbank_main,
        )
        roll_tforms.append(inbank_offset)
        outbank_main = create_transform(
            name=f"{self.guides.true_outbank.name}_main",
            transform=self.guides.true_outbank.name,
            parent=twist_main,
        )
        roll_tforms.append(outbank_main)
        outbank_offset = create_transform(
            name=f"{self.guides.true_outbank.name}_offset",
            transform=self.guides.true_ball.name,
            parent=outbank_main,
        )
        roll_tforms.append(outbank_offset)

        constraint = cmds.parentConstraint(outbank_offset, inbank_offset, bank_main)
        weight_attrs = cmds.parentConstraint(
            constraint[0],  # type:ignore
            query=True,
            weightAliasList=True,
        )

        twist_inverse = MultiplyDivideNode.create(name=f"twist_inverse_{self.side}_md")
        twist_inverse.input1.connect_from(f"{twist_main}.translate")
        twist_inverse.input2.set((-1, -1, -1))
        twist_inverse.output.connect_to(f"{bank_twist_offset}.translate")

        bank_width = (
            abs(cmds.getAttr(f"{inbank_main}.translateX"))
            + abs(cmds.getAttr(f"{outbank_main}.translateX"))
        ) / 2
        bank_width_mult = MultiplyDivideNode.create(name=f"bank_width_{self.side}_md")
        cmds.setAttr(f"{self.smart_roll.transform}.bank_width", bank_width)
        bank_width_mult.input1.x.connect_from(f"{self.smart_roll.transform}.bank_width")
        bank_width_mult.input1.y.connect_from(f"{self.smart_roll.transform}.bank_width")
        bank_width_mult.input2.x.set(-1)

        bank_neg = RemapValueNode.create(name=f"bank_neg_{self.side}_remap")
        bank_neg.input_value.connect_from(sensitivty.output.x)
        bank_neg.input_max.set(-90)
        bank_neg.output_max.set(-90)

        bank_pos = RemapValueNode.create(name=f"bank_pos_{self.side}_remap")
        bank_pos.input_value.connect_from(sensitivty.output.x)
        bank_pos.input_max.set(90)
        bank_pos.output_max.set(90)
        bank_condition = ConditionNode.create(name=f"bank_{self.side}_condition")
        bank_condition.operation.set(3)
        bank_condition.first_term.connect_from(sensitivty.output.x)
        bank_condition.color_if_true.set((1, 0, 0))
        bank_condition.color_if_false.set((0, 1, 0))

        if self.guides.neg == "inner":
            cmds.connectAttr(f"{bank_width_mult.output.x}", f"{inbank_main}.translateX")
            cmds.connectAttr(f"{bank_width_mult.output.y}", f"{inbank_offset}.translateX")
            cmds.connectAttr(f"{bank_width_mult.output.y}", f"{outbank_main}.translateX")
            cmds.connectAttr(f"{bank_width_mult.output.x}", f"{outbank_offset}.translateX")
            bank_pos.output.connect_to(f"{inbank_main}.rotateZ")
            bank_neg.output.connect_to(f"{outbank_main}.rotateZ")
            bank_condition.out_color.g.connect_to(f"{constraint[0]}.{weight_attrs[0]}")  # type:ignore
            bank_condition.out_color.r.connect_to(f"{constraint[0]}.{weight_attrs[1]}")  # type:ignore

        else:
            cmds.connectAttr(f"{bank_width_mult.output.y}", f"{inbank_main}.translateX")
            cmds.connectAttr(f"{bank_width_mult.output.x}", f"{inbank_offset}.translateX")
            cmds.connectAttr(f"{bank_width_mult.output.x}", f"{outbank_main}.translateX")
            cmds.connectAttr(f"{bank_width_mult.output.y}", f"{outbank_offset}.translateX")
            bank_neg.output.connect_to(f"{inbank_main}.rotateZ")
            bank_pos.output.connect_to(f"{outbank_main}.rotateZ")
            bank_condition.out_color.r.connect_to(f"{constraint[0]}.{weight_attrs[0]}")  # type:ignore
            bank_condition.out_color.g.connect_to(f"{constraint[0]}.{weight_attrs[1]}")  # type:ignore

        cmds.parent(roll_center, bank_twist_offset)
        # --------------------------------------------------
        # Foot roll height difference (local arc only)
        # --------------------------------------------------

        # Both references use the same parent space.
        # This avoids measuring the leg's stretch movement.
        height_rest = create_transform(
            name=f"roll_{self.side}_height_rest",
            transform=self.guides.true_foot.name,
            parent=bank_twist_offset,
        )

        # Compose the local roll chain.
        # Do not use worldMatrix here.
        height_matrix = cmds.createNode(
            "multMatrix",
            name=f"roll_{self.side}_height_matrix",
        )

        roll_chain = [
            *reversed(back_tforms),
            roll_center,
        ]

        for index, transform in enumerate(roll_chain):
            cmds.connectAttr(
                f"{transform}.matrix",
                f"{height_matrix}.matrixIn[{index}]",
            )

        current_dm = cmds.createNode(
            "decomposeMatrix",
            name=f"roll_{self.side}_height_current_dm",
        )

        cmds.connectAttr(
            f"{height_matrix}.matrixSum",
            f"{current_dm}.inputMatrix",
        )

        rest_dm = cmds.createNode(
            "decomposeMatrix",
            name=f"roll_{self.side}_height_rest_dm",
        )

        cmds.connectAttr(
            f"{height_rest}.matrix",
            f"{rest_dm}.inputMatrix",
        )

        height_diff = cmds.createNode(
            "plusMinusAverage",
            name=f"roll_{self.side}_height_diff_pma",
        )

        cmds.setAttr(
            f"{height_diff}.operation",
            2,  # Subtract #type:ignore
        )

        cmds.connectAttr(
            f"{current_dm}.outputTranslateY",
            f"{height_diff}.input1D[0]",
        )

        cmds.connectAttr(
            f"{rest_dm}.outputTranslateY",
            f"{height_diff}.input1D[1]",
        )

        cmds.addAttr(
            self.smart_roll.transform,
            longName="height_difference",
            attributeType="double",
            keyable=False,
        )

        cmds.setAttr(
            f"{self.smart_roll.transform}.height_difference",
            channelBox=True,
        )

        cmds.connectAttr(
            f"{height_diff}.output1D",
            f"{self.smart_roll.transform}.height_difference",
        )

        roll_tforms.append(height_rest)

        roll_tforms.append(height_rest)

        cmds.connectAttr(f"{self.smart_twist}.translate", f"{twist_main}.translate")
        cmds.connectAttr(f"{self.smart_twist}.rotate", f"{twist_main}.rotate")

        # bank_ref

        bank_in = create_control(
            name=f"bank_in_ref_{self.side}",
            parent=inbank_main,
            transform=inbank_main,
            size=self.rig_size / 32,
            control_shape="locator",
            direction="y",
        )

        bank_out = create_control(
            name=f"bank_out_ref_{self.side}",
            parent=outbank_main,
            transform=outbank_main,
            size=self.rig_size / 32,
            control_shape="locator",
            direction="y",
        )

        info = RollInfo(
            up_driver=back_tforms[-1],
            down_driver=front_tforms[-1],
            roll_grp=roll_group,
            roll_ctrl=self.smart_roll,
            twist_ctrl=self.smart_twist,
            height_calc=f"{self.smart_roll.transform}.height_difference",
            pivot_transforms=roll_tforms,
        )
        return info
