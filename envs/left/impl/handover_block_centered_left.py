"""Single-left-arm implementation of handover_block.

LEFT_TASK_DESIGN:
The source task hands the box from one arm to the other before placing it.
The left-only expert grasps and carries the box through the source middle pose,
then places it at the same target-box functional point without a handover.
The source terminal predicate is preserved. Box and target x/y sampling are
both centered on x=0 within a compact shared left-arm workspace.
"""

import numpy as np
from ..._base_task import Base_Task
from ...handover_block import handover_block
from ...utils import *  # noqa: F401,F403
from ..left_task_base import LeftTaskBase, SceneInitRejectError
from ..left_task_manifests import _manifest


class HandoverBlockCenteredLeft(LeftTaskBase, handover_block):
    """Move the handover box to its target with the left Piper only."""

    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("handover_block", [], min_success_rate=0.10)

    def load_actors(self):
        for _ in range(256):
            box_pose = rand_pose(
                xlim=[-0.15, 0.15],
                ylim=[-0.10, 0.12],
                zlim=[0.842],
                qpos=[0.981, 0, 0, 0.195],
                rotate_rand=True,
                rotate_lim=[0, 0, 0.2],
            )
            target_pose = rand_pose(
                xlim=[-0.15, 0.15],
                ylim=[-0.15, 0.15],
            )
            if float(np.linalg.norm(box_pose.p[:2] - target_pose.p[:2])) >= 0.18:
                break
        else:
            raise SceneInitRejectError("could not sample a separated handover_block layout")
        self.box = create_box(
            scene=self,
            pose=box_pose,
            half_size=(0.03, 0.03, 0.1),
            color=(1, 0, 0),
            name="box",
            boxtype="long",
        )
        self.target_box = create_box(
            scene=self,
            pose=target_pose,
            half_size=(0.05, 0.05, 0.005),
            color=(0, 0, 1),
            name="target_box",
            is_static=True,
        )
        self.add_prohibit_area(self.box, padding=0.1)
        self.add_prohibit_area(self.target_box, padding=0.1)
        self.block_middle_pose = [0, 0.0, 0.9, 0, 1, 0, 0]

    def play_once(self):
        arm = ArmTag("left")
        self.move(self.grasp_actor(
            self.box,
            arm_tag=arm,
            pre_grasp_dis=0.07,
            grasp_dis=0.0,
            contact_point_id=[0, 1, 2, 3],
        ))
        self.move(self.move_by_displacement(arm, z=0.1))
        self.move(self.place_actor(
            self.box,
            target_pose=self.block_middle_pose,
            arm_tag=arm,
            functional_point_id=0,
            pre_dis=0.0,
            dis=0.0,
            is_open=False,
            constrain="free",
        ))
        self.move(self.place_actor(
            self.box,
            target_pose=self.target_box.get_functional_point(1, "pose"),
            arm_tag=arm,
            functional_point_id=0,
            pre_dis=0.05,
            dis=0.0,
            constrain="align",
            pre_dis_axis="fp",
            is_open=True,
        ))
        self.info["info"] = {"{A}": "box", "{B}": "target_box"}
        return self.info
