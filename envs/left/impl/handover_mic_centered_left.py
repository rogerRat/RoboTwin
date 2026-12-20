"""Single-left-arm implementation of handover_mic.

LEFT_TASK_DESIGN:
The source moves the microphone between two arms and checks the receiving
hand at the middle pose. The left-only expert grasps the microphone with the
left arm and holds its functional point at the original middle pose. Sampling
is symmetric about x=0. Completion checks microphone contact, a closed left
gripper, and the source height threshold; no handover-side tag or right-gripper
state is required.
"""

import numpy as np
from ..._base_task import Base_Task
from ..._GLOBAL_CONFIGS import GRASP_DIRECTION_DIC
from ...handover_mic import handover_mic
from ...utils import *  # noqa: F401,F403
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class HandoverMicCenteredLeft(LeftTaskBase, handover_mic):
    """Raise and present the microphone with the left Piper only."""

    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("handover_mic", [], min_success_rate=0.10)

    def load_actors(self):
        microphone_pose = rand_pose(
            xlim=[-0.20, 0.20],
            ylim=[-0.05, 0.0],
            qpos=[0.707, 0.707, 0, 0],
            rotate_rand=False,
        )
        self.microphone_id = int(np.random.choice([0, 4, 5]))
        self.microphone = create_actor(
            scene=self.scene,
            pose=microphone_pose,
            modelname="018_microphone",
            convex=True,
            model_id=self.microphone_id,
        )
        self.add_prohibit_area(self.microphone, padding=0.07)
        self.handover_middle_pose = [0, -0.05, 0.98, 0, 1, 0, 0]

    def play_once(self):
        arm = ArmTag("left")
        self.move(self.grasp_actor(
            self.microphone,
            arm_tag=arm,
            contact_point_id=list(range(16)),
            pre_grasp_dis=0.1,
        ))
        self.move(self.move_by_displacement(
            arm,
            z=0.12,
            quat=GRASP_DIRECTION_DIC["front_right"],
            move_axis="arm",
        ))
        self.move(self.place_actor(
            self.microphone,
            arm_tag=arm,
            target_pose=self.handover_middle_pose,
            functional_point_id=0,
            pre_dis=0.0,
            dis=0.0,
            is_open=False,
            constrain="free",
        ))
        self.info["info"] = {
            "{A}": f"018_microphone/base{self.microphone_id}",
            "{a}": "left",
        }
        return self.info

    def check_success(self):
        microphone_pose = self.microphone.get_functional_point(0)
        contact = self.get_gripper_actor_contact_position("018_microphone")
        if len(contact) == 0:
            return False
        return self.is_left_gripper_close() and microphone_pose[2] > 0.92
