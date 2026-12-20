"""Single-left-arm implementation of put_bottles_dustbin.

LEFT_TASK_DESIGN:
The source sorts bottles by side, uses the right arm for positive-x bottles,
and transfers those bottles to the left arm. The left-only expert handles all
three bottles sequentially and releases each at the source left-arm drop pose
above the same floor dustbin. Bottle models, y sampling, drop pose, and source
terminal predicate are preserved. The x range is symmetric around the
centered left base. Initialization settling holds only the left gripper.
"""

import numpy as np
import sapien
from ..._base_task import Base_Task
from ...put_bottles_dustbin import put_bottles_dustbin
from ...utils import *  # noqa: F401,F403
from ..left_task_base import LeftTaskBase, SceneInitRejectError
from ..left_task_manifests import _manifest


class PutBottlesDustbinCenteredLeft(LeftTaskBase, put_bottles_dustbin):
    """Drop three bottles into the floor dustbin with the left Piper only."""

    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("put_bottles_dustbin", [], min_success_rate=0.10)

    def setup_demo(self, **kwargs):
        return super().setup_demo(table_xy_bias=[0.3, 0], **kwargs)

    def load_actors(self):
        self.bottles = []
        self.bottles_data = []
        self.bottle_id = [1, 2, 3]
        self.bottle_num = 3
        sampled_xy = []
        for model_id in self.bottle_id:
            for _ in range(256):
                pose = rand_pose(
                    xlim=[-0.20, 0.20],
                    ylim=[0.03, 0.23],
                    rotate_rand=False,
                    qpos=[0.707, 0.707, 0, 0],
                )
                if all(float(np.sum((pose.p[:2] - xy) ** 2)) >= 0.0169 for xy in sampled_xy):
                    break
            else:
                raise SceneInitRejectError("could not sample three separated dustbin bottles")
            sampled_xy.append(np.asarray(pose.p[:2], dtype=np.float64))
            bottle = create_actor(
                self,
                pose,
                modelname="114_bottle",
                convex=True,
                model_id=model_id,
            )
            self.bottles.append(bottle)
            self.add_prohibit_area(bottle, padding=0.1)

        self.dustbin = create_actor(
            self.scene,
            pose=sapien.Pose([-0.45, 0, 0], [0.5, 0.5, 0.5, 0.5]),
            modelname="011_dustbin",
            convex=True,
            is_static=True,
        )
        self.prohibited_area.append([-0.2, -0.2, 0.2, -0.02])
        self.delay(2)
        self.right_middle_pose = [0, 0.0, 0.88, 0, 1, 0, 0]

    def delay(self, delay_time, save_freq=None):
        render_freq = self.render_freq
        self.render_freq = 0
        left_gripper_val = self.robot.get_left_gripper_val()
        try:
            for _ in range(delay_time):
                left_result = self.set_gripper(set_tag="left", left_pos=left_gripper_val)
                self.take_dense_action(
                    {
                        "left_arm": None,
                        "left_gripper": left_result,
                        "right_arm": None,
                        "right_gripper": None,
                    },
                    save_freq=save_freq,
                )
        finally:
            self.render_freq = render_freq

    def play_once(self):
        arm = ArmTag("left")
        left_end_pose = [-0.35, -0.1, 0.93, 0.65, -0.25, 0.25, 0.65]
        bottle_list = sorted(
            self.bottles,
            key=lambda actor: [actor.get_pose().p[0] > 0, actor.get_pose().p[1]],
        )
        for bottle in bottle_list:
            self.move(self.grasp_actor(bottle, arm_tag=arm, pre_grasp_dis=0.1))
            self.move(self.move_by_displacement(arm, z=0.1))
            self.move((arm, [Action(arm, "move", target_pose=left_end_pose)]))
            self.move(self.open_gripper(arm))

        self.info["info"] = {
            "{A}": "114_bottle/base1",
            "{B}": "114_bottle/base2",
            "{C}": "114_bottle/base3",
            "{D}": "011_dustbin/base0",
        }
        return self.info
