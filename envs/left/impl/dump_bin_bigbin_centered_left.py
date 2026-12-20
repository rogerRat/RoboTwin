"""Single-left-arm dump_bin_bigbin expert.

LEFT_TASK_DESIGN:
Source behavior: negative-x table bins are shaken by the left arm; positive-x
bins are moved by the right arm to the middle and handed to the left arm.
Single-arm behavior: the left arm directly grasps contact point 1 for every
source-sampled bin position and uses the existing left-arm lift and pour
sequence. The source scene sampling, pour actions, delay, and success predicate
are preserved. The delay holds the left gripper at its current value and sends
no command to the idle right arm.
"""

from ..._base_task import Base_Task
from ...dump_bin_bigbin import dump_bin_bigbin
from ...utils import *  # noqa: F401,F403
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class DumpBinBigbinCenteredLeft(LeftTaskBase, dump_bin_bigbin):
    """Shake the table bin with the left Piper only."""

    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("dump_bin_bigbin", [], min_success_rate=0.10)

    def setup_demo(self, **kwargs):
        return super().setup_demo(table_xy_bias=[0.3, 0], **kwargs)

    def play_once(self):
        arm = ArmTag("left")
        self.move(self.grasp_actor(
            self.deskbin, arm_tag=arm, pre_grasp_dis=0.08, contact_point_id=1
        ))
        self.move(self.move_by_displacement(arm, z=0.08, move_axis="arm"))
        for _ in range(3):
            self.move(self.pour_actions)
        self.delay(6)
        self.info["info"] = {"{A}": f"063_tabletrashbin/base{self.deskbin_id}"}
        return self.info

    def delay(self, delay_time, save_freq=None):
        render_freq = self.render_freq
        self.render_freq = 0
        left_gripper_val = self.robot.get_left_gripper_val()
        try:
            for _ in range(delay_time):
                left_result = self.set_gripper(
                    set_tag="left", left_pos=left_gripper_val
                )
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
