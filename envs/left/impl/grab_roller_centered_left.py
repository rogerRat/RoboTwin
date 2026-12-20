"""Single-left-arm grab_roller expert.

LEFT_TASK_DESIGN:
Source behavior: both arms grasp roller contacts 0 and 1 and lift together.
Single-arm behavior: the left arm grasps contact point 0 and lifts the roller.
The left-only completion predicate requires the left gripper to be closed and
roller height above 0.8 m; the right-gripper requirement is removed because
the right arm is idle. Source model choices, centered x sampling, y sampling,
rotation range, and 0.85 m lift target are preserved.
"""

from ..._base_task import Base_Task
from ...grab_roller import grab_roller
from ...utils import *  # noqa: F401,F403
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class GrabRollerCenteredLeft(LeftTaskBase, grab_roller):
    """Grasp and lift the roller with the left Piper only."""

    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("grab_roller", [], min_success_rate=0.10)

    def play_once(self):
        arm = ArmTag("left")
        self.move(self.grasp_actor(
            self.roller, arm_tag=arm, pre_grasp_dis=0.08, contact_point_id=0
        ))
        self.move(self.move_by_displacement(
            arm, z=0.85 - float(self.roller.get_pose().p[2])
        ))
        self.info["info"] = {"{A}": f"102_roller/base{self.model_id}"}
        return self.info

    def check_success(self):
        roller_z = float(self.roller.get_pose().p[2])
        return self.is_left_gripper_close() and roller_z > 0.8
