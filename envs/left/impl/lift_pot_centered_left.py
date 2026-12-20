"""Single-left-arm lift_pot expert.

LEFT_TASK_DESIGN:
Source behavior: both arms grasp separate pot contact points and lift together.
Single-arm behavior: the left arm grasps contact point 0 and lifts the pot.
The left-only completion predicate requires the pot to be upright and above
0.82 m, with the left TCP at contact point 0; the right contact requirement is
removed because the right arm is idle. Pot model, centered spawn band, lift
height, and upright requirement are preserved from the source task.
"""

from ..._base_task import Base_Task
from ...lift_pot import lift_pot
from ...utils import *  # noqa: F401,F403
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class LiftPotCenteredLeft(LeftTaskBase, lift_pot):
    """Perform the pot lift with the left Piper only."""

    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("lift_pot", [], min_success_rate=0.10)

    def play_once(self):
        arm = ArmTag("left")
        self.move(self.close_gripper(arm, pos=0.5))
        self.move(self.grasp_actor(
            self.pot, arm_tag=arm, pre_grasp_dis=0.035, contact_point_id=0
        ))
        self.move(self.move_by_displacement(
            arm, z=0.88 - float(self.pot.get_pose().p[2])
        ))
        self.info["info"] = {"{A}": f"{self.model_name}/base{self.model_id}"}
        return self.info

    def check_success(self):
        pot_pose = self.pot.get_pose()
        left_end = np.asarray(self.robot.get_left_tcp_pose()[:3], dtype=np.float64)
        left_grasp = np.asarray(self.pot.get_contact_point(0)[:3], dtype=np.float64)
        pot_dir = get_face_prod(pot_pose.q, [0, 0, 1], [0, 0, 1])
        return (
            pot_pose.p[2] > 0.82
            and float(np.linalg.norm(left_end - left_grasp)) < 0.03
            and pot_dir > 0.8
        )
