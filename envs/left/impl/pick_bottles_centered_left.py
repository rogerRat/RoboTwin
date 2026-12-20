"""Sequential left-only experts for both two-bottle pickup tasks.

LEFT_TASK_DESIGN:
Source behavior: the two bottles are picked and held in parallel by both arms.
Single-arm behavior: the left arm places bottle 1 at its original target and
releases it, then picks and places bottle 2 at its original target. This keeps
both objects and their original target poses and source success predicates.
The only initializer change is that pick_dual_bottles opens only the left
instead of both grippers. Each placement releases the bottle so one left arm
can handle the second bottle.
"""

from ..._base_task import Base_Task
from ...pick_diverse_bottles import pick_diverse_bottles
from ...pick_dual_bottles import pick_dual_bottles
from ...utils import *  # noqa: F401,F403
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


def _play_sequential_bottle_pair(task):
    arm = ArmTag("left")
    for actor, target_pose in (
        (task.bottle1, task.left_target_pose),
        (task.bottle2, task.right_target_pose),
    ):
        task.move(task.grasp_actor(actor, arm_tag=arm, pre_grasp_dis=0.08))
        task.move(task.move_by_displacement(arm_tag=arm, z=0.1))
        task.move(task.place_actor(
            actor,
            target_pose=target_pose,
            arm_tag=arm,
            functional_point_id=0,
            pre_dis=0.0,
            dis=0.0,
            is_open=True,
        ))
        task.move(task.move_by_displacement(arm_tag=arm, z=0.1))
    bottle1_id = int(getattr(task, "bottle1_id", 13))
    bottle2_id = int(getattr(task, "bottle2_id", 16))
    task.info["info"] = {
        "{A}": f"001_bottle/base{bottle1_id}",
        "{B}": f"001_bottle/base{bottle2_id}",
    }
    return task.info


class PickDiverseBottlesCenteredLeft(LeftTaskBase, pick_diverse_bottles):
    """Place two randomized bottle models sequentially with the left Piper."""

    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("pick_diverse_bottles", [], min_success_rate=0.10)

    def play_once(self):
        return _play_sequential_bottle_pair(self)


class PickDualBottlesCenteredLeft(LeftTaskBase, pick_dual_bottles):
    """Place the source fixed bottle pair sequentially with the left Piper."""

    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("pick_dual_bottles", [], min_success_rate=0.10)

    def together_open_gripper(self, save_freq=-1, left_pos=1, right_pos=1):
        left_result = self.set_gripper(set_tag="left", left_pos=left_pos)
        control_seq = {
            "left_arm": None,
            "left_gripper": left_result,
            "right_arm": None,
            "right_gripper": None,
        }
        self.take_dense_action(control_seq, save_freq=save_freq)

    def play_once(self):
        return _play_sequential_bottle_pair(self)
