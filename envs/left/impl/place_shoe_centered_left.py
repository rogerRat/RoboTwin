"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import math
import sapien
from ...place_shoe import place_shoe
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class PlaceShoeCenteredLeft(LeftTaskBase, place_shoe):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("place_shoe", [], min_success_rate=0.10)

    def play_once(self):
        shoe_pose = self.shoe.get_pose().p
        arm_tag = ArmTag('left')
        self.move(self.grasp_actor(self.shoe, arm_tag=arm_tag, pre_grasp_dis=0.1, gripper_pos=0))
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.07))
        target_pose = self.target_block.get_functional_point(0)
        self.move(self.place_actor(self.shoe, arm_tag=arm_tag, target_pose=target_pose, functional_point_id=0, pre_dis=0.12, constrain='align'))
        self.move(self.open_gripper(arm_tag=arm_tag))
        self.info['info'] = {'{A}': f'041_shoe/base{self.shoe_id}', '{a}': str(arm_tag)}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs) and self.right_arm_stationary()
