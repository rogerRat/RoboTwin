"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import sapien
from ...place_empty_cup import place_empty_cup
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class PlaceEmptyCupCenteredLeft(LeftTaskBase, place_empty_cup):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("place_empty_cup", [], min_success_rate=0.10)

    def play_once(self):
        cup_pose = self.cup.get_pose().p
        arm_tag = ArmTag('left')
        self.move(self.close_gripper(arm_tag, pos=0.6))
        self.move(self.grasp_actor(self.cup, arm_tag, pre_grasp_dis=0.1, contact_point_id=[0, 2][int(arm_tag == 'left')]))
        self.move(self.move_by_displacement(arm_tag, z=0.08, move_axis='arm'))
        target_pose = self.coaster.get_functional_point(0)
        self.move(self.place_actor(self.cup, arm_tag, target_pose=target_pose, functional_point_id=0, pre_dis=0.05))
        self.move(self.move_by_displacement(arm_tag, z=0.05, move_axis='arm'))
        self.info['info'] = {'{A}': '021_cup/base0', '{B}': '019_coaster/base0'}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs) and self.right_arm_stationary()
