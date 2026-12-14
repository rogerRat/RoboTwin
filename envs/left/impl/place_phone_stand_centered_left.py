"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import sapien
from copy import deepcopy
from ...place_phone_stand import place_phone_stand
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class PlacePhoneStandCenteredLeft(LeftTaskBase, place_phone_stand):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("place_phone_stand", [], min_success_rate=0.10)

    def play_once(self):
        arm_tag = ArmTag('left')
        self.move(self.grasp_actor(self.phone, arm_tag=arm_tag, pre_grasp_dis=0.08))
        stand_func_pose = self.stand.get_functional_point(0)
        self.move(self.place_actor(self.phone, arm_tag=arm_tag, target_pose=stand_func_pose, functional_point_id=0, dis=0, constrain='align'))
        self.info['info'] = {'{A}': f'077_phone/base{self.phone_id}', '{B}': f'078_phonestand/base{self.stand_id}', '{a}': str(arm_tag)}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs) and self.right_arm_stationary()
