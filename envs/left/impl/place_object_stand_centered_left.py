"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import sapien
import math
import glob
from copy import deepcopy
from ...place_object_stand import place_object_stand
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class PlaceObjectStandCenteredLeft(LeftTaskBase, place_object_stand):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("place_object_stand", [], min_success_rate=0.10)

    def play_once(self):
        arm_tag = ArmTag('left')
        self.move(self.grasp_actor(self.object, arm_tag=arm_tag, pre_grasp_dis=0.1))
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.06))
        displaystand_pose = self.displaystand.get_functional_point(0)
        self.move(self.place_actor(self.object, arm_tag=arm_tag, target_pose=displaystand_pose, constrain='free', pre_dis=0.07))
        self.info['info'] = {'{A}': f'{self.selected_modelname}/base{self.selected_model_id}', '{B}': f'074_displaystand/base{self.displaystand_id}', '{a}': str(arm_tag)}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs) and self.right_arm_stationary()
