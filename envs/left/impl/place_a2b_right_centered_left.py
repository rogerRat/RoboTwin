"""Single left Piper expert. Inherit the original terminal predicate."""
import glob
from ..._base_task import Base_Task
from ...utils import *
import sapien
import math
from ..._GLOBAL_CONFIGS import *
from copy import deepcopy
import numpy as np
from ...place_a2b_right import place_a2b_right
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class PlaceA2BRightCenteredLeft(LeftTaskBase, place_a2b_right):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("place_a2b_right", [], min_success_rate=0.10)

    def play_once(self):
        arm_tag = ArmTag('left')
        self.move(self.grasp_actor(self.object, arm_tag=arm_tag, pre_grasp_dis=0.1))
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.1, move_axis='arm'))
        target_pose = self.target_object.get_pose().p.tolist()
        target_pose[0] += 0.13
        self.move(self.place_actor(self.object, arm_tag=arm_tag, target_pose=target_pose))
        self.info['info'] = {'{A}': f'{self.selected_modelname_A}/base{self.selected_model_id_A}', '{B}': f'{self.selected_modelname_B}/base{self.selected_model_id_B}', '{a}': str(arm_tag)}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs) and self.right_arm_stationary()
