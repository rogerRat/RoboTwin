"""Single left Piper expert. Inherit the original terminal predicate."""
from copy import deepcopy
from ..._base_task import Base_Task
from ...utils import *
import sapien
import math
import glob
import numpy as np
from ...place_object_scale import place_object_scale
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class PlaceObjectScaleCenteredLeft(LeftTaskBase, place_object_scale):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("place_object_scale", [], min_success_rate=0.10)

    def play_once(self):
        self.arm_tag = ArmTag('left')
        self.move(self.grasp_actor(self.object, arm_tag=self.arm_tag))
        self.move(self.move_by_displacement(arm_tag=self.arm_tag, z=0.15))
        self.move(self.place_actor(self.object, arm_tag=self.arm_tag, target_pose=self.scale.get_functional_point(0), constrain='free', pre_dis=0.05, dis=0.005))
        self.info['info'] = {'{A}': f'072_electronicscale/base{self.scale_id}', '{B}': f'{self.selected_modelname}/base{self.selected_model_id}', '{a}': str(self.arm_tag)}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs) and self.right_arm_stationary()
