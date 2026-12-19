"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import sapien
import math
from copy import deepcopy
import numpy as np
from ...place_fan import place_fan
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import CENTERED_WIDE_WORKSPACE, _manifest


class PlaceFanCenteredLeft(LeftTaskBase, place_fan):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("place_fan", [], min_success_rate=0.10)

    def load_actors(self):
        self.centered_fan_layout = True
        super().load_actors()
        fan_pose = self.fan.get_pose()
        pad_pose = self.pad.get_pose()
        self.left50_layout = {
            "fan_model_id": int(self.fan_id),
            "fan_pose": {
                "p": np.asarray(fan_pose.p, dtype=np.float64).round(6).tolist(),
                "q": np.asarray(fan_pose.q, dtype=np.float64).round(6).tolist(),
            },
            "pad_pose": {
                "p": np.asarray(pad_pose.p, dtype=np.float64).round(6).tolist(),
                "q": np.asarray(pad_pose.q, dtype=np.float64).round(6).tolist(),
            },
        }

    def play_once(self):
        arm_tag = ArmTag('left')
        self.move(self.grasp_actor(self.fan, arm_tag=arm_tag, pre_grasp_dis=0.05))
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.05))
        self.move(self.place_actor(self.fan, arm_tag=arm_tag, target_pose=self.target_pose, constrain='align', pre_dis=0.04, dis=0.005))
        self.info['info'] = {'{A}': f'099_fan/base{self.fan_id}', '{B}': self.color_name, '{a}': str(arm_tag)}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs)
