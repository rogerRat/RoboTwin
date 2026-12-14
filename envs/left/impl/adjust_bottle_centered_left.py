"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import sapien
import math
from ...adjust_bottle import adjust_bottle
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class AdjustBottleCenteredLeft(LeftTaskBase, adjust_bottle):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("adjust_bottle", [], min_success_rate=0.10)

    def load_actors(self):
        super().load_actors()
        # Preserve both signed targets and the original 0.9 m height test.
        self.left_target_pose[:3] = [-0.19, -0.08, 0.94]
        self.right_target_pose[:3] = [0.19, -0.08, 0.94]

    def play_once(self):
        arm_tag = ArmTag('left')
        target_pose = self.right_target_pose if self.qpose_tag == 1 else self.left_target_pose
        self.move(self.grasp_actor(self.bottle, arm_tag=arm_tag, pre_grasp_dis=0.1))
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.10, move_axis='world'))
        self.move(self.place_actor(self.bottle, target_pose=target_pose, arm_tag=arm_tag, functional_point_id=0, pre_dis=0.0, is_open=False))
        self.info['info'] = {'{A}': f'001_bottle/base{self.model_id}', '{a}': str(arm_tag)}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs) and self.right_arm_stationary()
