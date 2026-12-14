"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import sapien
import glob
from ...put_object_cabinet import put_object_cabinet
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class PutObjectCabinetCenteredLeft(LeftTaskBase, put_object_cabinet):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("put_object_cabinet", [], min_success_rate=0.10)

    def play_once(self):
        arm_tag = ArmTag('left')
        self.arm_tag = arm_tag
        self.origin_z = self.object.get_pose().p[2]
        self.move(self.grasp_actor(self.cabinet, arm_tag=arm_tag, pre_grasp_dis=0.05))
        for _ in range(4):
            self.move(self.move_by_displacement(arm_tag=arm_tag, y=-0.04))
        self.move(self.open_gripper(arm_tag))
        self.move(self.move_by_displacement(arm_tag, y=-0.06))
        self.move(self.back_to_origin(arm_tag))
        self.move(self.grasp_actor(self.object, arm_tag=arm_tag, pre_grasp_dis=0.1))
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.15))
        target_pose = self.cabinet.get_functional_point(0)
        self.move(self.place_actor(self.object, arm_tag=arm_tag, target_pose=target_pose, pre_dis=0.13, dis=0.1))
        self.info['info'] = {'{A}': f'{self.selected_modelname}/base{self.selected_model_id}', '{B}': f'036_cabinet/base{0}', '{a}': str(arm_tag), '{b}': str(arm_tag)}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs) and self.right_arm_stationary()
