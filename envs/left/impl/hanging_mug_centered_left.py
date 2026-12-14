"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import numpy as np
from ..._GLOBAL_CONFIGS import *
from ...hanging_mug import hanging_mug
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class HangingMugCenteredLeft(LeftTaskBase, hanging_mug):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("hanging_mug_centered", [], min_success_rate=0.10)

    def play_once(self):
        grasp_arm_tag = ArmTag('left')
        hang_arm_tag = ArmTag('left')
        self.move(self.grasp_actor(self.mug, arm_tag=grasp_arm_tag, pre_grasp_dis=0.05))
        self.move(self.move_by_displacement(arm_tag=grasp_arm_tag, z=0.08))
        self.move(self.place_actor(self.mug, arm_tag=grasp_arm_tag, target_pose=self.middle_pos, pre_dis=0.05, dis=0.0, constrain='free'))
        self.move(self.move_by_displacement(arm_tag=grasp_arm_tag, z=0.1))
        self.move(self.back_to_origin(grasp_arm_tag))
        self.move(self.grasp_actor(self.mug, arm_tag=hang_arm_tag, pre_grasp_dis=0.05))
        self.move(self.move_by_displacement(arm_tag=hang_arm_tag, z=0.1, quat=GRASP_DIRECTION_DIC['front']))
        target_pose = self.rack.get_functional_point(0)
        self.move(self.place_actor(self.mug, arm_tag=hang_arm_tag, target_pose=target_pose, functional_point_id=0, constrain='align', pre_dis=0.05, dis=-0.05, pre_dis_axis='fp'))
        self.move(self.move_by_displacement(arm_tag=hang_arm_tag, z=0.1, move_axis='arm'))
        self.info['info'] = {'{A}': f'039_mug/base{self.mug_id}', '{B}': '040_rack/base0'}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs) and self.right_arm_stationary()
