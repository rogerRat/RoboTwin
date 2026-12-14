"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import sapien
import math
from ...open_laptop import open_laptop
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class OpenLaptopCenteredLeft(LeftTaskBase, open_laptop):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("open_laptop", [], min_success_rate=0.10)

    def play_once(self):
        face_prod = get_face_prod(self.laptop.get_pose().q, [1, 0, 0], [1, 0, 0])
        arm_tag = ArmTag('left')
        self.arm_tag = arm_tag
        self.move(self.grasp_actor(self.laptop, arm_tag=arm_tag, pre_grasp_dis=0.08, contact_point_id=0))
        for _ in range(15):
            self.move(self.grasp_actor(self.laptop, arm_tag=arm_tag, pre_grasp_dis=0.0, grasp_dis=0.0, contact_point_id=1))
            if not self.plan_success:
                break
            if self.check_success(target=0.5):
                break
        self.info['info'] = {'{A}': f'{self.model_name}/base{self.model_id}', '{a}': str(arm_tag)}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs) and self.right_arm_stationary()
