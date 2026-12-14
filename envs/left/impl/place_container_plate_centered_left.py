"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import sapien
from ...place_container_plate import place_container_plate
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class PlaceContainerPlateCenteredLeft(LeftTaskBase, place_container_plate):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("place_container_plate", [], min_success_rate=0.10)

    def play_once(self):
        container_pose = self.container.get_pose().p
        arm_tag = ArmTag('left')
        self.move(self.grasp_actor(self.container, arm_tag=arm_tag, contact_point_id=[0, 2][int(arm_tag == 'left')], pre_grasp_dis=0.1))
        self.move(self.move_by_displacement(arm_tag, z=0.1, move_axis='arm'))
        self.move(self.place_actor(self.container, target_pose=self.plate.get_functional_point(0), arm_tag=arm_tag, functional_point_id=0, pre_dis=0.12, dis=0.03))
        self.move(self.move_by_displacement(arm_tag, z=0.08, move_axis='arm'))
        self.info['info'] = {'{A}': f'003_plate/base{self.plate_id}', '{B}': f'{self.actor_name}/base{self.container_id}', '{a}': str(arm_tag)}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs) and self.right_arm_stationary()
