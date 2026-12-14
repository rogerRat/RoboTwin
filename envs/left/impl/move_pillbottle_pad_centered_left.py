"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import sapien
import math
from ..._GLOBAL_CONFIGS import *
from copy import deepcopy
from ...move_pillbottle_pad import move_pillbottle_pad
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class MovePillbottlePadCenteredLeft(LeftTaskBase, move_pillbottle_pad):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("move_pillbottle_pad", [], min_success_rate=0.10)

    def play_once(self):
        arm_tag = ArmTag('left')
        self.move(self.grasp_actor(self.pillbottle, arm_tag=arm_tag, pre_grasp_dis=0.06, gripper_pos=0))
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.05))
        target_pose = self.pad.get_functional_point(1)
        self.move(self.place_actor(self.pillbottle, arm_tag=arm_tag, target_pose=target_pose, pre_dis=0.05, dis=0, functional_point_id=0, pre_dis_axis='fp'))
        self.info['info'] = {'{A}': f'080_pillbottle/base{self.pillbottle_id}', '{a}': str(arm_tag)}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs) and self.right_arm_stationary()

    def load_actors(self):
        rand_pos = rand_pose(
            xlim=[-0.25, 0.25],
            ylim=[-0.1, 0.1],
            qpos=[0.5, 0.5, 0.5, 0.5],
            rotate_rand=False,
        )
        while abs(rand_pos.p[0]) < 0.05:
            rand_pos = rand_pose(
                xlim=[-0.25, 0.25],
                ylim=[-0.1, 0.1],
                qpos=[0.5, 0.5, 0.5, 0.5],
                rotate_rand=False,
            )

        self.pillbottle_id = np.random.choice([1, 2, 3, 4, 5], 1)[0]
        self.pillbottle = create_actor(
            scene=self,
            pose=rand_pos,
            modelname="080_pillbottle",
            convex=True,
            model_id=self.pillbottle_id,
        )
        self.pillbottle.set_mass(0.05)

        if rand_pos.p[0] > 0:
            xlim = [0.05, 0.25]
        else:
            xlim = [-0.25, -0.05]
        target_rand_pose = rand_pose(
            xlim=xlim,
            ylim=[-0.15, 0.15],
            qpos=[1, 0, 0, 0],
            rotate_rand=False,
        )
        while (np.sqrt((target_rand_pose.p[0] - rand_pos.p[0])**2 + (target_rand_pose.p[1] - rand_pos.p[1])**2) < 0.1):
            target_rand_pose = rand_pose(
                xlim=xlim,
                ylim=[-0.15, 0.15],
                qpos=[1, 0, 0, 0],
                rotate_rand=False,
            )
        half_size = [0.04, 0.04, 0.0005]
        self.pad = create_box(
            scene=self,
            pose=target_rand_pose,
            half_size=half_size,
            color=(0, 0, 1),
            name="box",
            is_static=True,
        )
        self.add_prohibit_area(self.pillbottle, padding=0.05)
        self.add_prohibit_area(self.pad, padding=0.1)
