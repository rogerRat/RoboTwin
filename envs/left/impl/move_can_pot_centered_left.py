"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import sapien
import math
from copy import deepcopy
from ...move_can_pot import move_can_pot
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class MoveCanPotCenteredLeft(LeftTaskBase, move_can_pot):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("move_can_pot", [], min_success_rate=0.10)

    def load_actors(self):
        self.pot_id = np.random.randint(0, 7)
        self.pot = rand_create_sapien_urdf_obj(scene=self, modelname='060_kitchenpot', modelid=self.pot_id, xlim=[0.0, 0.0], ylim=[0.0, 0.0], rotate_rand=True, rotate_lim=[0, 0, np.pi / 8], qpos=[0, 0, 0, 1])
        pot_pose = self.pot.get_pose()
        rand_pos = rand_pose(xlim=[-0.3, 0.3], ylim=[0.05, 0.15], qpos=[0.5, 0.5, 0.5, 0.5], rotate_rand=True, rotate_lim=[0, np.pi / 4, 0])
        while abs(rand_pos.p[0]) < 0.2 or (pot_pose.p[0] - rand_pos.p[0]) ** 2 + (pot_pose.p[1] - rand_pos.p[1]) ** 2 < 0.09:
            rand_pos = rand_pose(xlim=[-0.3, 0.3], ylim=[0.05, 0.15], qpos=[0.5, 0.5, 0.5, 0.5], rotate_rand=True, rotate_lim=[0, np.pi / 4, 0])
        id_list = [0, 2, 4, 5, 6]
        self.can_id = np.random.choice(id_list)
        self.can = create_actor(scene=self, pose=rand_pos, modelname='105_sauce-can', convex=True, model_id=self.can_id)
        self.arm_tag = ArmTag('left')
        self.add_prohibit_area(self.pot, padding=0.03)
        self.add_prohibit_area(self.can, padding=0.1)
        pot_x, pot_y = (self.pot.get_pose().p[0], self.pot.get_pose().p[1])
        if self.arm_tag == 'left':
            self.prohibited_area.append([pot_x - 0.15, pot_y - 0.1, pot_x, pot_y + 0.1])
        else:
            self.prohibited_area.append([pot_x, pot_y - 0.1, pot_x + 0.15, pot_y + 0.1])
        self.orig_z = self.pot.get_pose().p[2]
        pot_pose = self.pot.get_pose()
        self.target_pose = sapien.Pose([pot_pose.p[0] - 0.18 if self.arm_tag == 'left' else pot_pose.p[0] + 0.18, pot_pose.p[1], 0.741 + self.table_z_bias], pot_pose.q)

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs) and self.right_arm_stationary()
