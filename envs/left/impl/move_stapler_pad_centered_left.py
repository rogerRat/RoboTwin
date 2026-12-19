"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import sapien
import math
from ..._GLOBAL_CONFIGS import *
from copy import deepcopy
from ...move_stapler_pad import move_stapler_pad
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import CENTERED_WIDE_WORKSPACE, _manifest


class MoveStaplerPadCenteredLeft(LeftTaskBase, move_stapler_pad):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("move_stapler_pad", [], min_success_rate=0.10)

    def play_once(self):
        arm_tag = ArmTag('left')
        self.move(self.grasp_actor(self.stapler, arm_tag=arm_tag, pre_grasp_dis=0.1))
        self.move(self.move_by_displacement(arm_tag, z=0.1, move_axis='arm'))
        self.move(self.place_actor(self.stapler, target_pose=self.pad_pose, arm_tag=arm_tag, pre_dis=0.1, dis=0.0, constrain='align'))
        self.info['info'] = {'{A}': f'048_stapler/base{self.stapler_id}', '{B}': self.color_name, '{a}': str(arm_tag)}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs)

    def load_actors(self):
        side = int(np.random.choice([-1, 1]))
        object_x = [-0.08, -0.05] if side < 0 else [0.05, 0.08]
        target_x = [-0.20, -0.18] if side < 0 else [0.18, 0.20]
        object_y = float(np.random.uniform(-0.15, -0.10))
        target_y = float(np.clip(object_y + np.random.uniform(-0.02, 0.02), -0.15, -0.10))
        rand_pos = rand_pose(
            xlim=object_x,
            ylim=[object_y, object_y],
            qpos=[0.5, 0.5, 0.5, 0.5],
            rotate_rand=True,
            rotate_lim=[0, 3.14, 0],
        )
        self.stapler_id = np.random.choice([0, 1, 2, 3, 4, 5, 6], 1)[0]
        self.stapler = create_actor(
            scene=self,
            pose=rand_pos,
            modelname="048_stapler",
            convex=True,
            model_id=self.stapler_id,
        )
        target_rand_pose = rand_pose(
            xlim=target_x,
            ylim=[target_y, target_y],
            qpos=[1, 0, 0, 0],
            rotate_rand=False,
        )
        half_size = [0.055, 0.03, 0.0005]
        colors = {
            "Red": (1, 0, 0),
            "Green": (0, 1, 0),
            "Blue": (0, 0, 1),
            "Yellow": (1, 1, 0),
            "Cyan": (0, 1, 1),
            "Magenta": (1, 0, 1),
            "Black": (0, 0, 0),
            "Gray": (0.5, 0.5, 0.5),
        }
        color_items = list(colors.items())
        color_index = np.random.choice(len(color_items))
        self.color_name, self.color_value = color_items[color_index]
        self.pad = create_box(
            scene=self.scene,
            pose=target_rand_pose,
            half_size=half_size,
            color=self.color_value,
            name="box",
        )
        self.add_prohibit_area(self.stapler, padding=0.1)
        self.add_prohibit_area(self.pad, padding=0.15)
        # Match the target frame used by the source expert.
        self.pad_pose = self.pad.get_pose().p.tolist() + [0.707, 0, 0, 0.707]
        stapler_pose = self.stapler.get_pose()
        pad_pose = self.pad.get_pose()
        self.left50_layout = {
            "stapler_model_id": int(self.stapler_id),
            "stapler_pose": {
                "p": np.asarray(stapler_pose.p, dtype=np.float64).round(6).tolist(),
                "q": np.asarray(stapler_pose.q, dtype=np.float64).round(6).tolist(),
            },
            "pad_pose": {
                "p": np.asarray(pad_pose.p, dtype=np.float64).round(6).tolist(),
                "q": np.asarray(pad_pose.q, dtype=np.float64).round(6).tolist(),
            },
        }
