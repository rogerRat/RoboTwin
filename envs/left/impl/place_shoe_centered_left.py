"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import math
import sapien
from ...place_shoe import place_shoe
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import CENTERED_WIDE_WORKSPACE, _manifest


class PlaceShoeCenteredLeft(LeftTaskBase, place_shoe):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("place_shoe", [], min_success_rate=0.10)

    def load_actors(self):
        self.target_block = create_box(
            scene=self,
            pose=sapien.Pose([0, -0.08, 0.74], [1, 0, 0, 0]),
            half_size=(0.13, 0.05, 0.0005),
            color=(0, 0, 1),
            is_static=True,
            name="box",
        )
        self.target_block.config["functional_matrix"] = [[
            [0.0, -1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0],
            [0.0, 0.0, 0.0, 1.0],
        ], [
            [0.0, -1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, -1.0, 0],
            [0.0, 0.0, 0.0, 1.0],
        ]]
        shoes_pose = rand_pose(
            xlim=[-0.15, 0.15],
            ylim=[-0.15, -0.10],
            rotate_rand=True,
            rotate_lim=[0, 3.14, 0],
            qpos=[0.707, 0.707, 0, 0],
        )
        self.shoe_id = np.random.choice([i for i in range(10)])
        self.shoe = create_actor(
            scene=self,
            pose=shoes_pose,
            modelname="041_shoe",
            convex=True,
            model_id=self.shoe_id,
        )
        self.prohibited_area.append([-0.2, -0.15, 0.2, -0.01])
        self.add_prohibit_area(self.shoe, padding=0.1)
        shoe_pose = self.shoe.get_pose()
        target_pose = self.target_block.get_pose()
        self.left50_layout = {
            'shoe_model_id': int(self.shoe_id),
            'shoe_pose': {
                'p': np.asarray(shoe_pose.p, dtype=np.float64).round(6).tolist(),
                'q': np.asarray(shoe_pose.q, dtype=np.float64).round(6).tolist(),
            },
            'target_block_pose': {
                'p': np.asarray(target_pose.p, dtype=np.float64).round(6).tolist(),
                'q': np.asarray(target_pose.q, dtype=np.float64).round(6).tolist(),
            },
        }

    def play_once(self):
        shoe_pose = self.shoe.get_pose().p
        arm_tag = ArmTag('left')
        self.move(self.grasp_actor(self.shoe, arm_tag=arm_tag, pre_grasp_dis=0.1, gripper_pos=0))
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.07))
        target_pose = self.target_block.get_functional_point(0)
        self.move(self.place_actor(self.shoe, arm_tag=arm_tag, target_pose=target_pose, functional_point_id=0, pre_dis=0.04, constrain='align'))
        self.move(self.open_gripper(arm_tag=arm_tag))
        self.info['info'] = {'{A}': f'041_shoe/base{self.shoe_id}', '{a}': str(arm_tag)}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs)
