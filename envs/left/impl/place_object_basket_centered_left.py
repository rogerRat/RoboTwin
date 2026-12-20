"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import sapien
import math
from ...place_object_basket import place_object_basket
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import CENTERED_WIDE_WORKSPACE, _manifest


class PlaceObjectBasketCenteredLeft(LeftTaskBase, place_object_basket):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("place_object_basket", [], min_success_rate=0.10)

    def load_actors(self):
        self.arm_tag = ArmTag('left')
        self.basket_name = '110_basket'
        self.basket_id = np.random.randint(0, 2)
        toycar_dict = {'081_playingcards': [0, 1, 2], '057_toycar': [0, 1, 2, 3, 4, 5]}
        self.object_name = ['081_playingcards', '057_toycar'][np.random.randint(0, 2)]
        self.object_id = toycar_dict[self.object_name][np.random.randint(0, len(toycar_dict[self.object_name]))]
        x_min, x_max = CENTERED_WIDE_WORKSPACE.x
        object_side = int(np.random.choice([-1, 1]))
        if object_side < 0:
            object_x = [x_min, x_min + 0.03]
            basket_x = [0.0, 0.04]
        else:
            object_x = [x_max - 0.03, x_max]
            basket_x = [-0.04, 0.0]
        self.object_side = object_side
        self.basket = rand_create_actor(
            scene=self, modelname=self.basket_name, model_id=self.basket_id,
            xlim=basket_x, ylim=[-0.15, -0.10],
            qpos=[0.5, 0.5, 0.5, 0.5], convex=True,
        )
        self.object = rand_create_actor(
            scene=self, modelname=self.object_name, model_id=self.object_id,
            xlim=object_x, ylim=[-0.15, -0.10], rotate_rand=True,
            rotate_lim=[0, np.pi / 6, 0],
            qpos=[0.707225, 0.706849, -0.0100455, -0.00982061],
            convex=True,
        )
        self.basket.set_mass(0.5)
        self.object.set_mass(0.01)
        self.object_start_height = self.object.get_pose().p[2]
        self.start_height = self.basket.get_pose().p[2]
        self.add_prohibit_area(self.object, padding=0.1)
        self.add_prohibit_area(self.basket, padding=0.05)
        object_pose = self.object.get_pose()
        basket_pose = self.basket.get_pose()
        self.left50_layout = {
            "object_name": self.object_name,
            "object_model_id": int(self.object_id),
            "object_side": int(self.object_side),
            "object_pose": {
                "p": np.asarray(object_pose.p, dtype=np.float64).round(6).tolist(),
                "q": np.asarray(object_pose.q, dtype=np.float64).round(6).tolist(),
            },
            "basket_model_id": int(self.basket_id),
            "basket_pose": {
                "p": np.asarray(basket_pose.p, dtype=np.float64).round(6).tolist(),
                "q": np.asarray(basket_pose.q, dtype=np.float64).round(6).tolist(),
            },
            "functional_points": [
                np.asarray(self.basket.get_functional_point(i), dtype=np.float64).round(6).tolist()
                for i in range(2)
            ],
        }

    def play_once(self):
        self.move(self.grasp_actor(self.object, arm_tag=self.arm_tag))
        self.move(self.move_by_displacement(arm_tag=self.arm_tag, z=0.15))
        f0 = np.array(self.basket.get_functional_point(0))
        f1 = np.array(self.basket.get_functional_point(1))
        object_xy = self.object.get_pose().p[:2]
        if np.linalg.norm(f0[:2] - object_xy) < np.linalg.norm(f1[:2] - object_xy):
            place_pose = f0.copy()
            alternate_place_pose = f1.copy()
        else:
            place_pose = f1.copy()
            alternate_place_pose = f0.copy()
        place_pose[3:] = (-1, 0, 0, 0)
        alternate_place_pose[3:] = (-1, 0, 0, 0)
        self.move(self.place_actor(self.object, arm_tag=self.arm_tag, target_pose=place_pose,
                                   dis=0.02, is_open=False))
        if not self.plan_success:
            self.plan_success = True
            # Retry the other basket functional point instead of a high target
            # outside the basket.
            recovery_ee_pose = self.get_place_pose(
                self.object, arm_tag=self.arm_tag, target_pose=alternate_place_pose,
                constrain="align", pre_dis=0.05,
            )
            self.move(self.move_to_pose(arm_tag=self.arm_tag, target_pose=recovery_ee_pose))
            recovery_ee_pose = self.get_place_pose(
                self.object, arm_tag=self.arm_tag, target_pose=alternate_place_pose,
                constrain="align", pre_dis=0.0,
            )
            self.move(self.move_to_pose(arm_tag=self.arm_tag, target_pose=recovery_ee_pose))
            self.move(self.open_gripper(arm_tag=self.arm_tag))
        else:
            self.move(self.open_gripper(arm_tag=self.arm_tag))
            self.move(self.move_by_displacement(arm_tag=self.arm_tag, z=0.08))
        self.move(self.back_to_origin(arm_tag=self.arm_tag))
        self.move(self.grasp_actor(self.basket, arm_tag=self.arm_tag, pre_grasp_dis=0.08))
        self.move(self.move_by_displacement(arm_tag=self.arm_tag, z=0.08))
        self.info['info'] = {'{A}': f'{self.object_name}/base{self.object_id}', '{B}': f'{self.basket_name}/base{self.basket_id}', '{a}': str(self.arm_tag), '{b}': str(self.arm_tag)}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs)
