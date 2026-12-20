"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import sapien
import glob
import os
from ...put_object_cabinet import put_object_cabinet
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import CENTERED_WIDE_WORKSPACE, _manifest


class PutObjectCabinetCenteredLeft(LeftTaskBase, put_object_cabinet):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("put_object_cabinet", [], min_success_rate=0.10)

    def load_actors(self):
        self.model_name = "036_cabinet"
        self.model_id = 46653
        self.cabinet = rand_create_sapien_urdf_obj(
            scene=self,
            modelname=self.model_name,
            modelid=self.model_id,
            xlim=[-0.05, 0.05],
            ylim=[0.075, 0.075],
            rotate_rand=False,
            rotate_lim=[0, 0, np.pi / 16],
            qpos=[1, 0, 0, 1],
            fix_root_link=True,
        )
        x_min, x_max = CENTERED_WIDE_WORKSPACE.x
        object_side = int(np.random.choice([-1, 1]))
        object_x = [x_min, x_min + 0.05] if object_side < 0 else [x_max - 0.05, x_max]
        rand_pos = rand_pose(
            xlim=object_x,
            ylim=[-0.15, -0.10],
            qpos=[0.707, 0.707, 0.0, 0.0],
            rotate_rand=True,
            rotate_lim=[0, np.pi / 3, 0],
        )
        self.object_side = object_side

        def get_available_model_ids(modelname):
            asset_path = os.path.join("assets/objects", modelname)
            json_files = glob.glob(os.path.join(asset_path, "model_data*.json"))
            available_ids = []
            for file in json_files:
                base = os.path.basename(file)
                try:
                    idx = int(base.replace("model_data", "").replace(".json", ""))
                    available_ids.append(idx)
                except ValueError:
                    continue
            return available_ids

        object_list = [
            "047_mouse",
            "048_stapler",
            "057_toycar",
            "073_rubikscube",
            "075_bread",
            "077_phone",
            "081_playingcards",
            "112_tea-box",
            "113_coffee-box",
            "107_soap",
        ]
        self.selected_modelname = np.random.choice(object_list)
        available_model_ids = get_available_model_ids(self.selected_modelname)
        if not available_model_ids:
            raise ValueError(f"No available model_data.json files found for {self.selected_modelname}")
        self.selected_model_id = np.random.choice(available_model_ids)
        self.object = create_actor(
            scene=self,
            pose=rand_pos,
            modelname=self.selected_modelname,
            convex=True,
            model_id=self.selected_model_id,
        )
        self.object.set_mass(0.01)
        self.add_prohibit_area(self.object, padding=0.01)
        self.add_prohibit_area(self.cabinet, padding=0.01)
        self.prohibited_area.append([-0.15, -0.3, 0.15, 0.3])
        cabinet_pose = self.cabinet.get_pose()
        object_pose = self.object.get_pose()
        target_pose = self.cabinet.get_functional_point(0)
        self.left50_layout = {
            'object_model_name': str(self.selected_modelname),
            'object_model_id': int(self.selected_model_id),
            'object_side': int(self.object_side),
            'object_pose': {
                'p': np.asarray(object_pose.p, dtype=np.float64).round(6).tolist(),
                'q': np.asarray(object_pose.q, dtype=np.float64).round(6).tolist(),
            },
            'cabinet_pose': {
                'p': np.asarray(cabinet_pose.p, dtype=np.float64).round(6).tolist(),
                'q': np.asarray(cabinet_pose.q, dtype=np.float64).round(6).tolist(),
            },
            'target_pose': np.asarray(target_pose, dtype=np.float64).round(6).tolist(),
        }

    def play_once(self):
        arm_tag = ArmTag('left')
        self.arm_tag = arm_tag
        self.origin_z = self.object.get_pose().p[2]

        # Open the drawer with the left arm before moving the object.
        self.move(self.grasp_actor(self.cabinet, arm_tag=arm_tag, pre_grasp_dis=0.05))
        for _ in range(4):
            self.move(self.move_by_displacement(arm_tag=arm_tag, y=-0.04))
        self.move(self.open_gripper(arm_tag=arm_tag))

        self.move(self.grasp_actor(self.object, arm_tag=arm_tag, pre_grasp_dis=0.1))
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.15))
        target_pose = self.cabinet.get_functional_point(0)
        self.move(self.place_actor(self.object, arm_tag=arm_tag, target_pose=target_pose,
                                   pre_dis=0.13, dis=0.1))
        self.move(self.open_gripper(arm_tag=arm_tag))
        self.info['info'] = {'{A}': f'{self.selected_modelname}/base{self.selected_model_id}', '{B}': '036_cabinet/base0', '{a}': str(arm_tag), '{b}': str(arm_tag)}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs)
