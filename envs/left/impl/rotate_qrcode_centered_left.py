"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import sapien
from copy import deepcopy
from ...rotate_qrcode import rotate_qrcode
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import CENTERED_WIDE_WORKSPACE, _manifest


class RotateQrcodeCenteredLeft(LeftTaskBase, rotate_qrcode):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("rotate_qrcode", [], min_success_rate=0.10)

    def play_once(self):
        arm_tag = ArmTag('left')
        self.move(self.grasp_actor(self.qrcode, arm_tag=arm_tag, pre_grasp_dis=0.05))
        self.move(self.move_by_displacement(arm_tag=arm_tag, z=0.07))
        self.move(self.place_actor(self.qrcode, arm_tag=arm_tag, target_pose=self.target_pose, pre_dis=0.07, dis=0.01, constrain='align'))
        self.info['info'] = {'{A}': f'070_paymentsign/base{self.model_id}', '{a}': str(arm_tag)}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs)

    def load_actors(self):
        qrcode_pose = rand_pose(
            xlim=[-0.12, 0.12],
            ylim=[-0.15, -0.10],
            qpos=[0, 0, 0.707, 0.707],
            rotate_rand=True,
            rotate_lim=[0, 0.2, 0],
        )

        self.model_id = np.random.choice([0, 1, 2, 3], 1)[0]
        self.qrcode = create_actor(
            self,
            pose=qrcode_pose,
            modelname="070_paymentsign",
            convex=True,
            model_id=self.model_id,
        )

        self.add_prohibit_area(self.qrcode, padding=0.12)
        target_x = -0.2 if self.qrcode.get_pose().p[0] < 0 else 0.2
        self.target_pose = [target_x, -0.15, 0.74 + self.table_z_bias, 1, 0, 0, 0]
        qrcode_current_pose = self.qrcode.get_pose()
        self.left50_layout = {
            "model_id": int(self.model_id),
            "qrcode_pose": {
                "p": np.asarray(qrcode_current_pose.p, dtype=np.float64).round(6).tolist(),
                "q": np.asarray(qrcode_current_pose.q, dtype=np.float64).round(6).tolist(),
            },
            "target_pose": np.asarray(self.target_pose, dtype=np.float64).round(6).tolist(),
        }
