"""Centered static contact task. Keep the source contact test and model IDs."""
from ...click_bell import click_bell
from ..._base_task import Base_Task
from ...utils import *
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest, _spec


class ClickBellLeftImpl(LeftTaskBase, click_bell):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("click_bell", [
        _spec("bell", (-0.20, 0.20), (-0.15, 0.15), (0, 0), 0.10,
              True, (0.5, 0.5, 0.5, 0.5))
    ], min_success_rate=0.10)

    def sample_layout(self):
        return {"bell": self.sample_spec_pose(self.manifest.actor_specs["bell"])}

    def load_actors(self):
        layout = self.sample_layout()
        self.record_layout(layout)
        rand_pos = layout["bell"]
        self.bell_id = np.random.choice([0, 1], 1)[0]
        self.bell = create_actor(
            scene=self,
            pose=rand_pos,
            modelname="050_bell",
            convex=True,
            model_id=self.bell_id,
            is_static=True,
        )

        self.add_prohibit_area(self.bell, padding=0.07)
        self.check_arm_function = self.is_left_gripper_close

    def play_once(self):
        arm_tag = ArmTag("left")

        self.move(self.grasp_actor(
            self.bell,
            arm_tag=arm_tag,
            pre_grasp_dis=0.1,
            grasp_dis=0.1,
            contact_point_id=0,  # Targeting the bell's top center
        ))

        self.move(self.move_by_displacement(arm_tag, z=-0.045))

        self.check_success()

        self.move(self.move_by_displacement(arm_tag, z=0.045))

        self.check_success()

        self.info["info"] = {"{A}": f"050_bell/base{self.bell_id}", "{a}": str(arm_tag)}
        return self.info

    def check_success(self):
        return super().check_success() and self.right_arm_stationary()
