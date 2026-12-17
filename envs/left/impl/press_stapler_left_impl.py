"""Centered static contact task. Keep the source contact test and model IDs."""
from ...press_stapler import press_stapler
from ..._base_task import Base_Task
from ...utils import *
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest, _spec


class PressStaplerLeftImpl(LeftTaskBase, press_stapler):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("press_stapler", [
        _spec("stapler", (-0.20, 0.20), (-0.15, -0.10), (0, 0), 0.10,
              True, (0.5, 0.5, 0.5, 0.5))
    ], min_success_rate=0.10)

    def sample_layout(self):
        return {"stapler": self.sample_spec_pose(self.manifest.actor_specs["stapler"])}

    def load_actors(self):
        layout = self.sample_layout()
        self.record_layout(layout)
        rand_pos = layout["stapler"]
        self.stapler_id = np.random.choice([0, 1, 2, 3, 4, 5, 6], 1)[0]
        self.stapler = create_actor(self,
                                    pose=rand_pos,
                                    modelname="048_stapler",
                                    convex=True,
                                    model_id=self.stapler_id,
                                    is_static=True)

        self.add_prohibit_area(self.stapler, padding=0.05)

    def play_once(self):
        arm_tag = ArmTag("left")

        self.move(self.grasp_actor(self.stapler, arm_tag=arm_tag, pre_grasp_dis=0.1, grasp_dis=0.1, contact_point_id=2))
        self.move(self.close_gripper(arm_tag=arm_tag))

        self.move(
            self.grasp_actor(self.stapler, arm_tag=arm_tag, pre_grasp_dis=0.02, grasp_dis=0.02, contact_point_id=2))

        self.info["info"] = {"{A}": f"048_stapler/base{self.stapler_id}", "{a}": str(arm_tag)}
        return self.info

    def check_success(self):
        return super().check_success() and self.right_arm_stationary()
