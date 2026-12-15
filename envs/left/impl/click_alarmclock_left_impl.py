"""Centered static contact task. Keep the source contact test and model IDs."""
from ...click_alarmclock import click_alarmclock
from ..._base_task import Base_Task
from ...utils import *
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest, _spec


class ClickAlarmclockLeftImpl(LeftTaskBase, click_alarmclock):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("click_alarmclock", [
        _spec("alarm", (-0.20, 0.20), (-0.15, 0.15), (0, 0), 0.10,
              True, (0.5, 0.5, 0.5, 0.5))
    ], min_success_rate=0.10)

    def sample_layout(self):
        return {"alarm": self.sample_spec_pose(self.manifest.actor_specs["alarm"])}

    def load_actors(self):
        layout = self.sample_layout()
        self.record_layout(layout)
        rand_pos = layout["alarm"]
        self.alarmclock_id = np.random.choice([1, 3], 1)[0]
        self.alarm = create_actor(
            scene=self,
            pose=rand_pos,
            modelname="046_alarm-clock",
            convex=True,
            model_id=self.alarmclock_id,
            is_static=True,
        )
        self.add_prohibit_area(self.alarm, padding=0.05)
        self.check_arm_function = self.is_left_gripper_close

    def play_once(self):
        arm_tag = ArmTag("left")

        # Retain the reachable orientation selected for the left Piper.
        # The source orientation was fixed in the dual arm coordinate frame.
        pose = self.get_grasp_pose(self.alarm, pre_dis=0.1, contact_point_id=0, arm_tag=arm_tag)
        if pose is None:
            self.plan_success = False
            return self.info
        self.move((arm_tag, [Action(arm_tag, "move", pose),
                             Action(arm_tag, "close", target_gripper_pos=0.0)]))

        self.move(self.move_by_displacement(arm_tag, z=-0.065))
        self.check_success()

        self.move(self.move_by_displacement(arm_tag, z=0.065))
        self.check_success()

        self.info["info"] = {
            "{A}": f"046_alarm-clock/base{self.alarmclock_id}",
            "{a}": str(arm_tag),
        }
        return self.info

    def check_success(self):
        return super().check_success() and self.right_arm_stationary()
