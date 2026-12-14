"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import sapien
import math
from ..._GLOBAL_CONFIGS import *
from copy import deepcopy
from ...move_playingcard_away import move_playingcard_away
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class MovePlayingcardAwayCenteredLeft(LeftTaskBase, move_playingcard_away):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("move_playingcard_away", [], min_success_rate=0.10)

    def play_once(self):
        arm_tag = ArmTag('left')
        self.move(self.grasp_actor(self.playingcards, arm_tag=arm_tag, pre_grasp_dis=0.1, grasp_dis=0.01))
        self.move(self.move_by_displacement(arm_tag, x=0.3 if arm_tag == 'right' else -0.3))
        self.move(self.open_gripper(arm_tag))
        self.info['info'] = {'{A}': f'081_playingcards/base{self.playingcards_id}', '{a}': str(arm_tag)}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs) and self.right_arm_stationary()
