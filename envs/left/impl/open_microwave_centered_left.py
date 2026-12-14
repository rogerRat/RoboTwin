"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import sapien
import math
from ...open_microwave import open_microwave
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import _manifest


class OpenMicrowaveCenteredLeft(LeftTaskBase, open_microwave):
    manifest = _manifest("open_microwave", [], min_success_rate=0.10)

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs) and self.right_arm_stationary()
