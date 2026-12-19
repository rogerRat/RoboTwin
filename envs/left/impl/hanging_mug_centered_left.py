"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import numpy as np
from ..._GLOBAL_CONFIGS import *
from ...hanging_mug import hanging_mug
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import CENTERED_WIDE_WORKSPACE, _manifest


class HangingMugCenteredLeft(LeftTaskBase, hanging_mug):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("hanging_mug_centered", [], min_success_rate=0.10)

    def load_actors(self):
        table_surface_z = 0.741
        rack_q = [0.70710678, 0.70710678, 0.0, 0.0]
        for _ in range(128):
            rack_pose = rand_pose(xlim=[-0.13, -0.08], ylim=[-0.02, 0.02],
                                  qpos=rack_q, rotate_rand=False)
            rack_pose.p[2] = table_surface_z
            mug_pose = rand_pose(xlim=[-0.20, -0.16], ylim=[-0.15, -0.10],
                                 qpos=[0.707, 0.707, 0, 0], rotate_rand=False)
            if np.linalg.norm(mug_pose.p[:2] - rack_pose.p[:2]) >= 0.16:
                break
        else:
            raise RuntimeError("Could not sample separated mug and rack")
        self.mug_id = 0
        self.mug = create_actor(self, pose=mug_pose, modelname="039_mug", convex=True, model_id=self.mug_id)
        self.rack = create_actor(self, pose=rack_pose, modelname="040_rack", is_static=True, convex=True)
        self.add_prohibit_area(self.mug, padding=0.1)
        self.add_prohibit_area(self.rack, padding=0.1)

    def play_once(self):
        arm = ArmTag('left')
        self.move(self.grasp_actor(self.mug, arm_tag=arm, pre_grasp_dis=0.05))
        self.move(self.move_by_displacement(arm_tag=arm, z=0.08))
        rack_point = np.asarray(self.rack.get_functional_point(0), dtype=np.float64)
        rack_center = (np.asarray(self.rack.get_pose().p, dtype=np.float64)
                       + rack_point[:3]) / 2.0
        mug_point = np.asarray(self.mug.get_functional_point(0), dtype=np.float64)
        # Target the exact midpoint used by the unchanged source predicate.
        target_pose = rack_point.copy()
        target_pose[:3] = rack_center
        target_pose[3:7] = mug_point[3:7]
        self.move(self.place_actor(self.mug, arm_tag=arm,
                                   target_pose=target_pose,
                                   functional_point_id=0, constrain='free',
                                   pre_dis=0.05, dis=-0.05, pre_dis_axis='grasp'))
        self.move(self.move_by_displacement(arm_tag=arm, z=0.1, move_axis='arm'))
        self.info['info'] = {'{A}': f'039_mug/base{self.mug_id}', '{B}': '040_rack/base0'}
        return self.info

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs)
