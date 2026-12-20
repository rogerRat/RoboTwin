"""Single-left-arm implementation of scan_object.

LEFT_TASK_DESIGN:
The source has the left and right arms hold the scanner and tea box at once.
The left-only expert leaves the tea box stationary on the table and uses the
left arm to place the scanner functional point at the tea-box scan surface.
The success predicate preserves the source scanner-to-object projection,
orientation, and distance checks, requiring only the left gripper to stay
closed. The right-arm grasp requirement is removed.
"""

import numpy as np
from ..._base_task import Base_Task
from ...scan_object import scan_object
from ...utils import *  # noqa: F401,F403
from ..left_task_base import LeftTaskBase, SceneInitRejectError
from ..left_task_manifests import _manifest


class ScanObjectCenteredLeft(LeftTaskBase, scan_object):
    """Scan a stationary tea box with the left Piper-held scanner."""

    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("scan_object", [], min_success_rate=0.10)

    def load_actors(self):
        for _ in range(256):
            scanner_pose = rand_pose(
                xlim=[-0.15, 0.15],
                ylim=[-0.15, -0.05],
                qpos=[0, 0, 0.707, 0.707],
                rotate_rand=True,
                rotate_lim=[0, 1.2, 0],
            )
            object_pose = rand_pose(
                xlim=[-0.15, 0.15],
                ylim=[-0.05, 0.10],
                qpos=[0.5, 0.5, 0.5, 0.5],
                rotate_rand=True,
                rotate_lim=[0, 1.2, 0],
            )
            if float(np.linalg.norm(scanner_pose.p[:2] - object_pose.p[:2])) >= 0.16:
                break
        else:
            raise SceneInitRejectError("could not sample a separated scan_object layout")

        self.scanner_id = int(np.random.choice([0, 1, 2, 3, 4]))
        self.scanner = create_actor(
            scene=self.scene,
            pose=scanner_pose,
            modelname="024_scanner",
            convex=True,
            model_id=self.scanner_id,
        )
        self.object_id = int(np.random.choice([0, 1, 2, 3, 4, 5]))
        self.object = create_actor(
            scene=self.scene,
            pose=object_pose,
            modelname="112_tea-box",
            convex=True,
            model_id=self.object_id,
            is_static=True,
        )
        self.add_prohibit_area(self.scanner, padding=0.1)
        self.add_prohibit_area(self.object, padding=0.1)
        self.prohibited_area.append([-0.2, -0.03, 0.2, -0.01])

    def play_once(self):
        arm = ArmTag("left")
        self.move(self.grasp_actor(
            self.scanner, arm_tag=arm, pre_grasp_dis=0.08
        ))
        self.move(self.move_by_displacement(arm_tag=arm, z=0.13))
        self.move(self.place_actor(
            self.scanner,
            arm_tag=arm,
            target_pose=self.object.get_functional_point(1),
            functional_point_id=0,
            pre_dis=0.05,
            dis=0.05,
            is_open=False,
        ))
        self.info["info"] = {
            "{A}": f"112_tea-box/base{self.object_id}",
            "{B}": f"024_scanner/base{self.scanner_id}",
            "{a}": "left",
        }
        return self.info

    def check_success(self):
        object_pose = self.object.get_pose().p
        scanner_func_pose = self.scanner.get_functional_point(0)
        target_vec = t3d.quaternions.quat2mat(scanner_func_pose[-4:]) @ np.array([0, 0, -1])
        obj2scanner_vec = scanner_func_pose[:3] - object_pose
        dis = np.sum(target_vec * obj2scanner_vec)
        object_pose1 = object_pose + dis * target_vec
        eps = 0.025
        return (
            np.all(np.abs(object_pose1 - scanner_func_pose[:3]) < eps)
            and dis > 0
            and dis < 0.07
            and self.is_left_gripper_close()
        )
