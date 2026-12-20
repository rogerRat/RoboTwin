"""Single left Piper expert. Inherit the original terminal predicate."""
from ..._base_task import Base_Task
from ...utils import *
import sapien
import math
from ...stack_bowls_three import stack_bowls_three
from ..left_task_base import LeftTaskBase
from ..left_task_manifests import CENTERED_WIDE_WORKSPACE, _manifest


class StackBowlsThreeCenteredLeft(LeftTaskBase, stack_bowls_three):
    # Source experts pass displacements to move(), which validates the arm.
    # LeftTaskBase instead executes immediately and returns a boolean.
    move_by_displacement = Base_Task.move_by_displacement
    manifest = _manifest("stack_bowls_three", [], min_success_rate=0.10)

    def move_bowl(self, actor, target_pose):
        actor_pose = actor.get_pose().p
        arm_tag = ArmTag('left')
        self.move(self.grasp_actor(actor, arm_tag=arm_tag, contact_point_id=[0, 2][int(arm_tag == 'left')], pre_grasp_dis=0.1))
        self.move(self.move_by_displacement(arm_tag, z=0.1))
        self.move(self.place_actor(actor, target_pose=target_pose.tolist() + self.quat_of_target_pose, arm_tag=arm_tag, functional_point_id=0, pre_dis=0.09, dis=0, constrain='align'))
        self.move(self.move_by_displacement(arm_tag, z=0.09))
        self.las_arm = arm_tag
        return arm_tag

    def check_success(self, *args, **kwargs):
        return super().check_success(*args, **kwargs)

    def load_actors(self):
        bowl_pose_lst = []
        for i in range(3):
            bowl_pose = rand_pose(
                xlim=list(CENTERED_WIDE_WORKSPACE.x),
                ylim=[-0.15, 0.15],
                qpos=[0.5, 0.5, 0.5, 0.5],
                ylim_prop=True,
                rotate_rand=False,
            )

            def check_bowl_pose(bowl_pose):
                for j in range(len(bowl_pose_lst)):
                    if (np.sum(pow(bowl_pose.p[:2] - bowl_pose_lst[j].p[:2], 2)) < 0.0169):
                        return False
                return True

            while (np.sum(pow(bowl_pose.p[:2] - np.array([0, -0.1]), 2)) < 0.0169
                   or not check_bowl_pose(bowl_pose)):
                bowl_pose = rand_pose(
                    xlim=list(CENTERED_WIDE_WORKSPACE.x),
                    ylim=[-0.15, 0.15],
                    qpos=[0.5, 0.5, 0.5, 0.5],
                    ylim_prop=True,
                    rotate_rand=False,
                )
            bowl_pose_lst.append(deepcopy(bowl_pose))

        bowl_pose_lst = sorted(bowl_pose_lst, key=lambda x: x.p[1])

        def create_bowl(bowl_pose):
            return create_actor(self, pose=bowl_pose, modelname="002_bowl", model_id=3, convex=True)

        self.bowl1 = create_bowl(bowl_pose_lst[0])
        self.bowl2 = create_bowl(bowl_pose_lst[1])
        self.bowl3 = create_bowl(bowl_pose_lst[2])

        self.add_prohibit_area(self.bowl1, padding=0.07)
        self.add_prohibit_area(self.bowl2, padding=0.07)
        self.add_prohibit_area(self.bowl3, padding=0.07)
        target_pose = [-0.1, -0.15, 0.1, -0.05]
        self.prohibited_area.append(target_pose)
        self.bowl1_target_pose = np.array([0, -0.1, 0.76])
        self.quat_of_target_pose =  [0, 0.707, 0.707, 0]
        bowl_poses = {}
        for name, actor in (
            ('bowl1', self.bowl1),
            ('bowl2', self.bowl2),
            ('bowl3', self.bowl3),
        ):
            pose = actor.get_pose()
            bowl_poses[name] = {
                'p': np.asarray(pose.p, dtype=np.float64).round(6).tolist(),
                'q': np.asarray(pose.q, dtype=np.float64).round(6).tolist(),
            }
        self.left50_layout = {
            'bowl_poses': bowl_poses,
            'first_target_pose': (
                np.asarray(self.bowl1_target_pose, dtype=np.float64).tolist()
                + list(self.quat_of_target_pose)
            ),
            'contact_point_id': 2,
        }
