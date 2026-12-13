"""Shared G1 cube scene (scene and IK action copied from ../m6). Import only after AppLauncher has started."""
import tempfile

import torch

import isaaclab.envs.mdp as mdp
import isaaclab.sim as sim_utils
from isaaclab.assets import ArticulationCfg, AssetBaseCfg, RigidObjectCfg
from isaaclab.envs import ManagerBasedRLEnv, ManagerBasedRLEnvCfg
from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.utils import configclass
from isaaclab_assets.robots.unitree import G1_INSPIRE_FTP_CFG
from isaaclab_physx.physics import PhysxCfg
from isaaclab_physx.sim.schemas import PhysxRigidBodyCfg
from isaaclab_tasks.contrib.pick_place.pickplace_unitree_g1_inspire_hand_env_cfg import ActionsCfg

TABLE_TOP = 0.95
QUAT = (0.0, 0.0, 0.707, 0.707)
IDLE_L, IDLE_R = (-0.1487, 0.2038, 1.0952), (0.1487, 0.2038, 1.0952)
L_HAND = [0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 20, 22]  # left-hand slots in the 24 hand actions


@configclass
class EmptyCfg:
    pass


@configclass
class ObsCfg:
    @configclass
    class Policy(ObsGroup):
        joint_pos = ObsTerm(func=mdp.joint_pos)

    policy: Policy = Policy()


def box(name, pos, size, colour):
    return AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        init_state=AssetBaseCfg.InitialStateCfg(pos=pos),
        spawn=sim_utils.CuboidCfg(size=size, collision_props=sim_utils.UsdPhysicsCollisionCfg(),
                                  visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=colour)))


def cube(name, pos, size, colour, mass=0.05):
    return RigidObjectCfg(
        prim_path="{ENV_REGEX_NS}/" + name,
        init_state=RigidObjectCfg.InitialStateCfg(pos=pos),
        spawn=sim_utils.CuboidCfg(
            size=(size,) * 3,  # solver settings as in Isaac Lab's Franka cube stack
            rigid_props=PhysxRigidBodyCfg(solver_position_iteration_count=16, solver_velocity_iteration_count=1,
                                          max_depenetration_velocity=5.0),
            mass_props=sim_utils.MassPropertiesCfg(mass=mass), collision_props=sim_utils.UsdPhysicsCollisionCfg(),
            physics_material=sim_utils.RigidBodyMaterialCfg(static_friction=1.5, dynamic_friction=1.5),
            visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=colour)))


@configclass
class BaseSceneCfg(InteractiveSceneCfg):
    robot: ArticulationCfg = G1_INSPIRE_FTP_CFG.replace(
        prim_path="{ENV_REGEX_NS}/Robot",
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, 1.0), rot=(0.0, 0.0, 0.7071, 0.7071)))
    table = box("Table", (0.0, 0.50, TABLE_TOP - 0.025), (0.8, 0.5, 0.05), (0.45, 0.35, 0.25))
    light = AssetBaseCfg(prim_path="/World/light",
                         spawn=sim_utils.DomeLightCfg(color=(0.75, 0.75, 0.75), intensity=2000.0))


def make_env(scene_cfg, viewer=None):
    @configclass
    class EnvCfg(ManagerBasedRLEnvCfg):
        scene: InteractiveSceneCfg = scene_cfg
        observations: ObsCfg = ObsCfg()
        actions: ActionsCfg = ActionsCfg()
        terminations: EmptyCfg = EmptyCfg()
        events: EmptyCfg = EmptyCfg()
        commands = None
        rewards = None
        curriculum = None

        def __post_init__(self):
            self.decimation = 6
            self.episode_length_s = 1e6
            self.sim.dt = 1 / 120
            self.sim.render_interval = 6
            self.sim.physics = PhysxCfg(gpu_found_lost_pairs_capacity=2**26, gpu_found_lost_aggregate_pairs_capacity=2**25,
                                      bounce_threshold_velocity=0.01, friction_correlation_distance=0.00625)
            self.actions.pink_ik_cfg.controller.usd_path = self.scene.robot.spawn.usd_path
            self.actions.pink_ik_cfg.controller.urdf_output_dir = tempfile.gettempdir()

    cfg = EnvCfg()
    cfg.sim.device = "cuda:0"
    if viewer:
        cfg.sim.default_visualizer_cfg = viewer
    env = ManagerBasedRLEnv(cfg=cfg)
    env.reset()
    return env


R_HAND = [k for k in range(24) if k not in L_HAND]


def hand_pose(env, fraction, slots=L_HAND):
    """24-D hand action with the chosen hand's fingers at `fraction` of their joint range."""
    robot = env.scene["robot"]
    names, lim = list(robot.joint_names), robot.data.soft_joint_pos_limits.torch[0]
    hand_names = env.cfg.actions.pink_ik_cfg.hand_joint_names
    out = torch.zeros(24, device=env.device)
    for k in slots:
        lo, hi = lim[names.index(hand_names[k])]
        out[k] = lo + fraction * (hi - lo)
    return out


def action(env, wrist_l, hands, wrist_r=None):
    """38-D action. wrist_l is (num_envs, 3) in env frame, hands is (num_envs, 24)."""
    n, dev = env.num_envs, env.device
    quat = torch.tensor(QUAT, device=dev).expand(n, 4)
    return torch.cat([wrist_l, quat, torch.tensor(IDLE_R, device=dev).expand(n, 3) if wrist_r is None else wrist_r, quat, hands], dim=1)


def read_state(env):
    """(num_envs, 38) measured state, same layout as the action: wrist poses in env frame, hands in ActionsCfg joint order."""
    robot = env.scene["robot"]
    bodies, joints = list(robot.body_names), list(robot.joint_names)
    pos, quat = robot.data.body_pos_w.torch, robot.data.body_quat_w.torch
    out = []
    for link in ("left_wrist_yaw_link", "right_wrist_yaw_link"):
        i = bodies.index(link)
        out += [pos[:, i] - env.scene.env_origins, quat[:, i]]
    out.append(robot.data.joint_pos.torch[:, [joints.index(n) for n in env.cfg.actions.pink_ik_cfg.hand_joint_names]])
    return torch.cat(out, dim=1)
