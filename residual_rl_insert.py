"""
Residual RL — block insertion task, built to match the simulated setup of
Johannink et al. 2018 (arXiv:1812.03201), Sec. IV-A.

Scene   : Fetch 7-DoF arm (Cartesian position control via mocap) holds one block in its gripper
          and must insert it into the gap between two standing blocks. Each standing block has
          3 DoF (slide x, slide y, topple about y) and a chamfered (angled) top inner corner.
Obs     : end-effector position, end-effector force + torque (wrist F/T sensor between gripper and
          held block), positions of all blocks, goal position                       (21 dims)
Reward  : Eq. 6   r = -||x_g - x_t||_2 - lam * (|theta_l| + |theta_r|)
          x_t = held block position, theta = tilt of the standing blocks about y (w.r.t. the table)
Modes   : hand / rl / residual    u = pi_H(s) + pi_theta(s)                    (Algorithm 1)
Variation: initial rotation of each standing block ~ U[-r, r]                 (Sec. V-B, Fig. 4a)
          --rot_axis y: tilt about the topple hinge (y); --rot_axis z: yaw on the table, set by
          turning the block body (no extra DoF, the blocks keep the paper's 3 DoF)
          --yaw_joint: extra hinge about z on each standing block (4 DoF, not in the paper) so the arm
          can turn a block back; the initial z rotation is then set on this joint, the two yaw angles
          are added to the observation (23 dims) and the reward gets -yaw_w * (|phi_l| + |phi_r|)
          (cf. the phi term of the paper's real-world Eq. 7)
Noise   : Eq. 8   u' = u + N(mu, sigma^2) on the x, y, z commands               (Sec. V-C, Fig. 4b/4c)

Deviations from the paper (see PROGRESS.md): Fetch instead of Sawyer; residual scaled by
--res_scale and zero-initialised actor; the standing blocks are supported by their joints instead
of table contact; success = held block within 1.5 cm of the goal and no standing block toppled.

Usage
  python residual_rl_insert.py --exp check                    # pi_H success / return for r = 0 ... 0.3
  python residual_rl_insert.py --exp watch --mode hand --rot 0.2
  python residual_rl_insert.py --exp train --mode residual --seed 0 --steps 20000 --out results_insert/smoke
  python run_parallel.py --fig all                             # scaled experiments (Fig. 2, 4a, 4b, 4c)
"""
import argparse, json, os
import numpy as np
import gymnasium as gym
import mujoco

import gymnasium_robotics
from gymnasium_robotics.envs.fetch.fetch_env import MujocoFetchEnv
from gymnasium_robotics.utils import mujoco_utils

gym.register_envs(gymnasium_robotics)

HERE = os.path.dirname(os.path.abspath(__file__))
PKG_ASSETS = os.path.join(os.path.dirname(gymnasium_robotics.__file__), "envs", "assets")

# ----------------------------------------------------------------------------
# Geometry (metres). World x = insertion axis (blocks side by side), z = up.
# ----------------------------------------------------------------------------
TABLE_Z = 0.40                    # table top
GAP_XY = np.array([1.34, 0.75])   # centre of the gap (reachable, in front of Fetch)
HELD_HALF = (0.015, 0.020, 0.040) # held block half sizes (x, y, z) -> 3 x 4 x 8 cm
STAND_HALF = (0.020, 0.040)       # standing block half sizes (x, y)
STAND_H = 0.10                    # standing block height
CHAMFER = 0.010                   # angled top inner corner
CLEARANCE = 0.004                 # free space on each side of the held block in the gap
GAP = 2 * HELD_HALF[0] + 2 * CLEARANCE
STAND_MASS = 0.1
HINGE_FRICTION = 0.03             # N m: holds a tilt up to ~0.65 rad against gravity, easy to push over
YAW_FRICTION = 0.03               # N m: optional z hinge (--yaw_joint), same friction as the topple hinge
SLIDE_FRICTION = 1.0              # N   : static friction of the block on the platform
TOPPLED = 0.4                     # |theta| above this = block has toppled
FALLEN_LIMIT = 1.4                # hinge range (block lying on its side)

FINGER_TIP = 0.0385               # fingertip distance below gripper_link origin
HELD_GRASP = 0.020                # how much of the held block is between the fingers
HELD_OFFSET = FINGER_TIP - HELD_GRASP + HELD_HALF[2]    # gripper_link origin -> held centre (down)

START_CLEAR = 0.03                # held block bottom starts this far above the standing blocks
START_XY_RANGE = 0.015            # random xy offset of the start position
GOAL_Z = TABLE_Z + 0.01 + HELD_HALF[2]                  # held block centre when fully inserted
START_Z = TABLE_Z + STAND_H + START_CLEAR + HELD_HALF[2]
SUCCESS_DIST = 0.015
EP_STEPS = 50


def _stand_mesh_vertices(inner_sign):
    """Convex box with one chamfered top edge on the inner (gap) side. Origin = bottom centre."""
    hx, hy = STAND_HALF
    v = []
    for y in (-hy, hy):
        v += [(-hx, y, 0.0), (hx, y, 0.0)]                         # bottom
        if inner_sign > 0:                                          # inner side is +x
            v += [(-hx, y, STAND_H), (hx - CHAMFER, y, STAND_H), (hx, y, STAND_H - CHAMFER)]
        else:                                                       # inner side is -x
            v += [(hx, y, STAND_H), (-hx + CHAMFER, y, STAND_H), (-hx, y, STAND_H - CHAMFER)]
    return " ".join(f"{a:.4f} {b:.4f} {c:.4f}" for a, b, c in v)


def build_xml(path=None, yaw_joint=False):
    if path is None:      # separate file, so runs with and without the z hinge can start in parallel
        path = os.path.join(HERE, "assets", "insert_scene_yaw.xml" if yaw_joint else "insert_scene.xml")
    """Write the scene: Fetch (robot.xml with a held block in the gripper) + table + 2 standing blocks."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fetch = os.path.join(PKG_ASSETS, "fetch")
    robot = open(os.path.join(fetch, "robot.xml")).read()
    hx, hy, hz = HELD_HALF
    held = f"""
\t\t\t\t\t\t\t\t\t\t\t<body name="insert:held" pos="{HELD_OFFSET:.4f} 0 0">
\t\t\t\t\t\t\t\t\t\t\t\t<inertial pos="0 0 0" mass="0.05" diaginertia="1e-4 1e-4 1e-4"/>
\t\t\t\t\t\t\t\t\t\t\t\t<geom name="insert:held" type="box" size="{hz} {hy} {hx}" rgba="0.9 0.6 0.1 1"
\t\t\t\t\t\t\t\t\t\t\t\t      contype="5" conaffinity="5" condim="4" friction="0.8 0.05 0.01"/>
\t\t\t\t\t\t\t\t\t\t\t\t<site name="insert:held" pos="0 0 0" size="0.005" rgba="1 0 0 0"/>
\t\t\t\t\t\t\t\t\t\t\t</body>"""
    anchor = '<site name="robot0:grip" pos="0.02 0 0" rgba="0 0 0 0" size="0.02 0.02 0.02"></site>'
    assert robot.count(anchor) == 1, "unexpected robot.xml layout"
    robot = robot.replace(anchor, anchor + held)
    _write_atomic(os.path.join(os.path.dirname(path), "insert_robot.xml"), robot)
    shared = open(os.path.join(fetch, "shared.xml")).read()
    _write_atomic(os.path.join(os.path.dirname(path), "insert_shared.xml"), shared)

    xl = GAP_XY[0] - GAP / 2 - STAND_HALF[0]
    xr = GAP_XY[0] + GAP / 2 + STAND_HALF[0]

    def stand(name, x, inner_sign, rgba):
        yaw = (f'\n\t\t\t<joint name="insert:{name}_yaw" type="hinge" axis="0 0 1" frictionloss="{YAW_FRICTION}"'
               f' damping="0.01" armature="0.001"/>') if yaw_joint else ""
        return f"""
\t\t<body name="insert:{name}" pos="{x:.4f} {GAP_XY[1]:.4f} {TABLE_Z:.4f}">
\t\t\t<joint name="insert:{name}_x" type="slide" axis="1 0 0" frictionloss="{SLIDE_FRICTION}" damping="1"/>
\t\t\t<joint name="insert:{name}_y" type="slide" axis="0 1 0" frictionloss="{SLIDE_FRICTION}" damping="1"/>{yaw}
\t\t\t<joint name="insert:{name}_rot" type="hinge" axis="0 1 0" frictionloss="{HINGE_FRICTION}"
\t\t\t       damping="0.01" armature="0.001" limited="true" range="{-FALLEN_LIMIT} {FALLEN_LIMIT}"/>
\t\t\t<geom name="insert:{name}" type="mesh" mesh="insert:{name}" mass="{STAND_MASS}" rgba="{rgba}"
\t\t\t      contype="1" conaffinity="1" condim="4" friction="0.8 0.05 0.01"/>
\t\t\t<site name="insert:{name}" pos="0 0 {STAND_H / 2:.4f}" size="0.005" rgba="1 0 0 0"/>
\t\t</body>"""

    scene = f"""<?xml version="1.0" encoding="utf-8"?>
<!-- generated by residual_rl_insert.py:build_xml(), do not edit by hand -->
<mujoco>
\t<compiler angle="radian" coordinate="local" meshdir="{os.path.join(PKG_ASSETS, 'stls', 'fetch')}"
\t          texturedir="{os.path.join(PKG_ASSETS, 'textures')}"/>
\t<option timestep="0.002"><flag warmstart="enable"/></option>
\t<include file="insert_shared.xml"/>
\t<asset>
\t\t<mesh name="insert:left" vertex="{_stand_mesh_vertices(+1)}"/>
\t\t<mesh name="insert:right" vertex="{_stand_mesh_vertices(-1)}"/>
\t</asset>
\t<contact>
\t\t<exclude body1="robot0:r_gripper_finger_link" body2="insert:held"/>
\t\t<exclude body1="robot0:l_gripper_finger_link" body2="insert:held"/>
\t</contact>
\t<worldbody>
\t\t<geom name="floor0" pos="0.8 0.75 0" size="0.85 0.70 1" type="plane" condim="3" material="floor_mat"/>
\t\t<body name="floor0" pos="0.8 0.75 0">
\t\t\t<site name="target0" pos="0 0 0.5" size="0.006" rgba="0 1 0 0.6" type="sphere"/>
\t\t</body>
\t\t<include file="insert_robot.xml"/>
\t\t<body pos="1.3 0.75 0.2" name="table0">
\t\t\t<geom size="0.25 0.35 0.2" type="box" mass="2000" material="table_mat" contype="4" conaffinity="4"/>
\t\t</body>
\t\t<geom name="insert:platform" type="box" pos="{GAP_XY[0]:.4f} {GAP_XY[1]:.4f} {TABLE_Z + 0.001:.4f}"
\t\t      size="0.10 0.07 0.001" rgba="0.55 0.6 0.7 1" contype="0" conaffinity="0"/>
{stand("left", xl, +1, "0.2 0.4 0.8 1")}
{stand("right", xr, -1, "0.2 0.4 0.8 1")}
\t\t<light directional="true" ambient="0.2 0.2 0.2" diffuse="0.8 0.8 0.8" specular="0.3 0.3 0.3"
\t\t       castshadow="false" pos="0 0 4" dir="0 0 -1" name="light0"/>
\t</worldbody>
\t<sensor>
\t\t<force name="insert:ft_force" site="insert:held"/>
\t\t<torque name="insert:ft_torque" site="insert:held"/>
\t</sensor>
\t<actuator></actuator>
</mujoco>
"""
    _write_atomic(path, scene)
    return path


def _write_atomic(path, text):
    """Many training processes start at once: never let one read a half-written file."""
    if os.path.exists(path) and open(path).read() == text:
        return
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        f.write(text)
    os.replace(tmp, path)


# ----------------------------------------------------------------------------
# 1. Environment
# ----------------------------------------------------------------------------
class InsertEnv(MujocoFetchEnv):
    """Fetch arm holding a block above two standing blocks. Gripper stays closed on the block."""

    metadata = {"render_modes": ["human", "rgb_array", "depth_array"], "render_fps": 25}

    def __init__(self, rot_range=0.0, rot_axis="y", yaw_joint=False, render_mode=None, **kw):
        assert rot_axis in ("y", "z")
        self.rot_range, self.rot_axis, self.yaw_joint = rot_range, rot_axis, yaw_joint
        super().__init__(
            model_path=build_xml(yaw_joint=yaw_joint), n_substeps=20, gripper_extra_height=0.0, block_gripper=True,
            has_object=False, target_in_the_air=False, target_offset=0.0, obj_range=0.0,
            target_range=0.0, distance_threshold=SUCCESS_DIST, reward_type="dense",
            initial_qpos={"robot0:slide0": 0.405, "robot0:slide1": 0.48, "robot0:slide2": 0.0},
            render_mode=render_mode, **kw)

    # --- helpers --------------------------------------------------------------
    def _q(self, name):
        return float(mujoco_utils.get_joint_qpos(self.model, self.data, name)[0])

    def tilts(self):
        return self._q("insert:left_rot"), self._q("insert:right_rot")

    def yaws(self):
        """z rotation of the standing blocks (only with yaw_joint)."""
        return self._q("insert:left_yaw"), self._q("insert:right_yaw")

    def held_pos(self):
        return mujoco_utils.get_site_xpos(self.model, self.data, "insert:held").copy()

    def _settle(self, n):
        for _ in range(n):
            mujoco.mj_step(self.model, self.data, nstep=self.n_substeps)
            self._step_callback()

    # --- RobotEnv hooks --------------------------------------------------------
    def _step_callback(self):
        # fingers closed on the held block (finger joints sit at the block's half width)
        for j in ("robot0:l_gripper_finger_joint", "robot0:r_gripper_finger_joint"):
            mujoco_utils.set_joint_qpos(self.model, self.data, j, HELD_HALF[1] - 0.0005)
        mujoco.mj_forward(self.model, self.data)

    def _env_setup(self, initial_qpos):
        for name, value in initial_qpos.items():
            mujoco_utils.set_joint_qpos(self.model, self.data, name, value)
        mujoco_utils.reset_mocap_welds(self.model, self.data)
        mujoco.mj_forward(self.model, self.data)
        self.start_mocap = np.r_[GAP_XY, START_Z + HELD_OFFSET]
        mujoco_utils.set_mocap_pos(self.model, self.data, "robot0:mocap", self.start_mocap)
        mujoco_utils.set_mocap_quat(self.model, self.data, "robot0:mocap", np.array([1.0, 0.0, 1.0, 0.0]))
        self._settle(30)
        self.initial_gripper_xpos = mujoco_utils.get_site_xpos(self.model, self.data, "robot0:grip").copy()

    def _reset_sim(self):
        mujoco.mj_resetData(self.model, self.data)
        self.data.time = self.initial_time
        self.data.qpos[:] = self.initial_qpos
        self.data.qvel[:] = self.initial_qvel
        mujoco_utils.set_mocap_pos(self.model, self.data, "robot0:mocap", self.start_mocap)
        mujoco_utils.set_mocap_quat(self.model, self.data, "robot0:mocap", np.array([1.0, 0.0, 1.0, 0.0]))
        # random start offset of the gripper (above the blocks)
        off = self.np_random.uniform(-START_XY_RANGE, START_XY_RANGE, size=2)
        mujoco_utils.set_mocap_pos(self.model, self.data, "robot0:mocap", self.start_mocap + np.r_[off, 0.0])
        # environment variation: initial rotation of each standing block ~ U[-r, r] (Sec. V-B)
        if not hasattr(self, "_stand_quat0"):
            self._stand_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"insert:{n}")
                               for n in ("left", "right")]
            self._stand_quat0 = self.model.body_quat[self._stand_ids].copy()
        self.model.body_quat[self._stand_ids] = self._stand_quat0
        for name, bid in zip(("insert:left_rot", "insert:right_rot"), self._stand_ids):
            th = self.np_random.uniform(-self.rot_range, self.rot_range) if self.rot_range > 0 else 0.0
            if self.rot_axis == "y":      # tilt about the topple hinge
                mujoco_utils.set_joint_qpos(self.model, self.data, name, th)
            elif self.yaw_joint:          # yaw on the table, on the z hinge (the arm can turn it back)
                mujoco_utils.set_joint_qpos(self.model, self.data, name, 0.0)
                mujoco_utils.set_joint_qpos(self.model, self.data, name.replace("_rot", "_yaw"), th)
            else:                         # yaw on the table: turn the whole block body about z
                mujoco_utils.set_joint_qpos(self.model, self.data, name, 0.0)
                self.model.body_quat[bid] = [np.cos(th / 2), 0.0, 0.0, np.sin(th / 2)]
        mujoco.mj_forward(self.model, self.data)
        self._settle(8)
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        return True

    def _sample_goal(self):
        return np.r_[GAP_XY, GOAL_Z].astype(np.float64)

    def _get_obs(self):
        grip = mujoco_utils.get_site_xpos(self.model, self.data, "robot0:grip").copy()
        force = self.data.sensor("insert:ft_force").data.copy()
        torque = self.data.sensor("insert:ft_torque").data.copy()
        held = self.held_pos()
        left = mujoco_utils.get_site_xpos(self.model, self.data, "insert:left").copy()
        right = mujoco_utils.get_site_xpos(self.model, self.data, "insert:right").copy()
        obs = np.concatenate([grip, np.clip(force / 10.0, -10, 10), np.clip(torque, -10, 10),
                              held, left, right] + ([np.array(self.yaws())] if self.yaw_joint else []))
        return {"observation": obs, "achieved_goal": held, "desired_goal": self.goal.copy()}

    def _is_success(self, achieved_goal, desired_goal):
        inserted = np.linalg.norm(achieved_goal - desired_goal) < SUCCESS_DIST
        upright = max(abs(t) for t in self.tilts()) < TOPPLED
        return float(inserted and upright)

    def compute_reward(self, achieved_goal, goal, info):
        return -float(np.linalg.norm(achieved_goal - goal))   # wrapper adds the angle term (Eq. 6)


def make_insert(rot_range=0.0, render_mode=None, rot_axis="y", yaw_joint=False):
    return gym.wrappers.TimeLimit(InsertEnv(rot_range=rot_range, rot_axis=rot_axis, yaw_joint=yaw_joint,
                                            render_mode=render_mode), EP_STEPS)


# ----------------------------------------------------------------------------
# 2. pi_H : hand-engineered controller — uses only robot / goal positions (s_m), no contact model
# ----------------------------------------------------------------------------
GAIN = 10.0


ALIGN_OK, ALIGN_BAD = 0.002, 0.010    # xy error (m): full descent allowed / stay at start height


def pi_H(o):
    """Line up above the gap and go straight down. The allowed depth shrinks continuously with the
    xy alignment error (no hard phase switch), so a small residual never flips pi_H into a
    different mode — a hard switch made the residual policy collapse to hovering."""
    held, goal = o["achieved_goal"], o["desired_goal"]
    a = np.zeros(4, dtype=np.float32)
    e = np.linalg.norm(goal[:2] - held[:2])
    frac = np.clip((e - ALIGN_OK) / (ALIGN_BAD - ALIGN_OK), 0.0, 1.0)   # 0 = aligned, 1 = far off
    target = np.r_[goal[:2], GOAL_Z + frac * (START_Z - GOAL_Z)]
    a[:3] = np.clip(GAIN * (target - held), -1.0, 1.0)
    return a


# ----------------------------------------------------------------------------
# 3. Wrapper: flat obs, residual composition, control noise (Eq. 8), Eq. 6 reward
# ----------------------------------------------------------------------------
class ResidualWrapper(gym.Wrapper):
    def __init__(self, env, mode="residual", res_scale=1.0, lam=0.2, mu=0.0, sigma=0.0, yaw_w=0.0):
        super().__init__(env)
        self.mode, self.res_scale, self.lam, self.mu, self.sigma = mode, res_scale, lam, mu, sigma
        self.yaw_w = yaw_w
        n = env.observation_space["observation"].shape[0] + env.observation_space["desired_goal"].shape[0]
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(n,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1.0, 1.0, shape=(3,), dtype=np.float32)   # dx, dy, dz (gripper stays closed)
        self._noise_rng = np.random.default_rng()

    def _flat(self, o):
        self._raw = o
        return np.concatenate([o["observation"], o["desired_goal"]]).astype(np.float32)

    def reset(self, seed=None, **kw):
        o, info = self.env.reset(seed=seed, **kw)
        if seed is not None:
            self._noise_rng = np.random.default_rng(seed + 12345)
        return self._flat(o), info

    def tilts(self):
        return self.env.unwrapped.tilts()

    def step(self, action):
        a_rl = self.res_scale * np.r_[np.asarray(action, dtype=np.float32), 0.0].astype(np.float32)
        if self.mode == "residual":
            u = pi_H(self._raw) + a_rl            # Algorithm 1, line 6
        elif self.mode == "rl":
            u = a_rl
        else:
            u = pi_H(self._raw)
        noise = np.zeros(4, np.float32)
        if self.mu or self.sigma:                 # Eq. 8: u' = u + N(mu, sigma^2) on x, y, z
            noise[:3] = self.mu + self.sigma * self._noise_rng.standard_normal(3)
        u = np.clip(u + noise, -1.0, 1.0)
        o, _, term, trunc, info = self.env.step(u)
        tl, tr = self.tilts()
        dist = float(np.linalg.norm(o["achieved_goal"] - o["desired_goal"]))
        r = -dist - self.lam * (abs(tl) + abs(tr))           # Eq. 6
        info.update(dist=dist, tilt=max(abs(tl), abs(tr)))
        if self.env.unwrapped.yaw_joint:                     # z rotation term (cf. phi in Eq. 7)
            yl, yr = self.env.unwrapped.yaws()
            r -= self.yaw_w * (abs(yl) + abs(yr))
            info.update(yaw=max(abs(yl), abs(yr)))
        return self._flat(o), r, term, trunc, info


def make_env(mode, rot=0.0, mu=0.0, sigma=0.0, lam=0.2, res_scale=1.0, render_mode=None, rot_axis="y",
             yaw_joint=False, yaw_w=0.0):
    return ResidualWrapper(make_insert(rot, render_mode, rot_axis, yaw_joint), mode=mode, res_scale=res_scale,
                           lam=lam, mu=mu, sigma=sigma, yaw_w=yaw_w)


def evaluate(env, model=None, n=20, seed=10_000):
    succ, rets, tilts = [], [], []
    for i in range(n):
        obs, _ = env.reset(seed=seed + i)
        done, R = False, 0.0
        while not done:
            a = np.zeros(3, np.float32) if model is None else model.predict(obs, deterministic=True)[0]
            obs, r, term, trunc, info = env.step(a)
            R += r
            done = term or trunc
        succ.append(float(info["is_success"]))
        rets.append(R)
        tilts.append(info["tilt"])
    return float(np.mean(succ)), float(np.mean(rets)), float(np.mean(tilts))


def make_td3(env, seed, residual=False, burn_in=0, actor_lr=1e-4, expl_noise=0.1, beta=0.0):
    """Same TD3 setup as residual_rl_fetch.make_td3 (zero-init actor, warm-up around pi_H), plus an
    optional critic burn-in for residual RL: during the first `burn_in` steps only the critic is
    trained and pi_theta stays 0, so the policy is exactly pi_H until the critic has learned
    something (as in Silver et al. 2018, ref. [31] of the paper).

    beta > 0 (residual RL only, not in the paper): the actor loss becomes -Q(s, pi(s)) + beta*|z|^2,
    where z is the actor output before its tanh. It keeps the residual small unless the critic gives
    a reason, and pulls a saturated actor (tanh at +-1, zero gradient) back. Without it, long runs
    got stuck with every residual output pinned at +-1 (stage B diagnosis)."""
    import copy
    import torch
    from stable_baselines3 import TD3
    from stable_baselines3.common.noise import NormalActionNoise
    n = env.action_space.shape[0]
    noise = NormalActionNoise(np.zeros(n), expl_noise * np.ones(n))

    class TD3ActorLR(TD3):
        """TD3 with its own actor learning rate (SB3 uses one rate for actor and critic)."""
        def _update_learning_rate(self, optimizers):
            super()._update_learning_rate(optimizers)
            for g in self.actor.optimizer.param_groups:
                g["lr"] = actor_lr

    class ResidualTD3(TD3ActorLR):
        def _sample_action(self, learning_starts, action_noise=None, n_envs=1):
            return super()._sample_action(0, action_noise, n_envs)

        def train(self, gradient_steps, batch_size=100):
            if beta > 0 and self.num_timesteps >= burn_in:
                # SB3's TD3.train calls critic.q1_forward only for the actor loss, so penalising there
                # adds beta*|z|^2 to that loss and leaves the critic update unchanged.
                actor, q1 = self.actor, self.critic.q1_forward
                def q1_penalised(obs, act):
                    z = actor.mu[:-1](actor.extract_features(obs, actor.features_extractor))
                    return q1(obs, act) - beta * (z ** 2).sum(dim=1, keepdim=True)
                self.critic.q1_forward = q1_penalised
                try:
                    return super().train(gradient_steps, batch_size)
                finally:
                    del self.critic.q1_forward
            if self.num_timesteps >= burn_in:
                return super().train(gradient_steps, batch_size)
            frozen = copy.deepcopy(self.actor.state_dict())
            super().train(gradient_steps, batch_size)
            self.actor.load_state_dict(frozen)               # undo the actor step: critic-only update
            self.actor_target.load_state_dict(frozen)

    cls = ResidualTD3 if residual else TD3ActorLR
    model = cls("MlpPolicy", env, action_noise=noise, learning_starts=1000, batch_size=256,
                policy_kwargs=dict(net_arch=[256, 256]), seed=seed, verbose=0)
    if residual:
        with torch.no_grad():
            last = [m for m in model.actor.mu if isinstance(m, torch.nn.Linear)][-1]
            last.weight.zero_(); last.bias.zero_()
        model.actor_target.load_state_dict(model.actor.state_dict())
    return model


# ----------------------------------------------------------------------------
# 4. Experiments
# ----------------------------------------------------------------------------
def exp_check(args):
    env = make_insert()
    o, _ = env.reset(seed=0)
    print("observation dim:", o["observation"].shape, " goal:", o["desired_goal"].round(3),
          " held start:", o["achieved_goal"].round(3))
    print(f"gap = {GAP * 100:.1f} cm, held block width = {2 * HELD_HALF[0] * 100:.1f} cm, lam = {args.lam}")
    print(f"{'setting':>22s} | success | return | final max tilt")
    for r in [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3]:
        s, R, t = evaluate(make_env("hand", rot=r, lam=args.lam, rot_axis=args.rot_axis,
                                    yaw_joint=args.yaw_joint, yaw_w=args.yaw_w), n=args.n)
        print(f"{'rot(%s) r = %.2f' % (args.rot_axis, r):>22s} |  {s:.2f}   | {R:6.2f} | {t:.3f}")
    for mu in [0.0, 0.05, 0.1, 0.15, 0.2]:
        s, R, t = evaluate(make_env("hand", mu=mu, sigma=0.05, lam=args.lam), n=args.n)
        print(f"{'mu = %.2f, sigma=0.05' % mu:>22s} |  {s:.2f}   | {R:6.2f} | {t:.3f}")
    for sg in [0.01, 0.05, 0.1]:
        s, R, t = evaluate(make_env("hand", sigma=sg, lam=args.lam), n=args.n)
        print(f"{'sigma = %.2f' % sg:>22s} |  {s:.2f}   | {R:6.2f} | {t:.3f}")


def exp_watch(args):
    scale = args.res_scale if args.mode == "residual" else 1.0
    env = make_env(args.mode, args.rot, args.mu, args.sigma, args.lam, scale, render_mode="human",
                   rot_axis=args.rot_axis, yaw_joint=args.yaw_joint, yaw_w=args.yaw_w)
    model = None
    if args.model:
        from stable_baselines3 import TD3
        model = TD3.load(args.model)
    for ep in range(args.episodes):
        obs, _ = env.reset(seed=ep)
        done = False
        while not done:
            a = np.zeros(3, np.float32) if model is None else model.predict(obs, deterministic=True)[0]
            obs, r, term, trunc, info = env.step(a)
            done = term or trunc
        print(f"episode {ep}: success={info['is_success']}  dist={info['dist']:.3f}  tilt={info['tilt']:.3f}")
    env.close()


def exp_train(args):
    """Train one (mode, seed, setting). Saves the learning curve and final evaluation as JSON."""
    import torch
    torch.set_num_threads(1)
    from stable_baselines3.common.callbacks import BaseCallback
    scale = args.res_scale if args.mode == "residual" else 1.0
    kw = dict(rot=args.rot, mu=args.mu, sigma=args.sigma, lam=args.lam, res_scale=scale, rot_axis=args.rot_axis,
              yaw_joint=args.yaw_joint, yaw_w=args.yaw_w)
    curve = []

    class EvalCB(BaseCallback):
        def __init__(self, env):
            super().__init__(); self.env = env
        def _on_step(self):
            if args.eval_every and self.num_timesteps % args.eval_every == 0:
                s, R, t = evaluate(self.env, self.model, n=args.eval_n)
                curve.append((self.num_timesteps, s, R, t))
                print(f"  step {self.num_timesteps:6d}: success={s:.2f}  return={R:.2f}  tilt={t:.3f}", flush=True)
            return True

    env = make_env(args.mode, **kw)
    env.reset(seed=args.seed)
    model = make_td3(env, args.seed, residual=(args.mode == "residual"), burn_in=args.burn_in,
                     actor_lr=args.actor_lr, expl_noise=args.expl_noise, beta=args.beta)
    model.learn(args.steps, callback=EvalCB(make_env(args.mode, **kw)))
    s, R, t = evaluate(make_env(args.mode, **kw), model, n=args.n)
    os.makedirs(args.out, exist_ok=True)
    axis = "" if args.rot_axis == "y" else f"_axis{args.rot_axis}"     # y keeps the old file names
    if args.yaw_joint:
        axis += f"_yawj_w{args.yaw_w}"
    tag = f"{args.mode}_rot{args.rot}{axis}_mu{args.mu}_sigma{args.sigma}_seed{args.seed}"
    model.save(os.path.join(args.out, tag + ".zip"))
    res = dict(vars(args), curve=curve, final_success=s, final_return=R, final_tilt=t)
    with open(os.path.join(args.out, tag + ".json"), "w") as f:
        json.dump(res, f)
    print(f"final: success={s:.2f}  return={R:.2f}  tilt={t:.3f}")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--exp", choices=["check", "watch", "train"], default="check")
    p.add_argument("--mode", choices=["hand", "rl", "residual"], default="hand")
    p.add_argument("--model", default=None)
    p.add_argument("--episodes", type=int, default=5)
    p.add_argument("--steps", type=int, default=50000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--rot", type=float, default=0.0, help="initial rotation range r of each standing block (rad)")
    p.add_argument("--rot_axis", choices=["y", "z"], default="y",
                   help="axis of the initial rotation: y = tilt (topple hinge), z = yaw on the table")
    p.add_argument("--yaw_joint", action="store_true",
                   help="add a z hinge to each standing block (4 DoF), its angle to the obs and -yaw_w*|phi| to the reward")
    p.add_argument("--yaw_w", type=float, default=0.5, help="weight of the z-rotation penalty (with --yaw_joint)")
    p.add_argument("--mu", type=float, default=0.0, help="control bias (Eq. 8)")
    p.add_argument("--sigma", type=float, default=0.0, help="control noise std (Eq. 8)")
    p.add_argument("--lam", type=float, default=0.2, help="lambda of Eq. 6 (tilt penalty)")
    p.add_argument("--res_scale", type=float, default=0.3)
    p.add_argument("--actor_lr", type=float, default=1e-4, help="actor learning rate (critic: SB3 default 1e-3)")
    p.add_argument("--expl_noise", type=float, default=0.1, help="std of the exploration noise on pi_theta")
    p.add_argument("--burn_in", type=int, default=0, help="residual RL: critic-only steps before pi_theta moves")
    p.add_argument("--beta", type=float, default=0.0,
                   help="residual RL: actor penalty beta*|pre-tanh output|^2 (0 = plain TD3, as in the paper)")
    p.add_argument("--eval_every", type=int, default=0, help="0 = no learning curve")
    p.add_argument("--eval_n", type=int, default=10, help="episodes per learning-curve point")
    p.add_argument("--n", type=int, default=20, help="evaluation episodes")
    p.add_argument("--out", default="results_insert")
    args = p.parse_args()
    {"check": exp_check, "watch": exp_watch, "train": exp_train}[args.exp](args)
