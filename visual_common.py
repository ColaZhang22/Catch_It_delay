"""Shared pieces for the image-based (camera -> cloud) experiments.

Kept in one place because the collection script, the training script and the
evaluation script all need the same frozen teacher, the same camera, and the
same definition of "where is the ball in the image".

Two things here are deliberate and easy to get wrong:

* The environment is built with ``camera_name=[]`` and the image is rendered by
  hand from ``mujoco_renderer``. ``DcmmVecEnv.render()`` in ``rgb_array`` mode
  never puts the frame into the array it returns -- it only pushes it into a
  video writer -- so going through it would hand back an empty ``(0, H, W)``.
* Vectorisation is always ``SyncVectorEnv``. ``gym.make_vec`` builds an
  ``AsyncVectorEnv``, whose worker processes each try to create their own EGL
  context; with a camera attached that takes down the whole run (and sometimes
  the host's graphics session).
"""
from __future__ import annotations

import math
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import gymnasium as gym
import mujoco
import numpy as np
import torch

import configs.env.DcmmCfg as DcmmCfg
import gym_dcmm  # noqa: F401  (registers the environment)
from gym_dcmm.algs.ppo_dcmm.models_catch import ActorCritic
from gym_dcmm.algs.ppo_dcmm.utils import RunningMeanStd

STATE_DIM, ACTION_DIM = 30, 18
ACTION_SCALE = np.array([1.5] * 2 + [0.025] * 4 + [0.15] * 12, dtype=np.float32)


# --------------------------------------------------------------------------- #
# teacher
# --------------------------------------------------------------------------- #

def build_teacher(checkpoint_path: str, device):
    """The frozen privileged policy that supervises everything downstream."""
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)
    policy = ActorCritic({
        "actor_units": [256, 128], "actions_num": ACTION_DIM,
        "input_shape": (STATE_DIM,), "separate_value_mlp": True,
    }).to(device)
    policy.load_state_dict(ckpt["model"])
    policy.eval().requires_grad_(False)

    track_norm = RunningMeanStd((18,)).to(device)
    hand_norm = RunningMeanStd((12,)).to(device)
    track_norm.load_state_dict(ckpt["running_mean_std_track"])
    hand_norm.load_state_dict(ckpt["running_mean_std_hand"])
    track_norm.eval().requires_grad_(False)
    hand_norm.eval().requires_grad_(False)
    return policy, track_norm, hand_norm


def raw_state(obs) -> np.ndarray:
    return np.concatenate((
        obs["base"]["v_lin_2d"],
        obs["arm"]["ee_pos3d"], obs["arm"]["ee_quat"], obs["arm"]["ee_v_lin_3d"],
        obs["object"]["pos3d"], obs["object"]["v_lin_3d"],
        obs["hand"],
    ), axis=1).astype(np.float32, copy=False)


def normalize(state, track_norm, hand_norm):
    return torch.cat((track_norm(state[:, :18]), hand_norm(state[:, 18:])), dim=1)


def policy_mu(policy, state):
    """Deterministic action mean. Unlike act_inference() this keeps the graph,
    so gradients can reach whatever produced ``state``."""
    mu, _, _ = policy._actor_critic({
        "obs": state, "obs_t": state[:, :18], "obs_c": state[:, 2:],
    })
    return mu


def action_to_dict(action) -> dict:
    a = action.clamp(-1, 1).detach().cpu().numpy()
    return {"base": a[:, :2] * 1.5, "arm": a[:, 2:6] * 0.025, "hand": a[:, 6:] * 0.15}


# --------------------------------------------------------------------------- #
# environment
# --------------------------------------------------------------------------- #

class _NullWriter:
    def append_data(self, data): pass
    def close(self): pass


def make_image_env(num_envs: int, resolution: int = 224, env_time: float = 2.5,
                   object_eval: bool = False, n_distractors: int = 0,
                   distractor_span: float = 0.5,
                   distractor_style: str = "distinct"):
    """Vector env whose cameras are driven by hand (see module docstring)."""
    from gymnasium.vector import SyncVectorEnv

    DcmmCfg.cam_config["width"] = resolution
    DcmmCfg.cam_config["height"] = resolution

    def _one():
        return gym.make(
            "gym_dcmm/DcmmVecWorld-v0", task="Catching",
            camera_name=[],                     # env-side rendering stays off
            render_per_step=False, render_mode="rgb_array", object_name="object",
            img_size=[resolution, resolution], imshow_cam=False, viewer=False,
            print_obs=False, print_info=False, print_reward=False,
            print_ctrl=False, print_contacts=False, object_eval=object_eval,
            env_time=env_time, steps_per_policy=20,
            n_distractors=n_distractors, distractor_span=distractor_span,
            distractor_style=distractor_style,
        )

    env = SyncVectorEnv([_one] * num_envs)
    for e in env.envs:
        e.unwrapped.video_writer = _NullWriter()
    release_heap()
    return env


def release_heap():
    """Hand freed heap back to the OS. Compiling the scene (1.15 M background
    mesh vertices) leaves ~0.7 GB of freed-but-retained malloc arena per process;
    two such jobs at once once pushed this 15 GB machine into swap and froze it."""
    try:
        import ctypes
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except OSError:
        pass


def render_frames(env, resolution: int) -> np.ndarray:
    """One RGB frame per sub-environment, uint8 (N, H, W, 3)."""
    return np.stack([
        e.unwrapped.mujoco_renderer.render("rgb_array", camera_name="top")
        for e in env.envs
    ]).astype(np.uint8, copy=False)


# --------------------------------------------------------------------------- #
# where the ball is in the image
# --------------------------------------------------------------------------- #

def project_ball(env, resolution: int) -> tuple[np.ndarray, np.ndarray]:
    """Pinhole-project the object into the head camera.

    Returns (uv, visible). Doing it analytically rather than by segmentation
    rendering halves the rendering cost during collection; ``check_projection``
    verifies it against a segmentation render.
    """
    uv = np.zeros((len(env.envs), 2), dtype=np.float32)
    visible = np.zeros(len(env.envs), dtype=bool)
    for i, wrapper in enumerate(env.envs):
        inner = wrapper.unwrapped
        m, d = inner.Dcmm.model, inner.Dcmm.data
        cam = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "top")
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "object")
        rel = d.geom_xpos[gid] - d.cam_xpos[cam]
        # MuJoCo cameras look down -z of their own frame, with +y up
        local = d.cam_xmat[cam].reshape(3, 3).T @ rel
        depth = -local[2]
        if depth <= 1e-6:
            continue
        f = (resolution / 2.0) / math.tan(math.radians(m.cam_fovy[cam]) / 2.0)
        u = local[0] / depth * f + resolution / 2.0
        v = -local[1] / depth * f + resolution / 2.0
        uv[i] = (u, v)
        visible[i] = (0 <= u < resolution) and (0 <= v < resolution)
    return uv, visible


def check_projection(env, resolution: int, tol: float = 2.0) -> float:
    """Max pixel error of project_ball() against a segmentation render."""
    uv, visible = project_ball(env, resolution)
    worst = 0.0
    for i, wrapper in enumerate(env.envs):
        if not visible[i]:
            continue
        inner = wrapper.unwrapped
        m, d = inner.Dcmm.model, inner.Dcmm.data
        gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "object")
        with mujoco.Renderer(m, resolution, resolution) as r:
            r.enable_segmentation_rendering()
            r.update_scene(d, camera="top")
            seg = r.render()[..., 0]
        ys, xs = np.where(seg == gid)
        if len(xs) == 0:
            continue
        worst = max(worst, float(np.hypot(xs.mean() - uv[i, 0], ys.mean() - uv[i, 1])))
    return worst


def uv_to_patch(uv: np.ndarray, resolution: int, patch: int) -> np.ndarray:
    """Pixel coordinate -> flat patch index, -1 when outside the frame."""
    side = resolution // patch
    col = np.floor(uv[:, 0] / patch).astype(np.int64)
    row = np.floor(uv[:, 1] / patch).astype(np.int64)
    ok = (col >= 0) & (col < side) & (row >= 0) & (row < side)
    return np.where(ok, row * side + col, -1)
