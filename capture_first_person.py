"""Capture frames from the default top camera, evenly spaced over 3s sim time."""
from __future__ import annotations

import os

os.environ.setdefault("MUJOCO_GL", "egl")

import imageio
import gymnasium as gym
import gym_dcmm
import numpy as np
import torch
from gymnasium.vector import SyncVectorEnv
from omegaconf import OmegaConf

from gym_dcmm.algs.ppo_dcmm.ppo_dcmm_catch_two_stage import PPO_Catch_TwoStage

OmegaConf.register_new_resolver(
    "resolve_default", lambda default, arg: default if arg == "" else arg
)

TOTAL_SIM_TIME = 3.0   # seconds of simulation time to cover
NUM_IMAGES = 10


class _DummyVideoWriter:
    def append_data(self, data):
        pass

    def close(self):
        pass


def make_env():
    return gym.make(
        "gym_dcmm/DcmmVecWorld-v0",
        task="Catching",
        camera_name=["top"],
        render_mode="rgb_array",
        render_per_step=False,
        img_size=(112, 112),
        imshow_cam=False,
        viewer=False,
        object_eval=True,
        env_time=4.0,  # must exceed TOTAL_SIM_TIME
        steps_per_policy=20,
    )


def sim_time(inner) -> float:
    return float(inner.Dcmm.data.time - inner.start_time)


def save_frame(inner, output_dir: str, idx: int, t: float) -> None:
    frame = inner.mujoco_renderer.render("rgb_array", camera_name="top")
    out_path = os.path.join(output_dir, f"frame_{idx:02d}.png")
    imageio.imwrite(out_path, frame.astype("uint8"))
    print(f"Saved {out_path}  (t={t:.3f}s)")


def main():
    config = OmegaConf.load("configs/config.yaml")
    config.train = OmegaConf.load("configs/train/DcmmPPO.yaml")
    config.task = "Catching_TwoStage"
    config.test = True
    config.num_envs = 1
    config.object_eval = True
    config.checkpoint_catching = "assets/models/catch_two_stage.pth"
    config.checkpoint_tracking = "assets/models/track.pth"
    config.rl_device = "cuda:0" if torch.cuda.is_available() else "cpu"

    capture_times = np.linspace(0.0, TOTAL_SIM_TIME, NUM_IMAGES)

    env = SyncVectorEnv([make_env])
    inner = env.envs[0].unwrapped
    inner.video_writer = _DummyVideoWriter()

    output_dir = os.path.join("outputs", "first_person_frames")
    os.makedirs(output_dir, exist_ok=True)

    agent = PPO_Catch_TwoStage(env, output_dir, full_config=config)
    agent.restore_test(config.checkpoint_catching)
    agent.set_eval()

    obs, _ = env.reset()
    agent.obs = {"obs": agent.obs2tensor(obs)}

    next_idx = 0
    save_frame(inner, output_dir, next_idx, capture_times[next_idx])
    next_idx += 1

    while next_idx < NUM_IMAGES:
        res_dict = agent.model_act(agent.obs, inference=True)
        actions = torch.clamp(res_dict["actions"], -1, 1)
        actions = torch.nn.functional.pad(
            actions, (0, agent.full_action_dim - actions.size(1)), value=0
        )
        obs, _, terminates, truncates, _ = env.step(agent.action2dict(actions))
        agent.obs = {"obs": agent.obs2tensor(obs)}

        t = sim_time(inner)
        while next_idx < NUM_IMAGES and t + 1e-9 >= capture_times[next_idx]:
            save_frame(inner, output_dir, next_idx, capture_times[next_idx])
            next_idx += 1

        if t >= TOTAL_SIM_TIME:
            break

        if terminates[0] or truncates[0]:
            obs, _ = env.reset()
            agent.obs = {"obs": agent.obs2tensor(obs)}

    env.close()
    interval = TOTAL_SIM_TIME / (NUM_IMAGES - 1)
    print(
        f"Done. {next_idx} images over {TOTAL_SIM_TIME}s sim time "
        f"(~{interval:.3f}s / ~{interval / inner.Dcmm.model.opt.timestep:.0f} mujoco steps apart)"
    )


if __name__ == "__main__":
    main()
