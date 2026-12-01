"""Record a catching demo: first-person head camera next to a third-person view.

Used to eyeball the background room added to the scene XMLs.

    python record_bg_demo.py --episodes 3 --out outputs/background_demo.mp4
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2 as cv
import gymnasium as gym
import background_actors
import gym_dcmm  # noqa: F401  (registers the env)
import imageio
import mujoco
import numpy as np
import torch
from gymnasium.vector import SyncVectorEnv
from omegaconf import OmegaConf

from gym_dcmm.algs.ppo_dcmm.ppo_dcmm_catch_two_stage import PPO_Catch_TwoStage

OmegaConf.register_new_resolver(
    "resolve_default", lambda default, arg: default if arg == "" else arg
)


class _DummyVideoWriter:
    """Swallows the frames DcmmVecEnv.render() writes to test_video.mp4 on its own."""

    def append_data(self, data):
        pass

    def close(self):
        pass


def make_env(object_eval: bool, env_time: float):
    def _thunk():
        return gym.make(
            "gym_dcmm/DcmmVecWorld-v0",
            task="Catching",
            camera_name=["top"],
            render_mode="rgb_array",
            render_per_step=False,
            img_size=(480, 640),
            imshow_cam=False,
            viewer=False,
            object_eval=object_eval,
            env_time=env_time,
            steps_per_policy=20,
        )

    return _thunk


def label(frame: np.ndarray, text: str) -> np.ndarray:
    frame = np.ascontiguousarray(frame)
    cv.putText(frame, text, (12, 28), cv.FONT_HERSHEY_SIMPLEX, 0.7,
               (0, 0, 0), 4, cv.LINE_AA)
    cv.putText(frame, text, (12, 28), cv.FONT_HERSHEY_SIMPLEX, 0.7,
               (255, 255, 255), 1, cv.LINE_AA)
    return frame


_third_cam = None
_third_renderer = None


def third_person(inner) -> np.ndarray:
    """Over-the-shoulder view: behind the robot, looking the way the ball comes from.

    The env's own free camera sits beside the back wall and sees its unlit back face
    (MuJoCo planes are one-sided), so this demo uses its own camera instead.
    """
    global _third_cam, _third_renderer
    if _third_cam is None:
        import mujoco

        _third_cam = mujoco.MjvCamera()
        _third_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        _third_cam.lookat[:] = [0.0, 1.2, 0.9]
        _third_cam.distance = 4.5
        _third_cam.azimuth = 105.0  # behind the robot, looking the way the ball comes from
        _third_cam.elevation = -12.0
        _third_renderer = mujoco.Renderer(inner.Dcmm.model, height=480, width=640)
    _third_renderer.update_scene(inner.Dcmm.data, camera=_third_cam)
    return _third_renderer.render()


def scenery_geoms(model) -> list[str]:
    names = (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, i) for i in range(model.ngeom))
    return [n for n in names if n and (n.startswith("bg_") or n == "back_wall")]


def scene_style(model) -> str:
    """Identify the background from the geoms actually compiled into the model.

    Read back from the model rather than the XML text: DcmmVecEnv._reset_object()
    round-trips the scene through ElementTree on the way in, which drops comments.
    """
    names = set(scenery_geoms(model))
    if "bg_facade" in names:
        return "street"
    if "bg_rack_post_a" in names:
        return "warehouse"
    if "back_wall" in names:
        return "wall"
    return "none"


def compose(inner, view: str, style: str, actors=None) -> np.ndarray:
    if actors:
        # pose the background robots for this frame; they are mocap bodies, so this
        # only moves what gets drawn, never the simulation
        background_actors.step(inner.Dcmm.model, inner.Dcmm.data, actors=actors)
        mujoco.mj_forward(inner.Dcmm.model, inner.Dcmm.data)
    first = inner.mujoco_renderer.render("rgb_array", camera_name="top")
    first = label(first, f"head camera - background: {style}")
    if view == "first":
        return first.astype(np.uint8)
    third = third_person(inner)
    h = min(first.shape[0], third.shape[0])
    first = cv.resize(first, (int(first.shape[1] * h / first.shape[0]), h))
    third = cv.resize(third, (int(third.shape[1] * h / third.shape[0]), h))
    return np.concatenate([first, label(third, "third-person")], axis=1).astype(np.uint8)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--out", default="outputs/background_demo.mp4")
    parser.add_argument("--env-time", type=float, default=3.0)
    parser.add_argument("--object-eval", action="store_true",
                        help="use the unseen evaluation meshes instead of the training shapes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--view", choices=("first", "both"), default="first",
                        help="'first' writes the 640x480 head camera on its own; "
                             "'both' puts a third-person view beside it")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    config = OmegaConf.load("configs/config.yaml")
    config.train = OmegaConf.load("configs/train/DcmmPPO.yaml")
    config.task = "Catching_TwoStage"
    config.test = True
    config.num_envs = 1
    config.object_eval = args.object_eval
    config.checkpoint_catching = "assets/models/catch_two_stage.pth"
    config.checkpoint_tracking = "assets/models/track.pth"
    config.rl_device = "cuda:0" if torch.cuda.is_available() else "cpu"

    env = SyncVectorEnv([make_env(args.object_eval, args.env_time)])
    inner = env.envs[0].unwrapped
    inner.video_writer = _DummyVideoWriter()

    output_dir = os.path.join("outputs", "bg_demo")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    agent = PPO_Catch_TwoStage(env, output_dir, full_config=config)
    agent.restore_test(config.checkpoint_catching)
    agent.set_eval()

    style = scene_style(inner.Dcmm.model)
    actors = background_actors.collect(inner.Dcmm.model)
    print(f"scene background: {style} "
          f"({len(scenery_geoms(inner.Dcmm.model))} scenery geoms, "
          f"{len(actors or {})} moving robots)")

    # Baseline profile + faststart: imageio's default High-profile stream with the
    # moov atom at the end of the file does not play in every viewer.
    writer = imageio.get_writer(
        args.out, fps=int(inner.fps), codec="libx264", quality=8,
        pixelformat="yuv420p", macro_block_size=16,
        output_params=["-profile:v", "baseline", "-level", "3.0",
                       "-movflags", "+faststart"],
    )
    gif_frames = []
    obs, _ = env.reset()
    agent.obs = {"obs": agent.obs2tensor(obs)}
    frame = compose(inner, args.view, style, actors)
    writer.append_data(frame)
    gif_frames.append(frame[::2, ::2])

    episode, steps = 0, 0
    while episode < args.episodes:
        res_dict = agent.model_act(agent.obs, inference=True)
        actions = torch.clamp(res_dict["actions"], -1, 1)
        actions = torch.nn.functional.pad(
            actions, (0, agent.full_action_dim - actions.size(1)), value=0
        )
        obs, _, terminates, truncates, _ = env.step(agent.action2dict(actions))
        agent.obs = {"obs": agent.obs2tensor(obs)}
        frame = compose(inner, args.view, style, actors)
        writer.append_data(frame)
        if episode == 0:
            gif_frames.append(frame[::2, ::2])
        steps += 1

        if terminates[0] or truncates[0]:
            episode += 1
            print(f"episode {episode}/{args.episodes} done after {steps} policy steps")
            steps = 0
            if episode < args.episodes:
                obs, _ = env.reset()
                agent.obs = {"obs": agent.obs2tensor(obs)}

    writer.close()
    env.close()

    # half-size GIF of the first episode, for viewers that will not play the mp4
    gif_path = os.path.splitext(args.out)[0] + ".gif"
    imageio.mimsave(gif_path, gif_frames, duration=1.0 / inner.fps, loop=0)

    print(f"wrote {args.out}  ({frame.shape[1]}x{frame.shape[0]}, background: {style})")
    print(f"wrote {gif_path}  ({gif_frames[0].shape[1]}x{gif_frames[0].shape[0]}, "
          f"{len(gif_frames)} frames, episode 1 only)")


if __name__ == "__main__":
    main()
