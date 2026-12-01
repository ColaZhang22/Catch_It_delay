"""Record the three-object distractor scene: one target and two distractors.

Three bodies leave from the same height at the same instant, spread across the
x axis -- left, middle, right -- and fly parallel toward the robot. Only the red
one is the target; the blue sphere and the green capsule are distractors that
the teacher ignores, because the teacher reads privileged state rather than the
image. That is the point of the scene: it is the image that becomes ambiguous,
not the control problem, so it isolates what a visual policy has to solve.

Which lane holds the target is drawn per episode, so the robot has to drive to a
different side each time and the video shows it choosing.

    python record_three_objects.py --episodes 4 --out outputs/three_objects.mp4

Run it through tools/safe_run.sh, and never beside another rendering job.
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("MUJOCO_GL", "egl")

import cv2 as cv
import gymnasium as gym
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

LANE_NAME = {0: "left", 1: "middle", 2: "right"}


class _DummyVideoWriter:
    """Swallows the frames DcmmVecEnv.render() writes to test_video.mp4 on its own."""

    def append_data(self, data):
        pass

    def close(self):
        pass


def make_env(env_time: float, n_distractors: int, span: float):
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
            env_time=env_time,
            steps_per_policy=20,
            n_distractors=n_distractors,
            distractor_span=span,
        )

    return _thunk


def label(frame: np.ndarray, text: str, y: int = 28) -> np.ndarray:
    frame = np.ascontiguousarray(frame)
    cv.putText(frame, text, (12, y), cv.FONT_HERSHEY_SIMPLEX, 0.7,
               (0, 0, 0), 4, cv.LINE_AA)
    cv.putText(frame, text, (12, y), cv.FONT_HERSHEY_SIMPLEX, 0.7,
               (255, 255, 255), 1, cv.LINE_AA)
    return frame


_third_cam = None
_third_renderer = None


def third_person(inner) -> np.ndarray:
    """Over-the-shoulder view, behind the robot and looking down the throw.

    The env's own free camera sits beside the back wall and sees its unlit back
    face (MuJoCo planes are one-sided), so this uses a camera of its own.
    """
    global _third_cam, _third_renderer
    if _third_cam is None:
        _third_cam = mujoco.MjvCamera()
        _third_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        _third_cam.lookat[:] = [0.0, 1.2, 1.0]
        _third_cam.distance = 4.2
        _third_cam.azimuth = 105.0
        _third_cam.elevation = -12.0
        _third_renderer = mujoco.Renderer(inner.Dcmm.model, height=480, width=640)
    _third_renderer.update_scene(inner.Dcmm.data, camera=_third_cam)
    return _third_renderer.render()


def compose(inner, view: str, caption: str) -> np.ndarray:
    first = label(inner.mujoco_renderer.render("rgb_array", camera_name="top"),
                  "head camera")
    first = label(first, caption, y=56)
    if view == "first":
        return first.astype(np.uint8)
    third = third_person(inner)
    h = min(first.shape[0], third.shape[0])
    first = cv.resize(first, (int(first.shape[1] * h / first.shape[0]), h))
    third = cv.resize(third, (int(third.shape[1] * h / third.shape[0]), h))
    return np.concatenate([first, label(third, "third-person")], axis=1).astype(np.uint8)


def caption_for(inner) -> str:
    n = inner.n_distractors + 1
    lane = inner.target_lane
    where = LANE_NAME.get(lane, f"lane {lane}") if n == 3 else f"lane {lane + 1}/{n}"
    return f"target (red) thrown from the {where}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--out", default="outputs/three_objects.mp4")
    parser.add_argument("--env-time", type=float, default=3.0)
    parser.add_argument("--distractors", type=int, default=2,
                        help="extra thrown bodies; 2 gives the three-lane scene")
    parser.add_argument("--span", type=float, default=0.5,
                        help="half-width in metres between the outer lanes")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--view", choices=("first", "both"), default="both")
    parser.add_argument("--no-gif", action="store_true")
    args = parser.parse_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    config = OmegaConf.load("configs/config.yaml")
    config.train = OmegaConf.load("configs/train/DcmmPPO.yaml")
    config.task = "Catching_TwoStage"
    config.test = True
    config.num_envs = 1
    config.object_eval = False
    config.checkpoint_catching = "assets/models/catch_two_stage.pth"
    config.checkpoint_tracking = "assets/models/track.pth"
    config.rl_device = "cuda:0" if torch.cuda.is_available() else "cpu"

    env = SyncVectorEnv([make_env(args.env_time, args.distractors, args.span)])
    inner = env.envs[0].unwrapped
    inner.video_writer = _DummyVideoWriter()
    # a fixed queue makes the recorded episodes reproducible
    inner.episode_seed_queue = list(range(args.seed, args.seed + args.episodes + 2))

    output_dir = os.path.join("outputs", "three_objects")
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)

    agent = PPO_Catch_TwoStage(env, output_dir, full_config=config)
    agent.restore_test(config.checkpoint_catching)
    agent.set_eval()

    m = inner.Dcmm.model
    print(f"scene: {args.distractors + 1} thrown bodies, lanes spanning "
          f"+-{args.span} m   nq={m.nq} nv={m.nv} nu={m.nu}")

    # Level has to cover the frame: 3.0 allows 1620 macroblocks, and the
    # side-by-side view is 80x30 = 2400, which x264 warns about and which strict
    # hardware decoders can refuse. 4.0 covers both views.
    level = "3.0" if args.view == "first" else "4.0"
    writer = imageio.get_writer(
        args.out, fps=int(inner.fps), codec="libx264", quality=8,
        pixelformat="yuv420p", macro_block_size=16,
        output_params=["-profile:v", "baseline", "-level", level,
                       "-movflags", "+faststart"],
    )
    gif_frames = []
    obs, _ = env.reset()
    agent.obs = {"obs": agent.obs2tensor(obs)}
    caption = caption_for(inner)
    print(f"episode 1: {caption}")
    frame = compose(inner, args.view, caption)
    writer.append_data(frame)
    gif_frames.append(frame[::2, ::2])

    episode, steps, caught = 0, 0, 0
    touched = False
    while episode < args.episodes:
        res_dict = agent.model_act(agent.obs, inference=True)
        actions = torch.clamp(res_dict["actions"], -1, 1)
        actions = torch.nn.functional.pad(
            actions, (0, agent.full_action_dim - actions.size(1)), value=0
        )
        obs, _, terminates, truncates, _ = env.step(agent.action2dict(actions))
        agent.obs = {"obs": agent.obs2tensor(obs)}
        touched = touched or bool(inner.step_touch)
        frame = compose(inner, args.view, caption)
        writer.append_data(frame)
        if episode == 0:
            gif_frames.append(frame[::2, ::2])
        steps += 1

        if terminates[0] or truncates[0]:
            episode += 1
            ok = touched and bool(truncates[0])
            caught += int(ok)
            print(f"episode {episode}/{args.episodes}: {steps} steps, "
                  f"{'caught' if ok else 'missed'}")
            steps, touched = 0, False
            if episode < args.episodes:
                obs, _ = env.reset()
                agent.obs = {"obs": agent.obs2tensor(obs)}
                caption = caption_for(inner)
                print(f"episode {episode + 1}: {caption}")

    writer.close()
    env.close()
    print(f"wrote {args.out}  ({frame.shape[1]}x{frame.shape[0]})  "
          f"caught {caught}/{args.episodes}")

    if not args.no_gif:
        gif_path = os.path.splitext(args.out)[0] + ".gif"
        imageio.mimsave(gif_path, gif_frames, duration=1.0 / inner.fps, loop=0)
        print(f"wrote {gif_path}  ({len(gif_frames)} frames, episode 1 only)")


if __name__ == "__main__":
    main()
