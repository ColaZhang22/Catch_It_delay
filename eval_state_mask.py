"""Closed-loop evaluation for a trained sparse state-mask checkpoint."""

import argparse
import json
from pathlib import Path

import torch

from gym_dcmm.algs.ppo_dcmm.models_mask import StateMaskNet
from train_state_mask import build_teacher, closed_loop_eval, make_env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mask-checkpoint", required=True)
    parser.add_argument("--teacher-checkpoint", default="assets/models/catch_two_stage.pth")
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    device = torch.device(args.device)
    payload = torch.load(args.mask_checkpoint, map_location=device, weights_only=False)
    train_args = payload["args"]
    mask_net = StateMaskNet().to(device)
    mask_net.load_state_dict(payload["mask_model"])
    policy, track_norm, hand_norm = build_teacher(args.teacher_checkpoint, device)
    env = make_env(args.num_envs)
    metrics = closed_loop_eval(
        env, mask_net, policy, track_norm, hand_norm, device,
        max(train_args["temperature_end"], 0.3), train_args["threshold"],
        train_args["target_keep_dims"], args.episodes)
    env.close()
    result = {
        "mask_checkpoint": args.mask_checkpoint,
        "training_epoch": payload["epoch"],
        "offline_validation": payload["validation"],
        "closed_loop": metrics,
    }
    print(json.dumps(result, indent=2))
    output = args.output or str(Path(args.mask_checkpoint).with_name("best_eval.json"))
    Path(output).write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
