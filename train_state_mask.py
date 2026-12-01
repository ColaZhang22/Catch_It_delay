"""Train a sparse state mask against a frozen Catching policy teacher."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
import torch.nn.functional as F
import wandb

import gym_dcmm  # noqa: F401 - registers the environment
from gym_dcmm.algs.ppo_dcmm.models_catch import ActorCritic
from gym_dcmm.algs.ppo_dcmm.models_mask import StateMaskNet
from gym_dcmm.algs.ppo_dcmm.utils import RunningMeanStd


STATE_NAMES = [
    "base_vx", "base_vy",
    "ee_pos_x", "ee_pos_y", "ee_pos_z",
    "ee_quat_w", "ee_quat_x", "ee_quat_y", "ee_quat_z",
    "ee_vel_x", "ee_vel_y", "ee_vel_z",
    "object_pos_x", "object_pos_y", "object_pos_z",
    "object_vel_x", "object_vel_y", "object_vel_z",
] + [f"hand_{i}" for i in range(12)]


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="assets/models/catch_two_stage.pth")
    parser.add_argument("--output-dir", default="outputs/state_mask")
    parser.add_argument("--project", default="CatchIt-StateMask")
    parser.add_argument("--entity", default=None)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--wandb-mode", choices=("online", "offline", "disabled"), default="offline")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-envs", type=int, default=8)
    parser.add_argument("--collect-steps", type=int, default=2500,
                        help="Vector steps; samples = steps * num_envs.")
    parser.add_argument("--val-steps", type=int, default=400)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--lambda-sparse", type=float, default=1e-2)
    parser.add_argument("--lambda-budget", type=float, default=10.0)
    parser.add_argument("--lambda-binary", type=float, default=1e-3)
    parser.add_argument("--lambda-guard", type=float, default=1.0)
    parser.add_argument("--action-tolerance", type=float, default=0.02)
    parser.add_argument("--sparse-warmup-epochs", type=int, default=20)
    parser.add_argument("--temperature-start", type=float, default=1.0)
    parser.add_argument("--temperature-end", type=float, default=0.1)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--target-keep-dims", type=int, default=10,
                        help="Hard per-frame Top-K communication budget.")
    parser.add_argument("--training-mode", choices=("hard_topk", "soft_to_hard"),
                        default="soft_to_hard")
    parser.add_argument("--soft-phase-epochs", type=int, default=70,
                        help="For soft_to_hard, epochs trained with continuous masks.")
    parser.add_argument("--eval-episodes", type=int, default=20)
    return parser.parse_args()


def raw_state(obs):
    return np.concatenate((
        obs["base"]["v_lin_2d"],
        obs["arm"]["ee_pos3d"], obs["arm"]["ee_quat"],
        obs["arm"]["ee_v_lin_3d"],
        obs["object"]["pos3d"], obs["object"]["v_lin_3d"],
        obs["hand"],
    ), axis=1).astype(np.float32, copy=False)


def normalize(state, track_norm, hand_norm):
    return torch.cat((track_norm(state[:, :18]), hand_norm(state[:, 18:])), dim=1)


def policy_mu(policy, state):
    mu, _, _ = policy._actor_critic({
        "obs": state,
        "obs_t": state[:, :18],
        "obs_c": state[:, 2:],
    })
    return mu


def action_to_dict(action):
    action = action.clamp(-1, 1).detach().cpu().numpy()
    return {
        "base": action[:, :2] * 1.5,
        "arm": action[:, 2:6] * 0.025,
        "hand": action[:, 6:] * 0.15,
    }


def build_teacher(checkpoint_path, device):
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    policy = ActorCritic({
        "actor_units": [256, 128], "actions_num": 18,
        "input_shape": (30,), "separate_value_mlp": True,
    }).to(device)
    policy.load_state_dict(checkpoint["model"])
    policy.eval()
    policy.requires_grad_(False)
    track_norm = RunningMeanStd((18,)).to(device)
    hand_norm = RunningMeanStd((12,)).to(device)
    track_norm.load_state_dict(checkpoint["running_mean_std_track"])
    hand_norm.load_state_dict(checkpoint["running_mean_std_hand"])
    track_norm.eval().requires_grad_(False)
    hand_norm.eval().requires_grad_(False)
    return policy, track_norm, hand_norm


def make_env(num_envs):
    return gym.make_vec(
        "gym_dcmm/DcmmVecWorld-v0", num_envs=num_envs, task="Catching",
        camera_name=[], render_per_step=False, render_mode="rgb_array",
        object_name="object", img_size=[112, 112], imshow_cam=False,
        viewer=False, print_obs=False, print_info=False, print_reward=False,
        print_ctrl=False, print_contacts=False, object_eval=False,
        env_time=2.5, steps_per_policy=20,
    )


@torch.no_grad()
def collect_states(env, steps, policy, track_norm, hand_norm, device):
    obs, _ = env.reset()
    chunks = []
    reward_sum = 0.0
    successes = 0
    episodes = 0
    for _ in range(steps):
        state_np = raw_state(obs)
        chunks.append(state_np.copy())
        state = torch.from_numpy(state_np).to(device)
        action = policy_mu(policy, normalize(state, track_norm, hand_norm))
        obs, reward, terminated, truncated, _ = env.step(action_to_dict(action))
        reward_sum += float(np.asarray(reward).sum())
        successes += int(np.asarray(truncated).sum())
        episodes += int(np.logical_or(terminated, truncated).sum())
    states = torch.from_numpy(np.concatenate(chunks)).float()
    return states, {
        "episodes": episodes, "successes": successes,
        "success_rate": successes / max(episodes, 1),
        "mean_step_reward": reward_sum / max(len(states), 1),
    }


def temperature_at(epoch, epochs, start, end):
    if epochs <= 1:
        return end
    fraction = epoch / (epochs - 1)
    return start * (end / start) ** fraction


def sparse_weight_at(epoch, warmup, target):
    if warmup <= 0:
        return target
    return target * min(1.0, epoch / warmup)


def keep_dims_at(epoch, warmup, target, total=30):
    """Linearly tighten the hard communication budget after a short burn-in."""
    if warmup <= 0:
        return target
    fraction = min(1.0, epoch / warmup)
    return int(round(total + fraction * (target - total)))


def action_losses(masked_action, teacher_action, tolerance):
    delta = masked_action - teacher_action
    group_mse = (
        delta[:, :2].square().mean(),
        delta[:, 2:6].square().mean(),
        delta[:, 6:].square().mean(),
    )
    action_loss = sum(group_mse)
    guard_loss = F.relu(delta.abs() - tolerance).square().mean()
    return action_loss, guard_loss, group_mse, delta


@torch.no_grad()
def validate(mask_net, states_cpu, policy, track_norm, hand_norm, device,
             temperature, threshold, top_k):
    mask_net.eval()
    total = 0
    sums = {k: 0.0 for k in (
        "action_mse", "base_mse", "arm_mse", "hand_mse", "max_abs",
        "keep_fraction", "soft_keep_fraction",
    )}
    per_dim_keep = torch.zeros(30, device=device)
    batch_size = 4096
    for start in range(0, len(states_cpu), batch_size):
        raw = states_cpu[start:start + batch_size].to(device)
        state = normalize(raw, track_norm, hand_norm)
        teacher_action = policy_mu(policy, state)
        ste_mask, soft_mask = mask_net.make_mask(
            state, temperature, threshold, hard=True, top_k=top_k)
        hard_mask = (ste_mask >= 0.5).float()
        masked_action = policy_mu(policy, state * hard_mask)
        _, _, groups, delta = action_losses(masked_action, teacher_action, 0.0)
        count = len(raw)
        total += count
        sums["action_mse"] += delta.square().mean().item() * count
        sums["base_mse"] += groups[0].item() * count
        sums["arm_mse"] += groups[1].item() * count
        sums["hand_mse"] += groups[2].item() * count
        sums["max_abs"] = max(sums["max_abs"], delta.abs().max().item())
        sums["keep_fraction"] += hard_mask.mean().item() * count
        sums["soft_keep_fraction"] += soft_mask.mean().item() * count
        per_dim_keep += hard_mask.sum(0)
    metrics = {k: (v if k == "max_abs" else v / total) for k, v in sums.items()}
    metrics["masked_fraction"] = 1.0 - metrics["keep_fraction"]
    metrics["masked_percent"] = 100.0 * metrics["masked_fraction"]
    metrics["kept_dims"] = 30.0 * metrics["keep_fraction"]
    metrics["per_dim_keep"] = (per_dim_keep / total).cpu().tolist()
    return metrics


@torch.no_grad()
def closed_loop_eval(env, mask_net, policy, track_norm, hand_norm, device,
                     temperature, threshold, top_k, target_episodes):
    mask_net.eval()
    obs, _ = env.reset()
    episodes = successes = 0
    reward_sum = 0.0
    kept_sum = frames = 0
    while episodes < target_episodes:
        raw = torch.from_numpy(raw_state(obs)).to(device)
        state = normalize(raw, track_norm, hand_norm)
        ste, soft = mask_net.make_mask(
            state, temperature, threshold, hard=True, top_k=top_k)
        hard = (ste >= 0.5).float()
        action = policy_mu(policy, state * hard)
        obs, reward, terminated, truncated, _ = env.step(action_to_dict(action))
        reward_sum += float(np.asarray(reward).sum())
        kept_sum += int(hard.sum().item())
        frames += hard.shape[0]
        successes += int(np.asarray(truncated).sum())
        episodes += int(np.logical_or(terminated, truncated).sum())
    keep_fraction = kept_sum / max(frames * 30, 1)
    return {
        "episodes": episodes,
        "success_rate": successes / max(episodes, 1),
        "mean_episode_reward": reward_sum / max(episodes, 1),
        "masked_percent": 100.0 * (1.0 - keep_fraction),
        "kept_dims": 30.0 * keep_fraction,
    }


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or time.strftime("mask-%Y%m%d-%H%M%S")
    history_path = output_dir / "metrics.jsonl"

    def log_metrics(metrics, step):
        """Always persist scalar metrics locally, in addition to W&B."""
        wandb.log(metrics, step=step)
        scalars = {key: value for key, value in metrics.items()
                   if isinstance(value, (int, float, bool))}
        with history_path.open("a", encoding="utf-8") as history:
            history.write(json.dumps({"step": step, **scalars}) + "\n")

    run = wandb.init(
        project=args.project, entity=args.entity, name=run_name,
        mode=args.wandb_mode, config=vars(args),
        tags=["state-mask", "zero-delay", "zero-noise", "catching"],
    )
    policy, track_norm, hand_norm = build_teacher(args.checkpoint, device)
    env = make_env(args.num_envs)
    print(f"Collecting {args.collect_steps * args.num_envs} train states...")
    train_states, teacher_rollout = collect_states(
        env, args.collect_steps, policy, track_norm, hand_norm, device)
    print(f"Collecting {args.val_steps * args.num_envs} validation states...")
    val_states, val_teacher_rollout = collect_states(
        env, args.val_steps, policy, track_norm, hand_norm, device)
    log_metrics({f"teacher_rollout/{k}": v for k, v in teacher_rollout.items()}, step=0)
    log_metrics({f"val_teacher_rollout/{k}": v for k, v in val_teacher_rollout.items()}, step=0)

    mask_net = StateMaskNet().to(device)
    optimizer = torch.optim.Adam(mask_net.parameters(), lr=args.learning_rate, eps=1e-5)
    best_score = float("inf")
    global_step = 0
    generator = torch.Generator().manual_seed(args.seed)

    for epoch in range(args.epochs):
        mask_net.train()
        if args.training_mode == "soft_to_hard" and epoch < args.soft_phase_epochs:
            temperature = args.temperature_start
        else:
            hard_epoch = max(0, epoch - args.soft_phase_epochs)
            hard_epochs = max(1, args.epochs - args.soft_phase_epochs)
            temperature = temperature_at(
                hard_epoch, hard_epochs, args.temperature_start,
                max(args.temperature_end, 0.3))
        sparse_weight = sparse_weight_at(
            epoch, args.sparse_warmup_epochs, args.lambda_sparse)
        keep_dims = keep_dims_at(
            epoch, args.sparse_warmup_epochs, args.target_keep_dims)
        target_keep_fraction = keep_dims / 30.0
        permutation = torch.randperm(len(train_states), generator=generator)
        epoch_sums = {"loss": 0.0, "action": 0.0, "sparse": 0.0, "binary": 0.0}
        batches = 0
        for start in range(0, len(train_states), args.batch_size):
            indices = permutation[start:start + args.batch_size]
            raw = train_states[indices].to(device)
            state = normalize(raw, track_norm, hand_norm)
            with torch.no_grad():
                teacher_action = policy_mu(policy, state)
            if args.training_mode == "soft_to_hard" and epoch < args.soft_phase_epochs:
                applied_mask, soft_mask = mask_net.make_mask(
                    state, temperature, args.threshold, hard=False)
            else:
                applied_mask, soft_mask = mask_net.make_mask(
                    state, temperature, args.threshold, hard=True,
                    top_k=args.target_keep_dims)
            masked_action = policy_mu(policy, state * applied_mask)
            action_loss, guard_loss, _, _ = action_losses(
                masked_action, teacher_action, args.action_tolerance)
            sparse_loss = soft_mask.mean()
            budget_loss = (soft_mask.mean(dim=1) - target_keep_fraction).square().mean()
            binary_loss = (soft_mask * (1.0 - soft_mask)).mean()
            loss = action_loss + args.lambda_guard * guard_loss \
                + sparse_weight * sparse_loss + args.lambda_budget * budget_loss \
                + args.lambda_binary * binary_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(mask_net.parameters(), 1.0)
            optimizer.step()
            epoch_sums["loss"] += loss.item()
            epoch_sums["action"] += action_loss.item()
            epoch_sums["sparse"] += sparse_loss.item()
            epoch_sums["binary"] += binary_loss.item()
            batches += 1
            global_step += 1

        val = validate(
            mask_net, val_states, policy, track_norm, hand_norm, device,
            temperature, args.threshold, keep_dims)
        log = {
            "epoch": epoch,
            "train/total_loss": epoch_sums["loss"] / batches,
            "train/action_loss": epoch_sums["action"] / batches,
            "train/soft_keep_fraction": epoch_sums["sparse"] / batches,
            "train/binary_loss": epoch_sums["binary"] / batches,
            "schedule/temperature": temperature,
            "schedule/lambda_sparse": sparse_weight,
            "schedule/top_k": keep_dims,
            "schedule/target_keep_fraction": target_keep_fraction,
            "schedule/is_hard_phase": int(epoch >= args.soft_phase_epochs),
        }
        log.update({f"val/{k}": v for k, v in val.items() if k != "per_dim_keep"})
        log_metrics(log, step=global_step)
        print(
            f"epoch={epoch:03d} loss={log['train/total_loss']:.6f} "
            f"action_mse={val['action_mse']:.6f} "
            f"masked={val['masked_percent']:.1f}% kept={val['kept_dims']:.1f}/30")

        # Prefer action fidelity, and sparsity among masks inside a small error budget.
        score = val["action_mse"]
        payload = {
            "mask_model": mask_net.state_dict(), "optimizer": optimizer.state_dict(),
            "epoch": epoch, "global_step": global_step, "args": vars(args),
            "validation": val, "state_names": STATE_NAMES,
        }
        torch.save(payload, output_dir / "last.pth")
        # Do not select an early all-state checkpoint as the best sparse model.
        at_target_budget = keep_dims == args.target_keep_dims
        in_comparable_phase = (
            args.training_mode == "hard_topk" or epoch >= args.soft_phase_epochs)
        if at_target_budget and in_comparable_phase and score < best_score:
            best_score = score
            torch.save(payload, output_dir / "best.pth")

    # Evaluate and export the best checkpoint at the target sparse budget,
    # rather than the potentially degraded final optimization epoch.
    best_payload = torch.load(output_dir / "best.pth", map_location=device,
                              weights_only=False)
    mask_net.load_state_dict(best_payload["mask_model"])
    final_temperature = max(args.temperature_end, 0.3)
    final_val = validate(
        mask_net, val_states, policy, track_norm, hand_norm, device,
        final_temperature, args.threshold, args.target_keep_dims)
    per_dim_table = wandb.Table(
        columns=["state_index", "state_name", "keep_percent", "mask_percent"],
        data=[[i, name, 100 * keep, 100 * (1 - keep)]
              for i, (name, keep) in enumerate(zip(STATE_NAMES, final_val["per_dim_keep"]))],
    )
    wandb.log({"analysis/state_dimension_masking": per_dim_table}, step=global_step)

    eval_metrics = closed_loop_eval(
        env, mask_net, policy, track_norm, hand_norm, device,
        final_temperature, args.threshold, args.target_keep_dims,
        args.eval_episodes)
    log_metrics({f"closed_loop/{k}": v for k, v in eval_metrics.items()}, step=global_step)
    summary = {"validation": final_val, "closed_loop": eval_metrics,
               "teacher_rollout": teacher_rollout, "run_name": run_name}
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if args.wandb_mode != "disabled":
        artifact = wandb.Artifact(f"{run_name}-mask", type="model")
        artifact.add_file(str(output_dir / "best.pth"))
        artifact.add_file(str(output_dir / "summary.json"))
        run.log_artifact(artifact)
    run.summary["masked_percent"] = final_val["masked_percent"]
    run.summary["kept_dims"] = final_val["kept_dims"]
    run.summary["closed_loop_success_rate"] = eval_metrics["success_rate"]
    env.close()
    wandb.finish()


if __name__ == "__main__":
    main()
