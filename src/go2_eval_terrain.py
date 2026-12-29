"""
go2_eval_terrain.py — Đánh giá robot Go2 trên địa hình có chướng ngại vật

Scene layout (robot khởi đầu tại x=0, nhìn về hướng +X):
  [robot] ──flat── [bậc thang 8cm] ──platform── [dốc 20°] ──────>
   x=0             x=1.5-2.0m       x=2.0-3.2m    x=3.2-4.6m

Chạy: python go2_eval_terrain.py --ckpt 40800
"""

import os
os.environ['LD_LIBRARY_PATH'] = '/usr/lib/wsl/lib:' + os.environ.get('LD_LIBRARY_PATH', '')
os.environ['GS_BACKEND'] = 'gpu'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import argparse
import pickle

import pygame
import torch

if not torch.cuda.is_available():
    raise RuntimeError("[ERROR] CUDA GPU is required but not available.")
print(f"[GPU] Detected: {torch.cuda.get_device_name(0)}")

from go2_env import Go2Env
from rsl_rl.runners import OnPolicyRunner

import genesis as gs


def build_obs(env, obs_cfg, device):
    num_obs    = obs_cfg["num_obs"]
    obs_scales = obs_cfg["obs_scales"]
    commands_scale = torch.tensor(
        [obs_scales["lin_vel"], obs_scales["lin_vel"], obs_scales["ang_vel"]],
        device=device,
    )
    if num_obs == 48:
        obs = torch.cat([
            env.base_lin_vel * obs_scales["lin_vel"],
            env.base_ang_vel * obs_scales["ang_vel"],
            env.projected_gravity,
            env.commands[:, :3] * commands_scale,
            (env.dof_pos - env.default_dof_pos) * obs_scales["dof_pos"],
            env.dof_vel * obs_scales["dof_vel"],
            env.actions,
        ], dim=-1)
        return obs.to(device)
    else:
        return env.obs_buf.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="go2-walking")
    parser.add_argument("--ckpt",   type=int, default=40800)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    gs.init(logging_level="warning", backend=gs.cuda)

    log_dir = f"logs/{args.exp_name}"
    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(
        open(f"{log_dir}/cfgs.pkl", "rb")
    )

    # Eval mode — nới lỏng điều kiện kết thúc episode để robot không reset quá sớm
    reward_cfg["reward_scales"] = {}
    env_cfg["termination_if_roll_greater_than"]  = 60
    env_cfg["termination_if_pitch_greater_than"] = 60
    env_cfg.setdefault("termination_if_height_lower_than",     0.05)
    env_cfg.setdefault("termination_if_gravity_z_greater_than", 0.6)
    reward_cfg.setdefault("tracking_upright_gravity_threshold", -0.3)
    reward_cfg.setdefault("tracking_min_height",                 0.05)

    # ── Khởi tạo môi trường CÓ địa hình ──────────────────────────────────────
    env = Go2Env(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=True,
        device=args.device,
        add_terrain=True,        # <-- BẬT địa hình
    )

    runner = OnPolicyRunner(env, train_cfg, log_dir, device=args.device)
    resume_path = os.path.join(log_dir, f"model_{args.ckpt}.pt")
    runner.load(resume_path)
    policy = runner.get_inference_policy(device=args.device)

    env.reset()
    obs = build_obs(env, obs_cfg, args.device)
    print(f"[INFO] Model: model_{args.ckpt}.pt | obs dim: {obs.shape[-1]}")

    pygame.init()
    screen = pygame.display.set_mode((420, 220))
    pygame.display.set_caption(f"Go2 Terrain Test — model_{args.ckpt}")

    print("=" * 52)
    print("  Terrain: bậc thang 8cm (x≈1.5m) + dốc 20° (x≈3.2m)")
    print("─" * 52)
    print("  W   : Đi tới       S : Đi lùi")
    print("  A   : Quay trái    D : Quay phải")
    print("  Q   : Sang trái    E : Sang phải")
    print("  R   : Reset robot  ESC : Thoát")
    print("=" * 52)

    with torch.no_grad():
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    pygame.quit()
                    return

            keys = pygame.key.get_pressed()
            if keys[pygame.K_ESCAPE]:
                pygame.quit()
                return

            lin_x, lin_y, ang_z = 0.0, 0.0, 0.0

            if keys[pygame.K_w]:  lin_x =  2.0
            if keys[pygame.K_s]:  lin_x = -1.5
            if keys[pygame.K_q]:  lin_y =  1.0
            if keys[pygame.K_e]:  lin_y = -1.0
            if keys[pygame.K_a]:  ang_z =  1.5
            if keys[pygame.K_d]:  ang_z = -1.5

            if keys[pygame.K_r]:
                env.reset()
                obs = build_obs(env, obs_cfg, args.device)
                continue

            env.commands = torch.tensor(
                [[lin_x, lin_y, ang_z]], device=args.device
            )

            actions = policy(obs)
            env.step(actions, is_train=False)
            obs = build_obs(env, obs_cfg, args.device)

            if env.reset_buf.any():
                env.reset_idx(env.reset_buf.nonzero(as_tuple=False).flatten())
                obs = build_obs(env, obs_cfg, args.device)


if __name__ == "__main__":
    main()
