import os
os.environ['LD_LIBRARY_PATH'] = '/usr/lib/wsl/lib:' + os.environ.get('LD_LIBRARY_PATH', '')
os.environ['GS_BACKEND'] = 'gpu'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

import argparse
import pickle

import pygame
import torch

# Check CUDA BEFORE importing genesis
if not torch.cuda.is_available():
    raise RuntimeError("[ERROR] CUDA GPU is required but not available.")
print(f"[GPU] Detected: {torch.cuda.get_device_name(0)}")

from go2_env import Go2Env
from rsl_rl.runners import OnPolicyRunner

import genesis as gs


def build_obs(env, obs_cfg, device):
    """Build observation tensor đúng kích thước theo num_obs trong config.
    - 45 obs: ang_vel(3) + gravity(3) + commands(3) + dof_pos(12) + dof_vel(12) + actions(12)
    - 48 obs: lin_vel(3) + ang_vel(3) + gravity(3) + commands(3) + dof_pos(12) + dof_vel(12) + actions(12)
    """
    num_obs = obs_cfg["num_obs"]
    obs_scales = obs_cfg["obs_scales"]
    commands_scale = torch.tensor(
        [obs_scales["lin_vel"], obs_scales["lin_vel"], obs_scales["ang_vel"]],
        device=device,
    )

    if num_obs == 48:
        # Model cũ: có thêm base_lin_vel ở đầu
        obs = torch.cat([
            env.base_lin_vel * obs_scales["lin_vel"],          # 3
            env.base_ang_vel * obs_scales["ang_vel"],          # 3
            env.projected_gravity,                              # 3
            env.commands[:, :3] * commands_scale,               # 3
            (env.dof_pos - env.default_dof_pos) * obs_scales["dof_pos"],  # 12
            env.dof_vel * obs_scales["dof_vel"],               # 12
            env.actions,                                        # 12
        ], dim=-1)
        return obs.to(device)
    else:
        # Model mới (45): dùng obs_buf mặc định
        return env.obs_buf.to(device)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="go2-walking")
    parser.add_argument("--ckpt", type=int, default=100)
    parser.add_argument("--device", type=str, default="cuda:0", choices=["cuda:0", "cpu"])
    args = parser.parse_args()

    gs.init(logging_level="warning", backend=gs.cuda)

    log_dir = f"logs/{args.exp_name}"

    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(
        open(f"logs/{args.exp_name}/cfgs.pkl", "rb")
    )

    reward_cfg["reward_scales"] = {}

    # ── Eval mode: dùng ngưỡng rộng để robot không bị reset khi nghiêng nhẹ ──
    env_cfg["termination_if_roll_greater_than"]  = 50
    env_cfg["termination_if_pitch_greater_than"] = 50
    env_cfg.setdefault("termination_if_height_lower_than",    0.08)
    env_cfg.setdefault("termination_if_gravity_z_greater_than", 0.5)
    reward_cfg.setdefault("tracking_upright_gravity_threshold", -0.3)
    reward_cfg.setdefault("tracking_min_height",                 0.10)

    env = Go2Env(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=True,
        device=args.device,
    )

    runner = OnPolicyRunner(env, train_cfg, log_dir, device=args.device)
    resume_path = os.path.join(log_dir, f"model_{args.ckpt}.pt")
    runner.load(resume_path)

    policy = runner.get_inference_policy(device=args.device)

    env.reset()
    obs = build_obs(env, obs_cfg, args.device)
    print(f"[INFO] num_obs từ config: {obs_cfg['num_obs']}, obs shape thực tế: {obs.shape}")

    pygame.init()
    screen = pygame.display.set_mode((400, 200))
    pygame.display.set_caption("Go2 Keyboard Control")

    print("=" * 50)
    print("Keyboard control:")
    print("W : Đi tới")
    print("S : Đi lùi")
    print("A : Quay trái")
    print("D : Quay phải")
    print("Q : Đi ngang trái")
    print("E : Đi ngang phải")
    print("R : Reset robot")
    print("ESC : Thoát")
    print("=" * 50)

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

            lin_x = 0.0
            lin_y = 0.0
            ang_z = 0.0

            if keys[pygame.K_w]:
                lin_x = 2.0

            if keys[pygame.K_s]:
                lin_x = -1.5

            if keys[pygame.K_q]:
                lin_y = 1.0

            if keys[pygame.K_e]:
                lin_y = -1.0

            if keys[pygame.K_a]:
                ang_z = 1.5

            if keys[pygame.K_d]:
                ang_z = -1.5

            if keys[pygame.K_r]:
                env.reset()
                obs = build_obs(env, obs_cfg, args.device)
                continue

            env.commands = torch.tensor(
                [[lin_x, lin_y, ang_z]],
                device=args.device,
            )

            actions = policy(obs)
            env.step(actions, is_train=False)
            obs = build_obs(env, obs_cfg, args.device)

            if env.reset_buf.any():
                env.reset_idx(env.reset_buf.nonzero(as_tuple=False).flatten())
                obs = build_obs(env, obs_cfg, args.device)


if __name__ == "__main__":
    main()
