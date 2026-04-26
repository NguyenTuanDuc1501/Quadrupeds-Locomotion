import argparse
import os
import pickle

import pygame
import torch

from go2_env import Go2Env
from rsl_rl.runners import OnPolicyRunner

import genesis as gs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="go2-walking")
    parser.add_argument("--ckpt", type=int, default=100)
    parser.add_argument("--device", type=str, default="cpu", choices=["cuda:0", "cpu"])
    args = parser.parse_args()

    gs.init(
        backend=gs.constants.backend.gpu
        if args.device == "cuda:0"
        else gs.constants.backend.cpu
    )

    log_dir = f"logs/{args.exp_name}"

    env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(
        open(f"logs/{args.exp_name}/cfgs.pkl", "rb")
    )

    reward_cfg["reward_scales"] = {}

    env_cfg["termination_if_roll_greater_than"] = 50
    env_cfg["termination_if_pitch_greater_than"] = 50

    env = Go2Env(
        num_envs=1,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=True,
    )

    runner = OnPolicyRunner(env, train_cfg, log_dir, device=args.device)
    resume_path = os.path.join(log_dir, f"model_{args.ckpt}.pt")
    runner.load(resume_path)

    policy = runner.get_inference_policy(device=args.device)

    obs, _ = env.reset()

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
    print("SPACE : Nhảy")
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
            jump_height = 0.0
            jump_flag = 0.0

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

            if keys[pygame.K_SPACE]:
                jump_height = 1.0
                jump_flag = 1.5

            if keys[pygame.K_r]:
                obs, _ = env.reset()
                continue

            env.commands = torch.tensor(
                [[lin_x, lin_y, ang_z, jump_height, jump_flag]],
                device=args.device,
            )

            actions = policy(obs)
            obs, _, rews, dones, infos = env.step(actions, is_train=False)

            if dones.any():
                obs, _ = env.reset()


if __name__ == "__main__":
    main()
