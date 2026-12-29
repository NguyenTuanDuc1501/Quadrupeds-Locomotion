import os
import sys

# NOTE: LD_LIBRARY_PATH chỉ cần trên WSL2; bỏ qua trên Linux thuần (Kaggle/Ubuntu)
if os.path.exists('/usr/lib/wsl/lib'):
    os.environ['LD_LIBRARY_PATH'] = '/usr/lib/wsl/lib:' + os.environ.get('LD_LIBRARY_PATH', '')
os.environ['GS_BACKEND'] = 'gpu'
os.environ['CUDA_VISIBLE_DEVICES'] = '0'

# Auto-inject rsl_rl path — hoạt động cả local lẫn Kaggle
_script_dir = os.path.dirname(os.path.abspath(__file__))
for _candidate in [
    os.path.join(_script_dir, '..', 'rsl_rl'),          # local: quadrupeds_locomotion/rsl_rl
    '/kaggle/working/rsl_rl',                            # Kaggle working dir
    os.path.join(_script_dir, 'rsl_rl'),
]:
    _candidate = os.path.normpath(_candidate)
    if os.path.isdir(_candidate) and _candidate not in sys.path:
        sys.path.insert(0, _candidate)
        break

import argparse
import pickle
import shutil
import torch

# Check CUDA BEFORE importing genesis — Quadrants (used by genesis) can corrupt CUDA state after import
if not torch.cuda.is_available():
    raise RuntimeError("[ERROR] CUDA GPU is required but not available. Check NVIDIA driver and LD_LIBRARY_PATH.")
print(f"[GPU] Detected: {torch.cuda.get_device_name(0)}")

from go2_env import Go2Env
from rsl_rl.runners import OnPolicyRunner

import genesis as gs


def get_train_cfg(exp_name, max_iterations):

    train_cfg_dict = {
        "algorithm": {
            "clip_param": 0.2,
            "desired_kl": 0.01,
            "entropy_coef": 0.01,
            "gamma": 0.99,
            "lam": 0.95,
            "learning_rate": 0.001,
            "max_grad_norm": 1.0,
            "num_learning_epochs": 5,
            "num_mini_batches": 4,
            "schedule": "adaptive",
            "use_clipped_value_loss": True,
            "value_loss_coef": 1.0,
        },
        "init_member_classes": {},
        "policy": {
            "activation": "elu",
            "actor_hidden_dims": [512, 256, 128],
            "critic_hidden_dims": [512, 256, 128],
            "init_noise_std": 1.0,
        },
        "runner": {
            "algorithm_class_name": "PPO",
            "checkpoint": -1,
            "experiment_name": exp_name,
            "load_run": -1,
            "log_interval": 1,
            "max_iterations": max_iterations,
            "num_steps_per_env": 24,
            "policy_class_name": "ActorCritic",
            "record_interval": -1,
            "resume": False,
            "resume_path": None,
            "run_name": "",
            "runner_class_name": "runner_class_name",
            "save_interval": 100,
        },
        "runner_class_name": "OnPolicyRunner",
        "seed": 1,
    }

    return train_cfg_dict


def get_cfgs():
    env_cfg = {
        "num_actions": 12,
        # joint/link names
        "default_joint_angles": {  # [rad]
            "FL_hip_joint": 0.0,
            "FR_hip_joint": 0.0,
            "RL_hip_joint": 0.0,
            "RR_hip_joint": 0.0,
            "FL_thigh_joint": 0.8,
            "FR_thigh_joint": 0.8,
            "RL_thigh_joint": 0.8,
            "RR_thigh_joint": 0.8,
            "FL_calf_joint": -1.5,
            "FR_calf_joint": -1.5,
            "RL_calf_joint": -1.5,
            "RR_calf_joint": -1.5,
        },
        "dof_names": [
            "FR_hip_joint",
            "FR_thigh_joint",
            "FR_calf_joint",
            "FL_hip_joint",
            "FL_thigh_joint",
            "FL_calf_joint",
            "RR_hip_joint",
            "RR_thigh_joint",
            "RR_calf_joint",
            "RL_hip_joint",
            "RL_thigh_joint",
            "RL_calf_joint",
        ],
        # PD — v5: giảm Kp + tăng Kd để giảm jitter (giảm chấn tốt hơn)
        "kp": 50.0,   # 60→50: giảm độ cứng để bớt gồng cơ
        "kd": 2.5,    # 2.0→2.5: tăng damping, triệt tiêu dao động tốt hơn
        # termination
        "termination_if_roll_greater_than": 30,  # degree
        "termination_if_pitch_greater_than": 30,
        # Anti-hacking termination thresholds
        "termination_if_height_lower_than": 0.12,
        "termination_if_gravity_z_greater_than": -0.2,
        # base pose
        "base_init_pos": [0.0, 0.0, 0.42],
        "base_init_quat": [1.0, 0.0, 0.0, 0.0],
        "episode_length_s": 20.0,
        "resampling_time_s": 4.0,
        "action_scale": 0.25,   # 0.5→0.25: giảm biên độ hành động, ngăn lệnh quá gắt
        "simulate_action_latency": True,
        "clip_actions": 100.0,
    }
    obs_cfg = {
        "num_obs": 45,  # 3(ang_vel) + 3(gravity) + 3(commands) + 12(dof_pos) + 12(dof_vel) + 12(actions)
        "obs_scales": {
            "lin_vel": 2.0,
            "ang_vel": 0.25,
            "dof_pos": 1.0,
            "dof_vel": 0.05,
        },
    }
    reward_cfg = {
        "tracking_sigma": 0.25,
        "base_height_target": 0.34,
        "feet_height_target": 0.075,
        # Anti-hacking: KHÓA reward vận tốc theo tư thế
        "tracking_upright_gravity_threshold": -0.7,
        "tracking_min_height": 0.28,
        "reward_scales": {
            # ═══ Core: Thưởng đi đúng (CHỈ khi đứng thẳng) ═══
            "tracking_lin_vel": 2.0,
            "tracking_ang_vel": 0.5,
            "alive_reward": 2.0,
            # ═══ Phạt tư thế xấu ═══
            "base_height": -50.0,
            "lin_vel_z": -1.0,
            "orientation": -3.0,
            "pitch_penalty": -5.0,
            "hip_abduction": -3.0,
            "similar_to_default": -0.2,
            # ═══ Smoothness & Relaxing (v5 TĂNG MẠNH) ═══
            "action_rate": -0.05,            # -0.005→-0.05: phạt mạnh thay đổi action đột ngột
            "action_smoothness": -0.05,      # MỚI: phạt đạo hàm bậc 2 (gia tốc action)
            "smoothness": -0.01,
            "torque_penalty": -0.0002,       # -0.00005→-0.0002: phạt gấp 4x torque → ít gồng cơ
            "foot_clearance": 0.5,
        },
    }
    command_cfg = {
        "num_commands": 3,  # [lin_vel_x, lin_vel_y, ang_vel]
        "lin_vel_x_range": [-1.0, 2.0],
        "lin_vel_y_range": [-0.5, 0.5],
        "ang_vel_range": [-0.6, 0.6],
    }

    return env_cfg, obs_cfg, reward_cfg, command_cfg


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("-e", "--exp_name", type=str, default="go2-walking")
    parser.add_argument("-B", "--num_envs", type=int, default=3072)
    parser.add_argument("--max_iterations", type=int, default=10000)
    parser.add_argument("--device", type=str, default="cuda:0", help="device to use: 'cpu' or 'cuda:0'")
    parser.add_argument("--resume_path", type=str, default=None, help="Path to checkpoint .pt file to resume training from")
    args = parser.parse_args()

    # Force CUDA backend — gs.cuda raises immediately if unavailable (no silent CPU fallback)
    gs.init(logging_level="warning", backend=gs.cuda)

    log_dir = f"logs/{args.exp_name}"
    env_cfg, obs_cfg, reward_cfg, command_cfg = get_cfgs()
    train_cfg = get_train_cfg(args.exp_name, args.max_iterations)

    if args.resume_path is None:
        if os.path.exists(log_dir):
            shutil.rmtree(log_dir)
    os.makedirs(log_dir, exist_ok=True)

    env = Go2Env(
        num_envs=args.num_envs,
        env_cfg=env_cfg,
        obs_cfg=obs_cfg,
        reward_cfg=reward_cfg,
        command_cfg=command_cfg,
        show_viewer=False,   # HEADLESS — bắt buộc trên Kaggle / server không màn hình
        device=args.device,
    )

    runner = OnPolicyRunner(env, train_cfg, log_dir, device=args.device)

    if args.resume_path is not None:
        print(f"[Resume] Loading checkpoint from: {args.resume_path}")
        runner.load(args.resume_path)

        # Fix: đọc số iteration từ tên file (model_29200.pt → 29200)
        # thay vì dùng giá trị lưu trong checkpoint (bị bug, luôn là 5000)
        try:
            fname = os.path.basename(args.resume_path)           # "model_29200.pt"
            iter_from_name = int(fname.replace("model_", "").replace(".pt", ""))
            runner.current_learning_iteration = iter_from_name
            print(f"[Resume] Iteration counter set to: {iter_from_name} (from filename)")
        except Exception:
            print(f"[Resume] Could not parse iter from filename, using stored: {runner.current_learning_iteration}")

    # Tính số iterations còn lại để tránh train lại từ đầu khi resume
    start_iter = runner.current_learning_iteration
    remaining   = args.max_iterations - start_iter
    if remaining <= 0:
        print(f"[Skip] Already reached {start_iter} iterations (target={args.max_iterations}). Nothing to do.")
        return
    print(f"[Train] Starting from iter {start_iter}, running {remaining} more → target {args.max_iterations}")
    runner.learn(num_learning_iterations=remaining, init_at_random_ep_len=True)



if __name__ == "__main__":
    main()

"""
# training (from scratch)
python go2_train.py

# resume from a checkpoint
python go2_train.py --resume_path ../logs/go2-walking/model_10000.pt

# resume + tiếp tục thêm N iterations
python go2_train.py --resume_path ../logs/go2-walking/model_10000.pt --max_iterations 5000
"""
