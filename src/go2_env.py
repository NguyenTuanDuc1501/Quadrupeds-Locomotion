import torch

import os

import random
import torch
import math
import genesis as gs
from genesis.utils.geom import quat_to_xyz, transform_by_quat, inv_quat, transform_quat_by_quat


def gs_rand_float(lower, upper, shape, device):
    return (upper - lower) * torch.rand(size=shape, device=device) + lower


class Go2Env:
    def __init__(self, num_envs, env_cfg, obs_cfg, reward_cfg, command_cfg, show_viewer=False, device="cpu", add_camera=False, add_terrain=False):
        self.device = torch.device(device)

        self.num_envs = num_envs
        self.num_obs = obs_cfg["num_obs"]
        self.num_privileged_obs = None
        self.num_actions = env_cfg["num_actions"]
        self.num_commands = command_cfg["num_commands"]

        self.simulate_action_latency = True  # there is a 1 step latency on real robot
        self.dt = 0.02  # control frequency on real robot is 50hz
        self.max_episode_length = math.ceil(env_cfg["episode_length_s"] / self.dt)

        self.env_cfg = env_cfg
        self.obs_cfg = obs_cfg
        self.reward_cfg = reward_cfg
        self.command_cfg = command_cfg

        self.obs_scales = obs_cfg["obs_scales"]
        self.reward_scales = reward_cfg["reward_scales"]

        # create scene
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(dt=self.dt, substeps=2),
            viewer_options=gs.options.ViewerOptions(
                max_FPS=int(0.5 / self.dt),
                camera_pos=(3.5, 0.5, 2.5),
                camera_lookat=(0.0, 0.0, 0.5),
                camera_fov=40,
            ),
            vis_options=gs.options.VisOptions(n_rendered_envs=num_envs, show_world_frame=False),
            rigid_options=gs.options.RigidOptions(
                dt=self.dt,
                constraint_solver=gs.constraint_solver.Newton,
                enable_collision=True,
                enable_joint_limit=True,
            ),
            show_viewer=show_viewer,
        )

        # add plain
        self.scene.add_entity(gs.morphs.URDF(file="urdf/plane/plane.urdf", fixed=True))

        # add robot
        self.base_init_pos = torch.tensor(self.env_cfg["base_init_pos"]).to(self.device)
        self.base_init_quat = torch.tensor(self.env_cfg["base_init_quat"], device=self.device)
        self.inv_base_init_quat = inv_quat(self.base_init_quat)
        self.robot = self.scene.add_entity(
            gs.morphs.URDF(
                file="urdf/go2/urdf/go2.urdf",
                pos=self.base_init_pos.cpu().numpy(),
                quat=self.base_init_quat.cpu().numpy(),
            ),
        )
        
        # self.cam_0 : gs.Camera = None
        if add_camera:
            self.cam_0 = self.scene.add_camera(
                res=(1920, 1080),
                pos=(2.5, 0.5, 3.5),
                lookat=(0, 0, 0.5),
                fov=40,
                GUI=True,
            )

        # ── Terrain obstacles (optional) ────────────────────────────────────
        if add_terrain:
            half_w  = 1.5   # chiều rộng mỗi vật cản
            x_start = 1.5   # cách robot 1.5m về phía +X
            step_d  = 0.5   # độ sâu mỗi bậc theo trục X
            step_unit = 0.03  # chiều cao mỗi bậc đơn = 3cm

            # ── Cầu thang: 3 bậc LÊN + 2 bậc XUỐNG (hình núi) ─────────────
            # Bên trái (y > 0)
            # Bậc lên: i=0→3cm, i=1→6cm, i=2→9cm
            for i in range(3):
                h = (i + 1) * step_unit          # 0.03, 0.06, 0.09
                xc = x_start + step_d * i + step_d / 2
                self.scene.add_entity(
                    gs.morphs.Box(
                        size=(step_d, half_w, h),
                        pos=(xc, +half_w / 2, h / 2),
                        euler=(0.0, 0.0, 0.0),
                        fixed=True,
                    )
                )
            # Bậc xuống: i=0→6cm, i=1→3cm
            for i in range(2):
                h = (2 - i) * step_unit          # 0.06, 0.03
                xc = x_start + step_d * (3 + i) + step_d / 2
                self.scene.add_entity(
                    gs.morphs.Box(
                        size=(step_d, half_w, h),
                        pos=(xc, +half_w / 2, h / 2),
                        euler=(0.0, 0.0, 0.0),
                        fixed=True,
                    )
                )

            # ── Dốc nghiêng: LÊN → Đỉnh phẳng → XUỐNG (bên phải, y < 0) ────
            ramp_angle_deg = 5.0
            ramp_angle_rad = math.radians(ramp_angle_deg)
            ramp_length    = 1.5       # chiều dài mỗi đoạn dốc
            ramp_thickness = 0.03      # độ dày tấm dốc
            platform_l     = 0.6       # chiều dài mặt phẳng ở đỉnh
            y_ramp         = -half_w / 2   # tâm Y của dốc (bên phải)

            # Chiều cao đạt được sau khi leo hết dốc lên
            h_top = ramp_length * math.sin(ramp_angle_rad)  # ≈ 0.131m

            # --- Dốc LÊN ---
            # Đầu thấp tại x_start, đầu cao tại x_start + L*cos(angle)
            cx_up = x_start + (ramp_length / 2.0) * math.cos(ramp_angle_rad)
            cz_up = (ramp_length / 2.0) * math.sin(ramp_angle_rad) \
                  + (ramp_thickness / 2.0) * math.cos(ramp_angle_rad)
            self.scene.add_entity(
                gs.morphs.Box(
                    size=(ramp_length, half_w, ramp_thickness),
                    pos=(cx_up, y_ramp, cz_up),
                    euler=(0.0, -ramp_angle_deg, 0.0),   # âm → đầu xa (+X) cao hơn
                    fixed=True,
                )
            )

            # --- Mặt phẳng đỉnh ---
            x_top_start = x_start + ramp_length * math.cos(ramp_angle_rad)
            self.scene.add_entity(
                gs.morphs.Box(
                    size=(platform_l, half_w, ramp_thickness),
                    pos=(x_top_start + platform_l / 2.0, y_ramp,
                         h_top + ramp_thickness / 2.0),
                    euler=(0.0, 0.0, 0.0),
                    fixed=True,
                )
            )

            # --- Dốc XUỐNG ---
            # Đầu cao tại x_top_start + platform_l (ở h_top), đầu thấp về z=0
            x_down_start = x_top_start + platform_l
            cx_down = x_down_start + (ramp_length / 2.0) * math.cos(ramp_angle_rad)
            cz_down = h_top - (ramp_length / 2.0) * math.sin(ramp_angle_rad) \
                    + (ramp_thickness / 2.0) * math.cos(ramp_angle_rad)
            self.scene.add_entity(
                gs.morphs.Box(
                    size=(ramp_length, half_w, ramp_thickness),
                    pos=(cx_down, y_ramp, cz_down),
                    euler=(0.0, +ramp_angle_deg, 0.0),   # dương → đầu xa (+X) thấp hơn
                    fixed=True,
                )
            )

            x_total_end = x_down_start + ramp_length * math.cos(ramp_angle_rad)
            print(
                f"[Terrain] ✅ Cầu thang (y>0, x={x_start:.1f}-{x_start+step_d*5:.1f}m) "
                f"| Dốc 5° lên→đỉnh→xuống (y<0, x={x_start:.1f}-{x_total_end:.1f}m)"
            )



        # build
        self.scene.build(n_envs=num_envs, env_spacing=(1.0, 1.0))


        # names to indices
        self.motor_dofs = [self.robot.get_joint(name).dof_idx_local for name in self.env_cfg["dof_names"]]

        # PD control parameters
        self.robot.set_dofs_kp([self.env_cfg["kp"]] * self.num_actions, self.motor_dofs)
        self.robot.set_dofs_kv([self.env_cfg["kd"]] * self.num_actions, self.motor_dofs)

        # prepare reward functions and multiply reward scales by dt
        self.reward_functions, self.episode_sums = dict(), dict()
        for name in self.reward_scales.keys():
            self.reward_scales[name] *= self.dt
            self.reward_functions[name] = getattr(self, "_reward_" + name)
            self.episode_sums[name] = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)

        # initialize buffers
        self.base_lin_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_ang_vel = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.projected_gravity = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.global_gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device, dtype=gs.tc_float).repeat(
            self.num_envs, 1
        )
        self.obs_buf = torch.zeros((self.num_envs, self.num_obs), device=self.device, dtype=gs.tc_float)
        self.rew_buf = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_float)
        self.reset_buf = torch.ones((self.num_envs,), device=self.device, dtype=gs.tc_int)
        self.episode_length_buf = torch.zeros((self.num_envs,), device=self.device, dtype=gs.tc_int)
        self.commands = torch.zeros((self.num_envs, self.num_commands), device=self.device, dtype=gs.tc_float)
        self.commands_scale = torch.tensor(
            [self.obs_scales["lin_vel"], self.obs_scales["lin_vel"], self.obs_scales["ang_vel"]],
            device=self.device,
            dtype=gs.tc_float,
        )
        self.actions = torch.zeros((self.num_envs, self.num_actions), device=self.device, dtype=gs.tc_float)
        self.last_actions = torch.zeros_like(self.actions)
        self.last_last_actions = torch.zeros_like(self.actions)  # v5: cho đạo hàm bậc 2
        self.dof_pos = torch.zeros_like(self.actions)
        self.dof_vel = torch.zeros_like(self.actions)
        self.last_dof_vel = torch.zeros_like(self.actions)
        self.base_pos = torch.zeros((self.num_envs, 3), device=self.device, dtype=gs.tc_float)
        self.base_quat = torch.zeros((self.num_envs, 4), device=self.device, dtype=gs.tc_float)
        self.default_dof_pos = torch.tensor(
            [self.env_cfg["default_joint_angles"][name] for name in self.env_cfg["dof_names"]],
            device=self.device,
            dtype=gs.tc_float,
        )
        
        self.extras = dict()  # extra information for logging

    def _sample_commands(self, envs_idx):
        self.commands[envs_idx, 0] = gs_rand_float(*self.command_cfg["lin_vel_x_range"], (len(envs_idx),), self.device)
        self.commands[envs_idx, 1] = gs_rand_float(*self.command_cfg["lin_vel_y_range"], (len(envs_idx),), self.device)
        self.commands[envs_idx, 2] = gs_rand_float(*self.command_cfg["ang_vel_range"], (len(envs_idx),), self.device)

    def step(self, actions, is_train=True):
        self.actions = torch.clip(actions, -self.env_cfg["clip_actions"], self.env_cfg["clip_actions"])
        exec_actions = self.last_actions if self.simulate_action_latency else self.actions
        target_dof_pos = exec_actions * self.env_cfg["action_scale"] + self.default_dof_pos
        self.robot.control_dofs_position(target_dof_pos, self.motor_dofs)
        self.scene.step()

        # update buffers
        self.episode_length_buf += 1
        self.base_pos[:] = self.robot.get_pos()
        self.base_quat[:] = self.robot.get_quat()
        self.base_euler = quat_to_xyz(
            transform_quat_by_quat(torch.ones_like(self.base_quat) * self.inv_base_init_quat, self.base_quat)
        )
        inv_base_quat = inv_quat(self.base_quat)
        self.base_lin_vel[:] = transform_by_quat(self.robot.get_vel(), inv_base_quat)
        self.base_ang_vel[:] = transform_by_quat(self.robot.get_ang(), inv_base_quat)
        self.projected_gravity = transform_by_quat(self.global_gravity, inv_base_quat)
        self.dof_pos[:] = self.robot.get_dofs_position(self.motor_dofs)
        self.dof_vel[:] = self.robot.get_dofs_velocity(self.motor_dofs)

        # resample commands
        envs_idx = (
            (self.episode_length_buf % int(self.env_cfg["resampling_time_s"] / self.dt) == 0)
            .nonzero(as_tuple=False)
            .flatten()
        )
        if is_train:
            self._sample_commands(envs_idx)
            # 5% random resample for diversity
            random_idxs = torch.randperm(self.num_envs)[:int(self.num_envs * 0.05)]
            self._sample_commands(random_idxs)

        # check termination and reset
        self.reset_buf = self.episode_length_buf > self.max_episode_length
        self.reset_buf |= torch.abs(self.base_euler[:, 1]) > self.env_cfg["termination_if_pitch_greater_than"]
        self.reset_buf |= torch.abs(self.base_euler[:, 0]) > self.env_cfg["termination_if_roll_greater_than"]
        # Anti-hacking: terminate if robot is too low or flipped
        self.reset_buf |= self.base_pos[:, 2] < self.env_cfg["termination_if_height_lower_than"]
        self.reset_buf |= self.projected_gravity[:, 2] > self.env_cfg["termination_if_gravity_z_greater_than"]

        time_out_idx = (self.episode_length_buf > self.max_episode_length).nonzero(as_tuple=False).flatten()
        self.extras["time_outs"] = torch.zeros_like(self.reset_buf, device=self.device, dtype=gs.tc_float)
        self.extras["time_outs"][time_out_idx] = 1.0

        self.reset_idx(self.reset_buf.nonzero(as_tuple=False).flatten())    
        
        # compute reward
        self.rew_buf[:] = 0.0
        for name, reward_func in self.reward_functions.items():
            rew = reward_func() * self.reward_scales[name]
            self.rew_buf += rew
            self.episode_sums[name] += rew

        # compute observations: 3 + 3 + 3 + 12 + 12 + 12 = 45
        self.obs_buf = torch.cat(
            [
                self.base_ang_vel * self.obs_scales["ang_vel"],  # 3
                self.projected_gravity,  # 3
                self.commands[:, :3] * self.commands_scale,  # 3
                (self.dof_pos - self.default_dof_pos) * self.obs_scales["dof_pos"],  # 12
                self.dof_vel * self.obs_scales["dof_vel"],  # 12
                self.actions,  # 12
            ],
            axis=-1,
        )

        self.last_last_actions[:] = self.last_actions[:]  # v5: lưu action t-2
        self.last_actions[:] = self.actions[:]
        self.last_dof_vel[:] = self.dof_vel[:]

        return self.obs_buf, None, self.rew_buf, self.reset_buf, self.extras

    def get_observations(self):
        return self.obs_buf

    def get_privileged_observations(self):
        return None

    def reset_idx(self, envs_idx):
        if len(envs_idx) == 0:
            return

        # reset dofs
        self.dof_pos[envs_idx] = self.default_dof_pos
        self.dof_vel[envs_idx] = 0.0
        self.robot.set_dofs_position(
            position=self.dof_pos[envs_idx],
            dofs_idx_local=self.motor_dofs,
            zero_velocity=True,
            envs_idx=envs_idx,
        )

        # reset base
        self.base_pos[envs_idx] = self.base_init_pos
        self.base_quat[envs_idx] = self.base_init_quat.reshape(1, -1)
        self.robot.set_pos(self.base_pos[envs_idx], zero_velocity=False, envs_idx=envs_idx)
        self.robot.set_quat(self.base_quat[envs_idx], zero_velocity=False, envs_idx=envs_idx)
        self.base_lin_vel[envs_idx] = 0
        self.base_ang_vel[envs_idx] = 0
        self.robot.zero_all_dofs_velocity(envs_idx)

        # reset buffers
        self.last_actions[envs_idx] = 0.0
        self.last_last_actions[envs_idx] = 0.0
        self.last_dof_vel[envs_idx] = 0.0
        self.episode_length_buf[envs_idx] = 0
        self.reset_buf[envs_idx] = True

        # fill extras
        self.extras["episode"] = {}
        for key in self.episode_sums.keys():
            self.extras["episode"]["rew_" + key] = (
                torch.mean(self.episode_sums[key][envs_idx]).item() / self.env_cfg["episode_length_s"]
            )
            self.episode_sums[key][envs_idx] = 0.0

        self._sample_commands(envs_idx)

    def reset(self):
        self.reset_buf[:] = True
        self.reset_idx(torch.arange(self.num_envs, device=self.device))
        return self.obs_buf, None

    # ------------ reward functions ----------------

    def _reward_tracking_lin_vel(self):
        """Tracking of linear velocity commands (xy axes).
        Anti-hacking: only give tracking reward when robot is in a valid upright stance."""
        upright_mask = (self.projected_gravity[:, 2] < self.reward_cfg["tracking_upright_gravity_threshold"]).float()
        height_mask = (self.base_pos[:, 2] > self.reward_cfg["tracking_min_height"]).float()
        valid_mask = upright_mask * height_mask
        lin_vel_error = torch.sum(torch.square(self.commands[:, :2] - self.base_lin_vel[:, :2]), dim=1)
        return valid_mask * torch.exp(-lin_vel_error / self.reward_cfg["tracking_sigma"])

    def _reward_tracking_ang_vel(self):
        """Tracking of angular velocity commands (yaw)"""
        ang_vel_error = torch.square(self.commands[:, 2] - self.base_ang_vel[:, 2])
        return torch.exp(-ang_vel_error / self.reward_cfg["tracking_sigma"])

    def _reward_lin_vel_z(self):
        """Penalize z axis base linear velocity (bouncing)"""
        return torch.square(self.base_lin_vel[:, 2])

    def _reward_orientation(self):
        """Penalize deviation from upright orientation (gravity-based).
        proj_gravity_z == -1.0 means perfectly upright."""
        return torch.square(1.0 + self.projected_gravity[:, 2])

    def _reward_action_rate(self):
        """Penalize changes in actions (jerky motion)"""
        return torch.sum(torch.square(self.last_actions - self.actions), dim=1)

    def _reward_similar_to_default(self):
        """Penalize joint poses far away from default pose"""
        return torch.sum(torch.abs(self.dof_pos - self.default_dof_pos), dim=1)

    def _reward_base_height(self):
        """Penalize base height away from target"""
        return torch.square(self.base_pos[:, 2] - self.reward_cfg["base_height_target"])

    # ═══ Gait quality rewards ═══

    def _reward_hip_abduction(self):
        """Phạt khớp hip dạng ra quá xa vị trí mặc định (chỉ 4 khớp hip).
        Hip joints nằm ở index 0, 3, 6, 9 trong dof_pos (FR, FL, RR, RL)."""
        hip_indices = [0, 3, 6, 9]
        hip_deviation = self.dof_pos[:, hip_indices] - self.default_dof_pos[hip_indices]
        return torch.sum(torch.square(hip_deviation), dim=1)

    def _reward_pitch_penalty(self):
        """Phạt khi thân robot nghiêng trước-sau (pitch), ép giữ ngang bằng.
        base_euler[:, 1] = pitch angle (radian)."""
        return torch.square(self.base_euler[:, 1])

    def _reward_foot_clearance(self):
        """Thưởng khi chân có chuyển động (không kéo lê mặt đất).
        Dùng proxy: vận tốc khớp calf lớn → chân đang swing → thưởng."""
        calf_indices = [2, 5, 8, 11]
        calf_vel = torch.abs(self.dof_vel[:, calf_indices])
        return torch.mean(torch.clamp(calf_vel, 0, 5.0), dim=1)

    def _reward_torque_penalty(self):
        """Phạt torque quá lớn — giúp chuyển động mượt, tiết kiệm năng lượng."""
        torque = self.env_cfg["kp"] * (
            self.actions * self.env_cfg["action_scale"] + self.default_dof_pos - self.dof_pos
        ) - self.env_cfg["kd"] * self.dof_vel
        return torch.sum(torch.square(torque), dim=1)

    def _reward_smoothness(self):
        """Phạt gia tốc khớp (jerk) — giúp chuyển động mượt mà, không giật cục."""
        return torch.sum(torch.square(self.dof_vel - self.last_dof_vel), dim=1)

    def _reward_action_smoothness(self):
        """v5: Phạt đạo hàm bậc 2 của action (gia tốc action).
        Công thức: (a_t - 2*a_{t-1} + a_{t-2})^2
        Giúp action thay đổi đều đặn, không giật cục."""
        action_accel = self.actions - 2.0 * self.last_actions + self.last_last_actions
        return torch.sum(torch.square(action_accel), dim=1)

    def _reward_alive_reward(self):
        """Thưởng liên tục khi robot đứng vững ở đúng chiều cao và tư thế thẳng.
        Đây là cách chống reward hacking: robot chỉ kiếm điểm khi đứng, không phải bò."""
        height_ok = (self.base_pos[:, 2] > 0.25).float()
        upright_ok = (self.projected_gravity[:, 2] < -0.7).float()
        return height_ok * upright_ok
