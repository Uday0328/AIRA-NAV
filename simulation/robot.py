"""
Differential-Drive Autonomous Robot Model & Kinematics.

Physical dimensions and collision radius match config.py exactly so the
3D PyOpenGL model, wheel rotations, and collision geometry are unified.
"""

from __future__ import annotations

import math
from typing import Tuple

import config


class Robot:
    """Differential-drive mobile robot with smooth acceleration and wheel odometry."""

    def __init__(self, x: float = 0.0, z: float = 0.0, yaw: float = 0.0) -> None:
        self.x = float(x)
        self.z = float(z)
        self.yaw = float(yaw)

        self.linear_vel = 0.0
        self.angular_vel = 0.0
        self.target_linear_vel = 0.0
        self.target_angular_vel = 0.0

        self.left_wheel_vel = 0.0
        self.right_wheel_vel = 0.0
        self.left_wheel_angle = 0.0
        self.right_wheel_angle = 0.0
        self.caster_yaw = 0.0

        self.radius = config.ROBOT_RADIUS
        self.wheel_base = config.ROBOT_WHEEL_BASE
        self.wheel_radius = config.ROBOT_WHEEL_RADIUS

        self.battery = 100.0
        self.emergency_braking = False
        self.total_distance = 0.0
        self.lidar_spin_angle = 0.0

        self.trajectory: list[Tuple[float, float]] = [(self.x, self.z)]
        self._traj_accum = 0.0

    def reset(self, x: float, z: float, yaw: float = 0.0) -> None:
        """Reset robot pose, velocities, and trajectory history."""
        self.x = float(x)
        self.z = float(z)
        self.yaw = float(yaw)
        self.linear_vel = 0.0
        self.angular_vel = 0.0
        self.target_linear_vel = 0.0
        self.target_angular_vel = 0.0
        self.left_wheel_vel = 0.0
        self.right_wheel_vel = 0.0
        self.left_wheel_angle = 0.0
        self.right_wheel_angle = 0.0
        self.emergency_braking = False
        self.battery = 100.0
        self.total_distance = 0.0
        self.trajectory = [(self.x, self.z)]
        self._traj_accum = 0.0

    def apply_action(self, action_idx: int, speed_scale: float = 1.0) -> None:
        """Map a discrete AI action index (0..6) to target differential-drive velocities."""
        s = max(0.15, min(1.0, speed_scale))
        max_v = config.ROBOT_MAX_LINEAR_VEL * s
        max_w = config.ROBOT_MAX_ANGULAR_VEL

        self.emergency_braking = False
        if action_idx == 0:  # FORWARD
            self.set_velocity_command(max_v, 0.0)
        elif action_idx == 1:  # FWD_LEFT
            self.set_velocity_command(max_v * 0.78, -max_w * 0.55)
        elif action_idx == 2:  # FWD_RIGHT
            self.set_velocity_command(max_v * 0.78, max_w * 0.55)
        elif action_idx == 3:  # TURN_LEFT
            self.set_velocity_command(0.08 * s, -max_w * 0.85)
        elif action_idx == 4:  # TURN_RIGHT
            self.set_velocity_command(0.08 * s, max_w * 0.85)
        elif action_idx == 5:  # REVERSE
            self.set_velocity_command(config.ROBOT_MAX_REVERSE_VEL * s, 0.0)
        else:  # 6: BRAKE / HOLD
            self.emergency_brake()

    def set_velocity_command(self, target_v: float, target_w: float) -> None:
        """Set smooth velocity targets clamped to physical robot limits."""
        self.emergency_braking = False
        self.target_linear_vel = max(
            config.ROBOT_MAX_REVERSE_VEL,
            min(config.ROBOT_MAX_LINEAR_VEL, float(target_v)),
        )
        self.target_angular_vel = max(
            -config.ROBOT_MAX_ANGULAR_VEL,
            min(config.ROBOT_MAX_ANGULAR_VEL, float(target_w)),
        )

    def emergency_brake(self) -> None:
        """Engage emergency braking to bring the robot to a rapid stop."""
        self.emergency_braking = True
        self.target_linear_vel = 0.0
        self.target_angular_vel = 0.0

    def step(self, dt: float) -> Tuple[float, float, float]:
        """Advance robot kinematics by dt seconds and return (dx, dz, dyaw)."""
        if dt <= 0.0:
            return (0.0, 0.0, 0.0)

        # Smooth linear acceleration / deceleration
        lin_diff = self.target_linear_vel - self.linear_vel
        if self.emergency_braking:
            max_dv = config.ROBOT_EMERGENCY_DECEL * dt
        elif abs(self.target_linear_vel) < abs(self.linear_vel):
            max_dv = config.ROBOT_LINEAR_DECEL * dt
        else:
            max_dv = config.ROBOT_LINEAR_ACCEL * dt

        if abs(lin_diff) <= max_dv:
            self.linear_vel = self.target_linear_vel
        else:
            self.linear_vel += math.copysign(max_dv, lin_diff)

        # Smooth angular acceleration / deceleration
        ang_diff = self.target_angular_vel - self.angular_vel
        max_dw = (config.ROBOT_EMERGENCY_DECEL if self.emergency_braking else config.ROBOT_ANGULAR_ACCEL) * dt
        if abs(ang_diff) <= max_dw:
            self.angular_vel = self.target_angular_vel
        else:
            self.angular_vel += math.copysign(max_dw, ang_diff)

        # Differential wheel velocities
        half_b = self.wheel_base * 0.5
        self.left_wheel_vel = self.linear_vel - self.angular_vel * half_b
        self.right_wheel_vel = self.linear_vel + self.angular_vel * half_b

        # Integrate pose (midpoint integration for accuracy)
        dyaw = self.angular_vel * dt
        mid_yaw = self.yaw + 0.5 * dyaw
        dx = self.linear_vel * math.cos(mid_yaw) * dt
        dz = self.linear_vel * math.sin(mid_yaw) * dt

        self.x += dx
        self.z += dz
        self.yaw = (self.yaw + dyaw + math.pi) % (2.0 * math.pi) - math.pi

        # Wheel rotation angles correspond directly to ground travel
        self.left_wheel_angle += (self.left_wheel_vel / self.wheel_radius) * dt
        self.right_wheel_angle += (self.right_wheel_vel / self.wheel_radius) * dt

        if abs(self.linear_vel) > 0.02 or abs(self.angular_vel) > 0.05:
            target_caster = math.atan2(-self.angular_vel * 0.25, max(abs(self.linear_vel), 0.15))
            self.caster_yaw += (target_caster - self.caster_yaw) * min(1.0, 8.0 * dt)

        self.lidar_spin_angle = (self.lidar_spin_angle + 12.0 * dt) % (2.0 * math.pi)

        step_dist = math.hypot(dx, dz)
        self.total_distance += step_dist
        self._traj_accum += step_dist
        if self._traj_accum >= 0.18:
            self._traj_accum = 0.0
            self.trajectory.append((self.x, self.z))
            if len(self.trajectory) > 800:
                self.trajectory.pop(0)

        # Realistic battery drain proportional to motor effort + idle sensor load
        power_draw = 0.008 + 0.014 * (abs(self.left_wheel_vel) + abs(self.right_wheel_vel))
        self.battery = max(0.0, self.battery - power_draw * dt)

        return (dx, dz, dyaw)

    @property
    def speed(self) -> float:
        return abs(self.linear_vel)
