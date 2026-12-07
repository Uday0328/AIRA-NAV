"""
2D Pygame Top-Down Fallback Viewer for AIRA-NAV.

Preserves the 2D top-down simulation view as a lightweight fallback
driven by the exact same SimulationWorld AI engine.
"""

from __future__ import annotations

import math
from typing import Tuple

import pygame

import config
from simulation.world import SimulationWorld


class Viewer2D:
    """2D top-down Pygame renderer for AIRA-NAV fallback mode."""

    def __init__(self, width: int = 1100, height: int = 760) -> None:
        self.width = width
        self.height = height
        pygame.init()
        self.screen = pygame.display.set_mode((self.width, self.height), pygame.RESIZABLE)
        pygame.display.set_caption("AIRA-NAV | 2D Fallback Simulation")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 14)

    def _to_px(self, x: float, z: float, bounds: Tuple[float, float, float, float]) -> Tuple[int, int]:
        min_x, max_x, min_z, max_z = bounds
        pad = 40
        sx = (self.width - 2 * pad) / max(1e-3, max_x - min_x)
        sz = (self.height - 2 * pad) / max(1e-3, max_z - min_z)
        scale = min(sx, sz)
        px = int(pad + (x - min_x) * scale)
        py = int(pad + (z - min_z) * scale)
        return px, py

    def render(self, world: SimulationWorld, paused: bool = False, sim_speed: float = 1.0) -> float:
        self.screen.fill((18, 24, 34))
        bounds = world.env.bounds
        min_x, max_x, min_z, max_z = bounds
        pad = 40
        scale = min(
            (self.width - 2 * pad) / max(1e-3, max_x - min_x),
            (self.height - 2 * pad) / max(1e-3, max_z - min_z),
        )

        # Obstacles
        for obs in world.obstacles:
            px, py = self._to_px(obs.x, obs.z, bounds)
            col = tuple(int(c * 255) for c in obs.color)
            if obs.shape == "cylinder":
                pygame.draw.circle(self.screen, col, (px, py), max(3, int(obs.radius * scale)))
            else:
                w_px = max(4, int(obs.width * scale))
                d_px = max(4, int(obs.depth * scale))
                pygame.draw.rect(self.screen, col, (px - w_px // 2, py - d_px // 2, w_px, d_px))

        # Start (green) & Goal (red)
        sx, sy = self._to_px(world.env.start_pose[0], world.env.start_pose[1], bounds)
        pygame.draw.circle(self.screen, (40, 230, 100), (sx, sy), 9, 2)
        goal_pt = world.mission.active_destination or world.mission.preview_destination
        if goal_pt is not None:
            gx, gy = self._to_px(*goal_pt, bounds)
            pygame.draw.circle(self.screen, (255, 55, 55), (gx, gy), 10)

        # Centralized room/zone location labels
        curr_loc = world.env.identify_location(world.robot.x, world.robot.z)
        curr_name = curr_loc.name if curr_loc else ""
        sel_name = world.mission.active_destination_name
        for loc in world.env.locations.values():
            lx, ly = self._to_px(loc.position[0], loc.position[1], bounds)
            is_dest = (loc.name == sel_name)
            is_curr = (loc.name == curr_name)
            bg = (22, 105, 168) if is_dest else ((18, 102, 72) if is_curr else (20, 30, 44))
            bd = (255, 215, 95) if is_dest else ((90, 245, 170) if is_curr else (75, 150, 200))
            txt = self.font.render(loc.name, True, (235, 245, 255))
            rect = pygame.Rect(lx - txt.get_width() // 2 - 5, ly - txt.get_height() // 2 - 2, txt.get_width() + 10, txt.get_height() + 4)
            pygame.draw.rect(self.screen, bg, rect, border_radius=4)
            pygame.draw.rect(self.screen, bd, rect, width=1, border_radius=4)
            self.screen.blit(txt, (rect.x + 5, rect.y + 2))

        # Planned path & trajectory
        if len(world.planned_path) > 1:
            pts = [self._to_px(x, z, bounds) for x, z in world.planned_path]
            pygame.draw.lines(self.screen, (70, 200, 255), False, pts, 2)
        if len(world.robot.trajectory) > 1:
            pts = [self._to_px(x, z, bounds) for x, z in world.robot.trajectory]
            pygame.draw.lines(self.screen, (40, 235, 130), False, pts, 2)

        # LiDAR rays
        if world.last_reading:
            rx, ry = self._to_px(world.robot.x, world.robot.z, bounds)
            for ang, dist in zip(world.last_reading.lidar.angles, world.last_reading.lidar.distances):
                wx = world.robot.x + dist * math.cos(ang)
                wz = world.robot.z + dist * math.sin(ang)
                ex, ey = self._to_px(wx, wz, bounds)
                col = (255, 50, 50) if dist < config.LIDAR_CAUTION_DIST else ((255, 220, 40) if dist < config.LIDAR_SAFE_DIST else (0, 230, 255))
                pygame.draw.line(self.screen, col, (rx, ry), (ex, ey), 1)

        # Humans
        for h in world.humans:
            hx, hy = self._to_px(h.x, h.z, bounds)
            pygame.draw.circle(self.screen, (255, 180, 60), (hx, hy), max(4, int(h.radius * scale)))

        # Robot
        rx, ry = self._to_px(world.robot.x, world.robot.z, bounds)
        pygame.draw.circle(self.screen, (235, 240, 248), (rx, ry), max(6, int(world.robot.radius * scale)))
        hx = rx + int(math.cos(world.robot.yaw) * 14)
        hy = ry + int(math.sin(world.robot.yaw) * 14)
        pygame.draw.line(self.screen, (0, 220, 255), (rx, ry), (hx, hy), 3)

        nav_state = self._resolve_nav_status(world, paused)
        status = f"2D Fallback | {world.env.label} | Mode={world.nav_mode} | Speed={sim_speed:.2f}x | {nav_state}"
        self.screen.blit(self.font.render(status, True, (220, 235, 250)), (12, 10))
        pygame.display.flip()
        return self.clock.tick(config.TARGET_FPS) / 1000.0

    @staticmethod
    def _resolve_nav_status(world, paused: bool = False) -> str:
        if paused:
            return "PAUSED"
        raw_status = world.mission.ui_status
        if world.mission.mission_status == "NAVIGATING" and (world.sim_time - world._last_replan_time) < 0.4:
            raw_status = "REPLANNING"
        status_map = {
            "AWAITING_DESTINATION": "WAITING",
            "WAITING": "WAITING",
            "PLANNING": "PLANNING",
            "NAVIGATING": "RUNNING",
            "REPLANNING": "REPLANNING",
            "ARRIVED": "ARRIVED",
            "FAILED": "FAILED",
        }
        return status_map.get(raw_status, raw_status)

    def close(self) -> None:
        pygame.quit()
