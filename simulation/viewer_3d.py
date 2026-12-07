"""
Interactive Pygame + PyOpenGL 3D Viewer & Camera Controller for AIRA-NAV.

Supports:
- Third-person follow camera
- Top-down tactical camera
- Free-orbit camera (mouse drag + scroll zoom)
- Screenshot capture directly from the OpenGL framebuffer
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Tuple

import pygame
from OpenGL.GL import GL_RGB, GL_UNSIGNED_BYTE, glReadPixels
from PIL import Image

import config
from simulation.renderer_3d import Renderer3D
from simulation.robot import Robot


class Viewer3D:
    """Manages the Pygame OpenGL window, camera modes, and framebuffer capture."""

    CAMERA_MODES = ("THIRD_PERSON", "TOP_DOWN", "FREE_ORBIT")

    def __init__(
        self,
        width: int = config.WINDOW_WIDTH,
        height: int = config.WINDOW_HEIGHT,
        title: str = "AIRA-NAV | Autonomous Robotics 3D Simulation",
    ) -> None:
        self.width = width
        self.height = height
        self.title = title

        pygame.init()
        pygame.display.gl_set_attribute(pygame.GL_DEPTH_SIZE, 24)
        pygame.display.gl_set_attribute(pygame.GL_DOUBLEBUFFER, 1)
        self.screen = pygame.display.set_mode(
            (self.width, self.height),
            pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE,
        )
        pygame.display.set_caption(self.title)

        self.renderer = Renderer3D()
        self.renderer.init_gl(self.width, self.height)
        self.renderer.resize(self.width, self.height)

        self.clock = pygame.time.Clock()
        self.camera_mode_idx = 0
        self.orbit_yaw = -0.8
        self.orbit_pitch = 0.55
        self.orbit_distance = 8.5
        self.free_target = [0.0, 0.4, 0.0]
        self._dragging = False
        self._last_mouse = (0, 0)

    @property
    def camera_mode(self) -> str:
        return self.CAMERA_MODES[self.camera_mode_idx]

    def cycle_camera_mode(self) -> str:
        self.camera_mode_idx = (self.camera_mode_idx + 1) % len(self.CAMERA_MODES)
        return self.camera_mode

    def reset_camera(self) -> None:
        self.camera_mode_idx = 0
        self.orbit_yaw = -0.8
        self.orbit_pitch = 0.55
        self.orbit_distance = 8.5

    def handle_event(self, event: pygame.event.Event) -> None:
        if event.type == pygame.VIDEORESIZE:
            self.width, self.height = max(320, event.w), max(240, event.h)
            self.screen = pygame.display.set_mode(
                (self.width, self.height),
                pygame.OPENGL | pygame.DOUBLEBUF | pygame.RESIZABLE,
            )
            self.renderer.resize(self.width, self.height)
        elif event.type == pygame.MOUSEBUTTONDOWN:
            if event.button == 1:
                self._dragging = True
                self._last_mouse = event.pos
            elif event.button == 4:
                self.orbit_distance = max(2.5, self.orbit_distance - 0.8)
            elif event.button == 5:
                self.orbit_distance = min(38.0, self.orbit_distance + 0.8)
        elif event.type == pygame.MOUSEBUTTONUP:
            if event.button == 1:
                self._dragging = False
        elif event.type == pygame.MOUSEMOTION and self._dragging:
            dx = event.pos[0] - self._last_mouse[0]
            dy = event.pos[1] - self._last_mouse[1]
            self._last_mouse = event.pos
            self.orbit_yaw += dx * 0.008
            self.orbit_pitch = max(0.15, min(1.45, self.orbit_pitch + dy * 0.008))
        elif event.type == pygame.MOUSEWHEEL:
            self.orbit_distance = max(2.5, min(38.0, self.orbit_distance - event.y * 0.9))

    def get_camera_vectors(self, robot: Robot) -> Tuple[Tuple[float, float, float], Tuple[float, float, float]]:
        mode = self.camera_mode
        if mode == "THIRD_PERSON":
            dist = min(self.orbit_distance, 12.0)
            back_x = robot.x - math.cos(robot.yaw) * dist * 0.78
            back_z = robot.z - math.sin(robot.yaw) * dist * 0.78
            cam_pos = (back_x, 2.2 + dist * 0.34, back_z)
            cam_target = (robot.x + math.cos(robot.yaw) * 1.1, 0.35, robot.z + math.sin(robot.yaw) * 1.1)
            return cam_pos, cam_target

        if mode == "TOP_DOWN":
            h = max(8.0, self.orbit_distance * 1.7)
            return (robot.x, h, robot.z + 0.01), (robot.x, 0.0, robot.z)

        # FREE_ORBIT
        cx = robot.x + self.orbit_distance * math.cos(self.orbit_pitch) * math.cos(self.orbit_yaw)
        cy = max(0.8, self.orbit_distance * math.sin(self.orbit_pitch))
        cz = robot.z + self.orbit_distance * math.cos(self.orbit_pitch) * math.sin(self.orbit_yaw)
        return (cx, cy, cz), (robot.x, 0.4, robot.z)

    def screen_to_floor_xz(self, sx: int, sy: int, robot: Robot) -> Tuple[float, float] | None:
        """Ray-cast screen pixel (sx, sy) onto floor plane y=0 using exact camera vectors."""
        cam_pos, cam_target = self.get_camera_vectors(robot)
        fx = cam_target[0] - cam_pos[0]
        fy = cam_target[1] - cam_pos[1]
        fz = cam_target[2] - cam_pos[2]
        flen = math.sqrt(fx * fx + fy * fy + fz * fz)
        if flen < 1e-6:
            return None
        fx, fy, fz = fx / flen, fy / flen, fz / flen

        # right = normalize(cross(forward, world_up=(0,1,0))) = (-fz, 0, fx)
        rx, ry, rz = -fz, 0.0, fx
        rlen = math.hypot(rx, rz)
        if rlen < 1e-6:
            rx, rz = 1.0, 0.0
        else:
            rx, rz = rx / rlen, rz / rlen

        # cam_up = cross(right, forward)
        ux = ry * fz - rz * fy
        uy = rz * fx - rx * fz
        uz = rx * fy - ry * fx

        aspect = self.width / max(1, self.height)
        tan_half = math.tan(math.radians(config.FOV * 0.5))
        ndc_x = (2.0 * sx / max(1, self.width)) - 1.0
        ndc_y = 1.0 - (2.0 * sy / max(1, self.height))

        dx = fx + rx * (ndc_x * aspect * tan_half) + ux * (ndc_y * tan_half)
        dy = fy + ry * (ndc_x * aspect * tan_half) + uy * (ndc_y * tan_half)
        dz = fz + rz * (ndc_x * aspect * tan_half) + uz * (ndc_y * tan_half)
        if dy >= -1e-4:
            return None
        t = -cam_pos[1] / dy
        if t <= 0.0:
            return None
        return (cam_pos[0] + t * dx, cam_pos[2] + t * dz)

    def capture_screenshot(self, filepath: str | Path) -> Path:
        """Capture the current OpenGL color buffer to a PNG file."""
        out = Path(filepath)
        out.parent.mkdir(parents=True, exist_ok=True)
        raw = glReadPixels(0, 0, self.width, self.height, GL_RGB, GL_UNSIGNED_BYTE)
        img = Image.frombytes("RGB", (self.width, self.height), raw)
        img = img.transpose(Image.FLIP_TOP_BOTTOM)
        img.save(str(out))
        return out

    def swap_buffers(self) -> float:
        pygame.display.flip()
        dt = self.clock.tick(config.TARGET_FPS) / 1000.0
        return dt

    def close(self) -> None:
        self.renderer.invalidate_static_cache()
        pygame.quit()
