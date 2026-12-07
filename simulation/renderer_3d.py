"""
Original PyOpenGL 3D Renderer for AIRA-NAV.

Provides:
- Procedural surface textures (tile, wood, concrete, carpet, wall, grass)
- Directional & ambient lighting
- Fast planar cast shadows on the floor
- Frustum culling for high FPS on integrated GPUs (AMD Radeon 680M)
- Detailed 3D differential-drive robot with rotating wheels & LiDAR turret
- Detailed procedural 3D furniture, medical equipment, racks, and human agents
- Real-time 36-ray LiDAR beam visualization (cyan / yellow / red)
"""

from __future__ import annotations

import math
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np
from OpenGL.GL import (
    GL_AMBIENT,
    GL_AMBIENT_AND_DIFFUSE,
    GL_BLEND,
    GL_COLOR_BUFFER_BIT,
    GL_COLOR_MATERIAL,
    GL_CULL_FACE,
    GL_DEPTH_BUFFER_BIT,
    GL_DEPTH_TEST,
    GL_DIFFUSE,
    GL_FRONT_AND_BACK,
    GL_LIGHT0,
    GL_LIGHT1,
    GL_LIGHTING,
    GL_LINEAR,
    GL_LINES,
    GL_LINE_STRIP,
    GL_MODELVIEW,
    GL_NORMALIZE,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_POSITION,
    GL_PROJECTION,
    GL_QUADS,
    GL_REPEAT,
    GL_RGB,
    GL_SMOOTH,
    GL_SPECULAR,
    GL_SRC_ALPHA,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_TEXTURE_WRAP_S,
    GL_TEXTURE_WRAP_T,
    GL_TRIANGLES,
    GL_UNSIGNED_BYTE,
    glBegin,
    glBindTexture,
    glBlendFunc,
    glCallList,
    glClear,
    glClearColor,
    glColor3f,
    glColor4f,
    glColorMaterial,
    glDeleteLists,
    glDepthMask,
    glDisable,
    glEnable,
    glEnd,
    glEndList,
    glGenLists,
    glGenTextures,
    glGetDoublev,
    glGetIntegerv,
    GL_MODELVIEW_MATRIX,
    GL_PROJECTION_MATRIX,
    GL_RGBA,
    GL_VIEWPORT,
    glLightfv,
    glLineWidth,
    glLoadIdentity,
    glMaterialfv,
    glMatrixMode,
    glMultMatrixf,
    glNewList,
    glNormal3f,
    glOrtho,
    glPopMatrix,
    glPushMatrix,
    glRotatef,
    glScalef,
    glShadeModel,
    glTexCoord2f,
    glTexImage2D,
    glTexParameteri,
    glTranslatef,
    glVertex2f,
    glVertex3f,
    glViewport,
)
from OpenGL.GLU import gluCylinder, gluDisk, gluLookAt, gluNewQuadric, gluPerspective, gluProject, gluSphere

import config
from simulation.obstacles import Obstacle
from simulation.robot import Robot


def _make_checker_tile_tex(c1: Tuple[int, int, int], c2: Tuple[int, int, int], grout: Tuple[int, int, int]) -> np.ndarray:
    size = 128
    img = np.zeros((size, size, 3), dtype=np.uint8)
    half = size // 2
    img[:half, :half] = c1
    img[half:, half:] = c1
    img[:half, half:] = c2
    img[half:, :half] = c2
    img[0:3, :] = grout
    img[half - 1 : half + 2, :] = grout
    img[:, 0:3] = grout
    img[:, half - 1 : half + 2] = grout
    rng = np.random.default_rng(42)
    noise = rng.integers(-4, 5, size=(size, size, 1))
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _make_wood_tex() -> np.ndarray:
    size = 128
    img = np.zeros((size, size, 3), dtype=np.uint8)
    base = np.array([175, 132, 88], dtype=np.int16)
    rng = np.random.default_rng(7)
    for y in range(size):
        plank = (y // 16) % 4
        tint = (plank - 1.5) * 8
        grain = int(6 * math.sin(y * 0.45))
        img[y, :] = np.clip(base + tint + grain, 0, 255)
    for y in range(0, size, 16):
        img[y : y + 1, :] = [95, 68, 42]
    noise = rng.integers(-5, 6, size=(size, size, 1))
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def _make_concrete_tex() -> np.ndarray:
    size = 128
    rng = np.random.default_rng(13)
    base = np.full((size, size, 3), 132, dtype=np.int16)
    noise = rng.integers(-14, 15, size=(size, size, 1))
    img = np.clip(base + noise, 0, 255).astype(np.uint8)
    img[0:2, :] = [102, 104, 108]
    img[:, 0:2] = [102, 104, 108]
    return img


def _make_grass_tex() -> np.ndarray:
    size = 128
    rng = np.random.default_rng(99)
    img = np.zeros((size, size, 3), dtype=np.int16)
    img[:, :, 0] = 68
    img[:, :, 1] = 138
    img[:, :, 2] = 62
    noise = rng.integers(-16, 17, size=(size, size, 3))
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def _make_wall_tex() -> np.ndarray:
    size = 128
    rng = np.random.default_rng(21)
    img = np.full((size, size, 3), 226, dtype=np.int16)
    img[:, :, 2] = 232
    noise = rng.integers(-5, 6, size=(size, size, 1))
    img = np.clip(img + noise, 0, 255).astype(np.uint8)
    img[size - 12 :, :] = [145, 152, 162]  # subtle baseboard trim
    return img


class Renderer3D:
    """Interactive PyOpenGL 3D renderer for AIRA-NAV."""

    def __init__(self) -> None:
        self.quadric = gluNewQuadric()
        self.textures: Dict[str, int] = {}
        self.label_textures: Dict[Tuple[str, str], Tuple[int, int, int]] = {}
        self._label_font = None
        self.static_list_id: Optional[int] = None
        self._static_env_key: Optional[str] = None
        self._initialized = False

        # Planar shadow projection onto y = 0.004 from light at (12, 26, 10, 1)
        lx, ly, lz = 12.0, 26.0, 10.0
        self.shadow_matrix = (
            ly, 0.0, 0.0, 0.0,
            -lx, 0.0, -lz, -1.0,
            0.0, 0.0, ly, 0.0,
            0.0, 0.004 * ly, 0.0, ly,
        )

    def init_gl(self, width: int, height: int) -> None:
        """Initialize OpenGL state, lighting, depth testing, and procedural textures."""
        glViewport(0, 0, width, height)
        glClearColor(0.08, 0.11, 0.16, 1.0)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_NORMALIZE)
        glShadeModel(GL_SMOOTH)

        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_LIGHT1)
        glEnable(GL_COLOR_MATERIAL)
        glColorMaterial(GL_FRONT_AND_BACK, GL_AMBIENT_AND_DIFFUSE)

        glLightfv(GL_LIGHT0, GL_AMBIENT, (0.32, 0.34, 0.38, 1.0))
        glLightfv(GL_LIGHT0, GL_DIFFUSE, (0.85, 0.86, 0.88, 1.0))
        glLightfv(GL_LIGHT0, GL_SPECULAR, (0.35, 0.35, 0.35, 1.0))
        glLightfv(GL_LIGHT0, GL_POSITION, (12.0, 26.0, 10.0, 1.0))

        glLightfv(GL_LIGHT1, GL_AMBIENT, (0.12, 0.14, 0.18, 1.0))
        glLightfv(GL_LIGHT1, GL_DIFFUSE, (0.35, 0.40, 0.48, 1.0))
        glLightfv(GL_LIGHT1, GL_POSITION, (-14.0, 16.0, -12.0, 1.0))

        glMaterialfv(GL_FRONT_AND_BACK, GL_SPECULAR, (0.25, 0.25, 0.25, 1.0))

        self._create_textures()
        self._initialized = True

    def resize(self, width: int, height: int) -> None:
        h = max(1, height)
        glViewport(0, 0, width, h)
        glMatrixMode(GL_PROJECTION)
        glLoadIdentity()
        gluPerspective(config.FOV, width / float(h), config.NEAR_PLANE, config.FAR_PLANE)
        glMatrixMode(GL_MODELVIEW)

    def _upload_texture(self, name: str, data: np.ndarray) -> None:
        tex_id = glGenTextures(1)
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_S, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_WRAP_T, GL_REPEAT)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        h, w, _ = data.shape
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGB, w, h, 0, GL_RGB, GL_UNSIGNED_BYTE, data.tobytes())
        self.textures[name] = int(tex_id)

    def _create_textures(self) -> None:
        self._upload_texture(
            "hospital_tile",
            _make_checker_tile_tex((228, 236, 240), (212, 224, 230), (170, 185, 195)),
        )
        self._upload_texture(
            "supermarket_tile",
            _make_checker_tile_tex((235, 232, 224), (222, 218, 208), (180, 176, 168)),
        )
        self._upload_texture(
            "carpet",
            _make_checker_tile_tex((110, 124, 142), (100, 114, 132), (84, 96, 112)),
        )
        self._upload_texture("wood", _make_wood_tex())
        self._upload_texture("concrete", _make_concrete_tex())
        self._upload_texture("grass", _make_grass_tex())
        self._upload_texture("wall", _make_wall_tex())

    def invalidate_static_cache(self) -> None:
        if self.static_list_id is not None:
            glDeleteLists(self.static_list_id, 1)
            self.static_list_id = None
            self._static_env_key = None

    # ------------------------------------------------------------------
    # Low-level 3D Primitives
    # ------------------------------------------------------------------
    @staticmethod
    def _draw_box(w: float, h: float, d: float) -> None:
        """Draw an axis-aligned box centered in X/Z with base at Y=0 and top at Y=h."""
        hw, hd = w * 0.5, d * 0.5
        glBegin(GL_QUADS)
        # Top
        glNormal3f(0, 1, 0)
        glTexCoord2f(0, 0); glVertex3f(-hw, h, -hd)
        glTexCoord2f(1, 0); glVertex3f(-hw, h, hd)
        glTexCoord2f(1, 1); glVertex3f(hw, h, hd)
        glTexCoord2f(0, 1); glVertex3f(hw, h, -hd)
        # Bottom
        glNormal3f(0, -1, 0)
        glVertex3f(-hw, 0, -hd); glVertex3f(hw, 0, -hd)
        glVertex3f(hw, 0, hd); glVertex3f(-hw, 0, hd)
        # Front (+Z)
        glNormal3f(0, 0, 1)
        glTexCoord2f(0, 0); glVertex3f(-hw, 0, hd)
        glTexCoord2f(1, 0); glVertex3f(hw, 0, hd)
        glTexCoord2f(1, 1); glVertex3f(hw, h, hd)
        glTexCoord2f(0, 1); glVertex3f(-hw, h, hd)
        # Back (-Z)
        glNormal3f(0, 0, -1)
        glTexCoord2f(0, 0); glVertex3f(hw, 0, -hd)
        glTexCoord2f(1, 0); glVertex3f(-hw, 0, -hd)
        glTexCoord2f(1, 1); glVertex3f(-hw, h, -hd)
        glTexCoord2f(0, 1); glVertex3f(hw, h, -hd)
        # Left (-X)
        glNormal3f(-1, 0, 0)
        glTexCoord2f(0, 0); glVertex3f(-hw, 0, -hd)
        glTexCoord2f(1, 0); glVertex3f(-hw, 0, hd)
        glTexCoord2f(1, 1); glVertex3f(-hw, h, hd)
        glTexCoord2f(0, 1); glVertex3f(-hw, h, -hd)
        # Right (+X)
        glNormal3f(1, 0, 0)
        glTexCoord2f(0, 0); glVertex3f(hw, 0, hd)
        glTexCoord2f(1, 0); glVertex3f(hw, 0, -hd)
        glTexCoord2f(1, 1); glVertex3f(hw, h, -hd)
        glTexCoord2f(0, 1); glVertex3f(hw, h, hd)
        glEnd()

    def _draw_cylinder_y(self, radius: float, height: float, slices: int = 16) -> None:
        glPushMatrix()
        glRotatef(-90.0, 1.0, 0.0, 0.0)
        gluCylinder(self.quadric, radius, radius, height, slices, 1)
        glTranslatef(0.0, 0.0, height)
        gluDisk(self.quadric, 0.0, radius, slices, 1)
        glPopMatrix()

    # ------------------------------------------------------------------
    # Floor & Static Walls
    # ------------------------------------------------------------------
    def _draw_floor(self, bounds: Tuple[float, float, float, float], tex_name: str) -> None:
        min_x, max_x, min_z, max_z = bounds
        tex_id = self.textures.get(tex_name, self.textures.get("concrete", 0))
        glEnable(GL_TEXTURE_2D)
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glColor3f(1.0, 1.0, 1.0)
        rep_x = (max_x - min_x) * 0.45
        rep_z = (max_z - min_z) * 0.45
        glBegin(GL_QUADS)
        glNormal3f(0.0, 1.0, 0.0)
        glTexCoord2f(0.0, 0.0); glVertex3f(min_x, 0.0, min_z)
        glTexCoord2f(0.0, rep_z); glVertex3f(min_x, 0.0, max_z)
        glTexCoord2f(rep_x, rep_z); glVertex3f(max_x, 0.0, max_z)
        glTexCoord2f(rep_x, 0.0); glVertex3f(max_x, 0.0, min_z)
        glEnd()
        glDisable(GL_TEXTURE_2D)

        # Clear 1.0m metric floor grid for depth perception
        glDisable(GL_LIGHTING)
        glLineWidth(1.0)
        glColor3f(0.32, 0.38, 0.46)
        glBegin(GL_LINES)
        x = math.ceil(min_x)
        while x <= max_x:
            glVertex3f(x, 0.003, min_z)
            glVertex3f(x, 0.003, max_z)
            x += 1.0
        z = math.ceil(min_z)
        while z <= max_z:
            glVertex3f(min_x, 0.003, z)
            glVertex3f(max_x, 0.003, z)
            z += 1.0
        glEnd()
        glEnable(GL_LIGHTING)

    def _build_static_display_list(
        self,
        env_key: str,
        bounds: Tuple[float, float, float, float],
        floor_tex: str,
        static_walls: List[Obstacle],
    ) -> None:
        self.invalidate_static_cache()
        self.static_list_id = glGenLists(1)
        self._static_env_key = env_key
        glNewList(self.static_list_id, 0x1300)  # GL_COMPILE
        self._draw_floor(bounds, floor_tex)
        wall_tex = self.textures.get("wall", 0)
        for obs in static_walls:
            glPushMatrix()
            glTranslatef(obs.x, 0.0, obs.z)
            glRotatef(-math.degrees(obs.yaw), 0.0, 1.0, 0.0)
            if wall_tex and not obs.is_transparent:
                glEnable(GL_TEXTURE_2D)
                glBindTexture(GL_TEXTURE_2D, wall_tex)
                glColor3f(*obs.color)
                self._draw_box(obs.width, obs.height, obs.depth)
                glDisable(GL_TEXTURE_2D)
            else:
                glColor3f(*obs.color)
                self._draw_box(obs.width, obs.height, obs.depth)
            glPopMatrix()
        glEndList()

    # ------------------------------------------------------------------
    # Detailed Obstacle Drawers
    # ------------------------------------------------------------------
    def _draw_obstacle_model(self, obs: Obstacle, shadow_pass: bool = False) -> None:
        glPushMatrix()
        glTranslatef(obs.x, 0.0, obs.z)
        glRotatef(-math.degrees(obs.yaw), 0.0, 1.0, 0.0)

        cat = obs.category
        w, h, d = obs.width, obs.height, obs.depth

        if not shadow_pass:
            glColor3f(*obs.color)

        if cat == "bed":
            # Hospital bed: legs, metal frame, mattress, pillow, headboard & footboard
            for lx in (-w * 0.42, w * 0.42):
                for lz in (-d * 0.40, d * 0.40):
                    glPushMatrix()
                    glTranslatef(lx, 0.0, lz)
                    if not shadow_pass: glColor3f(0.45, 0.48, 0.52)
                    self._draw_box(0.06, 0.34, 0.06)
                    glPopMatrix()
            glPushMatrix()
            glTranslatef(0.0, 0.32, 0.0)
            if not shadow_pass: glColor3f(0.70, 0.74, 0.78)
            self._draw_box(w, 0.08, d)
            glTranslatef(0.0, 0.08, 0.0)
            if not shadow_pass: glColor3f(*obs.color)
            self._draw_box(w * 0.94, 0.18, d * 0.92)
            # Blanket accent
            glTranslatef(w * 0.12, 0.01, 0.0)
            if not shadow_pass: glColor3f(*obs.accent_color)
            self._draw_box(w * 0.62, 0.185, d * 0.93)
            # Pillow
            glTranslatef(-w * 0.44, 0.17, 0.0)
            if not shadow_pass: glColor3f(0.96, 0.97, 0.99)
            self._draw_box(0.28, 0.10, d * 0.62)
            glPopMatrix()
            # Headboard & footboard
            for hx, hh in ((-w * 0.48, h), (w * 0.48, h * 0.75)):
                glPushMatrix()
                glTranslatef(hx, 0.28, 0.0)
                if not shadow_pass: glColor3f(0.32, 0.42, 0.56)
                self._draw_box(0.06, hh - 0.28, d * 0.96)
                glPopMatrix()

        elif cat == "stretcher":
            glPushMatrix()
            for lx in (-w * 0.4, w * 0.4):
                for lz in (-d * 0.38, d * 0.38):
                    glPushMatrix()
                    glTranslatef(lx, 0.0, lz)
                    if not shadow_pass: glColor3f(0.35, 0.38, 0.42)
                    self._draw_cylinder_y(0.05, 0.52, 8)
                    glPopMatrix()
            glTranslatef(0.0, 0.52, 0.0)
            if not shadow_pass: glColor3f(*obs.color)
            self._draw_box(w, 0.14, d)
            glPopMatrix()

        elif cat == "iv_stand":
            if not shadow_pass: glColor3f(0.75, 0.78, 0.82)
            self._draw_cylinder_y(obs.radius * 0.95, 0.06, 12)
            self._draw_cylinder_y(0.025, h, 10)
            glPushMatrix()
            glTranslatef(0.0, h - 0.32, 0.10)
            if not shadow_pass: glColor3f(0.75, 0.92, 0.98)
            self._draw_box(0.08, 0.22, 0.12)
            glPopMatrix()

        elif cat == "wheelchair":
            if not shadow_pass: glColor3f(0.25, 0.28, 0.32)
            for sz in (-d * 0.44, d * 0.44):
                glPushMatrix()
                glTranslatef(-w * 0.10, 0.28, sz)
                self._draw_box(0.42, 0.42, 0.05)
                glPopMatrix()
            glPushMatrix()
            glTranslatef(0.0, 0.38, 0.0)
            if not shadow_pass: glColor3f(*obs.color)
            self._draw_box(w * 0.72, 0.08, d * 0.76)
            glTranslatef(-w * 0.32, 0.08, 0.0)
            self._draw_box(0.07, h - 0.46, d * 0.76)
            glPopMatrix()

        elif cat in ("trolley", "cart", "shopping_cart"):
            for lx in (-w * 0.40, w * 0.40):
                for lz in (-d * 0.40, d * 0.40):
                    glPushMatrix()
                    glTranslatef(lx, 0.0, lz)
                    if not shadow_pass: glColor3f(0.22, 0.24, 0.26)
                    self._draw_cylinder_y(0.045, 0.12, 8)
                    glPopMatrix()
            for sy in (0.14, 0.48, h - 0.06):
                glPushMatrix()
                glTranslatef(0.0, sy, 0.0)
                if not shadow_pass: glColor3f(*obs.color)
                self._draw_box(w, 0.05, d)
                glPopMatrix()
            for lx in (-w * 0.42, w * 0.42):
                for lz in (-d * 0.42, d * 0.42):
                    glPushMatrix()
                    glTranslatef(lx, 0.12, lz)
                    if not shadow_pass: glColor3f(0.55, 0.58, 0.62)
                    self._draw_box(0.04, h - 0.12, 0.04)
                    glPopMatrix()

        elif cat in ("desk", "table", "counter"):
            for lx in (-w * 0.43, w * 0.43):
                for lz in (-d * 0.42, d * 0.42):
                    glPushMatrix()
                    glTranslatef(lx, 0.0, lz)
                    if not shadow_pass: glColor3f(*obs.accent_color)
                    self._draw_box(0.06, h - 0.06, 0.06)
                    glPopMatrix()
            glPushMatrix()
            glTranslatef(0.0, h - 0.06, 0.0)
            if not shadow_pass: glColor3f(*obs.color)
            self._draw_box(w, 0.06, d)
            glPopMatrix()

        elif cat in ("chair", "bench", "sofa"):
            glPushMatrix()
            if not shadow_pass: glColor3f(*obs.color)
            self._draw_box(w, h * 0.46, d)
            glTranslatef(-w * 0.38, h * 0.46, 0.0)
            if not shadow_pass: glColor3f(*obs.accent_color)
            self._draw_box(w * 0.22, h * 0.54, d)
            glPopMatrix()

        elif cat in ("shelf", "rack", "cupboard", "fridge"):
            if cat in ("cupboard", "fridge"):
                self._draw_box(w, h, d)
            else:
                for lx in (-w * 0.45, w * 0.45):
                    for lz in (-d * 0.45, d * 0.45):
                        glPushMatrix()
                        glTranslatef(lx, 0.0, lz)
                        if not shadow_pass: glColor3f(*obs.accent_color)
                        self._draw_box(0.06, h, 0.06)
                        glPopMatrix()
                levels = 4
                for i in range(levels):
                    sy = (i + 0.5) * (h / levels)
                    glPushMatrix()
                    glTranslatef(0.0, sy, 0.0)
                    if not shadow_pass: glColor3f(*obs.color)
                    self._draw_box(w, 0.05, d)
                    glPopMatrix()

        elif cat == "forklift":
            if not shadow_pass: glColor3f(0.92, 0.65, 0.12)
            self._draw_box(w * 0.72, h * 0.58, d * 0.85)
            glPushMatrix()
            glTranslatef(w * 0.42, 0.05, 0.0)
            if not shadow_pass: glColor3f(0.22, 0.24, 0.28)
            self._draw_box(0.12, h, d * 0.75)
            glTranslatef(0.32, 0.05, -d * 0.22)
            self._draw_box(0.65, 0.04, 0.10)
            glTranslatef(0.0, 0.0, d * 0.44)
            self._draw_box(0.65, 0.04, 0.10)
            glPopMatrix()

        elif cat == "tree":
            if not shadow_pass: glColor3f(0.42, 0.28, 0.16)
            self._draw_cylinder_y(obs.radius * 0.32, h * 0.55, 10)
            glPushMatrix()
            glTranslatef(0.0, h * 0.68, 0.0)
            if not shadow_pass: glColor3f(0.18, 0.54, 0.24)
            gluSphere(self.quadric, obs.radius * 1.15, 12, 10)
            glPopMatrix()

        elif cat == "glass_partition":
            if shadow_pass:
                self._draw_box(w, h, d)
            else:
                glEnable(GL_BLEND)
                glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                glColor4f(0.55, 0.82, 0.94, 0.38)
                self._draw_box(w, h, d)
                glDisable(GL_BLEND)
                # Metal frame
                glColor3f(0.35, 0.38, 0.42)
                self._draw_box(w, 0.06, d * 1.1)

        else:
            if obs.shape == "cylinder":
                self._draw_cylinder_y(obs.radius, h, 14)
            else:
                self._draw_box(w, h, d)

        glPopMatrix()

    # ------------------------------------------------------------------
    # Detailed 3D Differential-Drive Robot
    # ------------------------------------------------------------------
    def draw_robot(self, robot: Robot, shadow_pass: bool = False) -> None:
        glPushMatrix()
        glTranslatef(robot.x, 0.0, robot.z)
        glRotatef(-math.degrees(robot.yaw), 0.0, 1.0, 0.0)

        # 1. Main Chassis (lower & upper deck)
        glPushMatrix()
        glTranslatef(0.0, 0.07, 0.0)
        if not shadow_pass: glColor3f(0.16, 0.20, 0.26)
        self._draw_box(config.ROBOT_CHASSIS_LENGTH, 0.08, config.ROBOT_CHASSIS_WIDTH)
        glTranslatef(0.0, 0.08, 0.0)
        if not shadow_pass: glColor3f(0.88, 0.90, 0.93)
        self._draw_box(config.ROBOT_CHASSIS_LENGTH * 0.90, 0.09, config.ROBOT_CHASSIS_WIDTH * 0.88)
        glPopMatrix()

        # 2. Battery Compartment + Charge LED Bar (rear top)
        glPushMatrix()
        glTranslatef(-0.14, 0.24, 0.0)
        if not shadow_pass: glColor3f(0.22, 0.25, 0.30)
        self._draw_box(0.16, 0.05, 0.22)
        if not shadow_pass:
            frac = robot.battery / 100.0
            if frac > 0.5:
                glColor3f(0.15, 0.92, 0.38)
            elif frac > 0.2:
                glColor3f(0.98, 0.78, 0.12)
            else:
                glColor3f(0.96, 0.20, 0.20)
            glTranslatef(0.0, 0.052, 0.0)
            self._draw_box(0.03, 0.012, 0.16 * max(0.1, frac))
        glPopMatrix()

        # 3. Left & Right Independently Rotating Drive Wheels
        half_b = robot.wheel_base * 0.5
        wr = robot.wheel_radius
        ww = config.ROBOT_WHEEL_WIDTH
        for side, angle in ((-1.0, robot.left_wheel_angle), (1.0, robot.right_wheel_angle)):
            glPushMatrix()
            glTranslatef(0.03, wr, side * half_b)
            glRotatef(math.degrees(angle), 0.0, 0.0, -1.0)
            # Tire
            if not shadow_pass: glColor3f(0.10, 0.11, 0.13)
            glPushMatrix()
            glTranslatef(0.0, 0.0, -ww * 0.5)
            gluCylinder(self.quadric, wr, wr, ww, 16, 1)
            gluDisk(self.quadric, 0.0, wr, 16, 1)
            glTranslatef(0.0, 0.0, ww)
            gluDisk(self.quadric, 0.0, wr, 16, 1)
            glPopMatrix()
            # Hubcap + visible rotating spoke bar
            if not shadow_pass:
                glColor3f(0.20, 0.65, 0.95)
                glTranslatef(0.0, 0.0, side * (ww * 0.52))
                self._draw_box(wr * 1.4, 0.024, 0.015)
                self._draw_box(0.024, wr * 1.4, 0.015)
            glPopMatrix()

        # 4. Rear Support Caster Wheel
        glPushMatrix()
        glTranslatef(-0.22, config.ROBOT_CASTER_RADIUS, 0.0)
        glRotatef(math.degrees(robot.caster_yaw), 0.0, 1.0, 0.0)
        if not shadow_pass: glColor3f(0.32, 0.35, 0.38)
        gluSphere(self.quadric, config.ROBOT_CASTER_RADIUS, 10, 8)
        glPopMatrix()

        # 5. Top-Mounted 360° LiDAR Sensor Turret
        glPushMatrix()
        glTranslatef(0.04, 0.24, 0.0)
        if not shadow_pass: glColor3f(0.18, 0.22, 0.28)
        self._draw_cylinder_y(0.075, 0.05, 16)
        glTranslatef(0.0, 0.05, 0.0)
        glRotatef(math.degrees(robot.lidar_spin_angle), 0.0, 1.0, 0.0)
        if not shadow_pass: glColor3f(0.08, 0.10, 0.14)
        self._draw_cylinder_y(0.068, 0.055, 16)
        if not shadow_pass:
            glColor3f(0.0, 0.90, 1.0)
            glTranslatef(0.0, 0.025, 0.0)
            self._draw_cylinder_y(0.071, 0.015, 16)
        glPopMatrix()

        # 6. Front Stereo Camera + Ultrasonic Housings + Headlights
        if not shadow_pass:
            # Stereo camera
            glPushMatrix()
            glTranslatef(0.25, 0.245, 0.0)
            glColor3f(0.14, 0.16, 0.20)
            self._draw_box(0.06, 0.05, 0.15)
            glColor3f(0.10, 0.45, 0.85)
            for cz in (-0.04, 0.04):
                glPushMatrix()
                glTranslatef(0.032, 0.025, cz)
                gluSphere(self.quadric, 0.014, 8, 8)
                glPopMatrix()
            glPopMatrix()

            # Front headlights
            for hz in (-0.13, 0.13):
                glPushMatrix()
                glTranslatef(0.28, 0.14, hz)
                glColor3f(1.0, 0.96, 0.78)
                gluSphere(self.quadric, 0.024, 8, 8)
                glPopMatrix()

            # Rear brake / reverse indicators
            for rz in (-0.12, 0.12):
                glPushMatrix()
                glTranslatef(-0.28, 0.14, rz)
                if robot.emergency_braking or robot.linear_vel < -0.05:
                    glColor3f(1.0, 0.12, 0.12)
                else:
                    glColor3f(0.55, 0.12, 0.12)
                gluSphere(self.quadric, 0.022, 8, 8)
                glPopMatrix()

            # Side ultrasonic sensor housings
            for uz in (-0.21, 0.21):
                glPushMatrix()
                glTranslatef(0.14, 0.13, uz)
                glColor3f(0.65, 0.70, 0.76)
                self._draw_box(0.06, 0.035, 0.025)
                glPopMatrix()

        glPopMatrix()

    # ------------------------------------------------------------------
    # Human Agents
    # ------------------------------------------------------------------
    def draw_human(self, human: object, shadow_pass: bool = False) -> None:
        hx = getattr(human, "x", 0.0)
        hz = getattr(human, "z", 0.0)
        hyaw = getattr(human, "yaw", 0.0)
        phase = getattr(human, "walk_phase", 0.0)
        shirt = getattr(human, "shirt_color", (0.25, 0.55, 0.85))
        pants = getattr(human, "pants_color", (0.20, 0.24, 0.30))

        glPushMatrix()
        glTranslatef(hx, 0.0, hz)
        glRotatef(-math.degrees(hyaw), 0.0, 1.0, 0.0)

        swing = math.sin(phase) * 20.0
        for side, sgn in ((-0.09, 1.0), (0.09, -1.0)):
            glPushMatrix()
            glTranslatef(0.0, 0.76, side)
            glRotatef(swing * sgn, 0.0, 0.0, 1.0)
            glTranslatef(0.0, -0.76, 0.0)
            if not shadow_pass: glColor3f(*pants)
            self._draw_box(0.14, 0.76, 0.13)
            glPopMatrix()

        # Torso
        glPushMatrix()
        glTranslatef(0.0, 0.76, 0.0)
        if not shadow_pass: glColor3f(*shirt)
        self._draw_box(0.24, 0.56, 0.38)
        glPopMatrix()

        # Arms
        for side, sgn in ((-0.24, -1.0), (0.24, 1.0)):
            glPushMatrix()
            glTranslatef(0.0, 1.26, side)
            glRotatef(swing * 0.7 * sgn, 0.0, 0.0, 1.0)
            glTranslatef(0.0, -0.46, 0.0)
            if not shadow_pass: glColor3f(*shirt)
            self._draw_box(0.10, 0.46, 0.10)
            glPopMatrix()

        # Head
        glPushMatrix()
        glTranslatef(0.0, 1.46, 0.0)
        if not shadow_pass: glColor3f(0.92, 0.76, 0.64)
        gluSphere(self.quadric, 0.13, 10, 10)
        glPopMatrix()

        glPopMatrix()

    # ------------------------------------------------------------------
    # Overlays: LiDAR, Paths, Predictions, Goal Beacon
    # ------------------------------------------------------------------
    def draw_lidar_rays(
        self,
        robot: Robot,
        angles: np.ndarray,
        distances: np.ndarray,
    ) -> None:
        glDisable(GL_LIGHTING)
        glLineWidth(1.6)
        y = config.ROBOT_LIDAR_HEIGHT
        rx, rz = robot.x, robot.z
        glBegin(GL_LINES)
        for ang, dist in zip(angles, distances):
            if dist < config.LIDAR_CAUTION_DIST:
                glColor3f(1.0, 0.125, 0.584)  # Neon Rose: danger alert
            elif dist < config.LIDAR_SAFE_DIST:
                glColor3f(0.55, 0.38, 0.72)   # Caution transition
            else:
                glColor3f(0.0, 0.482, 0.655)  # Cerulean Blue: safe scan
            wx = rx + dist * math.cos(ang)
            wz = rz + dist * math.sin(ang)
            glVertex3f(rx, y, rz)
            glVertex3f(wx, y, wz)
        glEnd()

        # Detected obstacle region markers at LiDAR hit points within caution/danger range
        glLineWidth(2.4)
        glBegin(GL_LINES)
        for ang, dist in zip(angles, distances):
            if dist < config.LIDAR_SAFE_DIST and dist < config.LIDAR_MAX_RANGE - 0.1:
                if dist < config.LIDAR_CAUTION_DIST:
                    glColor3f(1.0, 0.15, 0.15)
                else:
                    glColor3f(1.0, 0.78, 0.10)
                wx = rx + dist * math.cos(ang)
                wz = rz + dist * math.sin(ang)
                glVertex3f(wx, 0.05, wz)
                glVertex3f(wx, 0.55, wz)
        glEnd()
        glEnable(GL_LIGHTING)

    def draw_paths_and_goal(
        self,
        planned_path: List[Tuple[float, float]],
        trajectory: List[Tuple[float, float]],
        goal: Optional[Tuple[float, float]],
        sim_time: float,
        predictions: Optional[List[dict]] = None,
        start_pos: Optional[Tuple[float, float]] = None,
        original_path: Optional[List[Tuple[float, float]]] = None,
        replan_count: int = 0,
        dynamic_obstacles: Optional[List[Obstacle]] = None,
    ) -> None:
        glDisable(GL_LIGHTING)

        # Moving obstacle patrol trajectories (amber)
        if dynamic_obstacles:
            glLineWidth(2.0)
            glColor3f(1.0, 0.58, 0.15)
            for obs in dynamic_obstacles:
                if obs.is_dynamic and len(obs.patrol_points) > 1:
                    glBegin(GL_LINE_STRIP)
                    for px, pz in obs.patrol_points:
                        glVertex3f(px, 0.07, pz)
                    glEnd()

        # Original planned path (sky-blue)
        if original_path and len(original_path) > 1 and replan_count > 1:
            glLineWidth(2.2)
            glColor3f(0.25, 0.60, 0.95)
            glBegin(GL_LINE_STRIP)
            for px, pz in original_path:
                glVertex3f(px, 0.05, pz)
            glEnd()

        # Actual robot trajectory (vivid emerald)
        if len(trajectory) > 1:
            glLineWidth(3.0)
            glColor3f(0.15, 0.95, 0.52)
            glBegin(GL_LINE_STRIP)
            for px, pz in trajectory:
                glVertex3f(px, 0.06, pz)
            glEnd()

        # Active planned / replanned route (Neon Rose if replanned, else Cerulean Blue)
        if len(planned_path) > 1:
            glLineWidth(3.6)
            if replan_count > 1:
                glColor3f(1.0, 0.125, 0.584)  # Neon Rose replanned alert route
            else:
                glColor3f(0.0, 0.482, 0.655)  # Cerulean Blue primary path
            glBegin(GL_LINE_STRIP)
            for px, pz in planned_path:
                glVertex3f(px, 0.10, pz)
            glEnd()

            # Subtle X-ray elevated guide so path never disappears behind robot/walls
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glDepthMask(False)
            if replan_count > 1:
                glColor4f(1.0, 0.125, 0.584, 0.40)
            else:
                glColor4f(0.0, 0.482, 0.655, 0.40)
            glLineWidth(2.0)
            glBegin(GL_LINE_STRIP)
            for px, pz in planned_path:
                glVertex3f(px, 0.28, pz)
            glEnd()
            glDepthMask(True)
            glDisable(GL_BLEND)

        # Predictive human trajectories
        if predictions:
            glLineWidth(2.2)
            for pred in predictions:
                pts = pred.get("future_positions", [])
                risk = pred.get("risk", 0.0)
                if len(pts) > 1:
                    if risk > 0.65:
                        glColor3f(1.0, 0.22, 0.22)
                    elif risk > 0.3:
                        glColor3f(1.0, 0.72, 0.15)
                    else:
                        glColor3f(0.4, 0.9, 0.95)
                    glBegin(GL_LINE_STRIP)
                    for px, pz in pts:
                        glVertex3f(px, 0.11, pz)
                    glEnd()
                # Collision prediction zone ring
                if risk > 0.35 and "conflict_point" in pred:
                    cx, cz = pred["conflict_point"]
                    cr = pred.get("conflict_radius", 0.55)
                    glEnable(GL_BLEND)
                    glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
                    glPushMatrix()
                    glTranslatef(cx, 0.05, cz)
                    glRotatef(-90.0, 1.0, 0.0, 0.0)
                    glColor4f(1.0, 0.18 if risk > 0.65 else 0.65, 0.12, 0.42)
                    gluDisk(self.quadric, cr * 0.72, cr, 20, 1)
                    glPopMatrix()
                    glDisable(GL_BLEND)

        # Green Starting Position Marker
        if start_pos is not None:
            sx, sz = start_pos
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glPushMatrix()
            glTranslatef(sx, 0.04, sz)
            glRotatef(-90.0, 1.0, 0.0, 0.0)
            glColor4f(0.12, 0.92, 0.38, 0.75)
            gluDisk(self.quadric, 0.32, 0.50, 24, 1)
            glColor4f(0.15, 0.95, 0.45, 0.25)
            gluCylinder(self.quadric, 0.12, 0.04, 1.1, 14, 1)
            glPopMatrix()
            glDisable(GL_BLEND)

        # Neon Rose Destination Marker Beacon (#FF2095)
        if goal is not None:
            gx, gz = goal
            pulse = 0.50 + 0.12 * math.sin(sim_time * 4.5)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glPushMatrix()
            glTranslatef(gx, 0.04, gz)
            glRotatef(-90.0, 1.0, 0.0, 0.0)
            glColor4f(1.0, 0.125, 0.584, 0.85)
            gluDisk(self.quadric, pulse * 0.68, pulse, 24, 1)
            glColor4f(1.0, 0.22, 0.22, 0.28)
            gluCylinder(self.quadric, 0.16, 0.05, 1.9, 16, 1)
            glPopMatrix()
            glDisable(GL_BLEND)

        glEnable(GL_LIGHTING)

    # ------------------------------------------------------------------
    # Full Frame Render
    # ------------------------------------------------------------------
    def render_scene(
        self,
        env_key: str,
        bounds: Tuple[float, float, float, float],
        floor_tex: str,
        obstacles: List[Obstacle],
        robot: Robot,
        humans: Iterable[object],
        lidar_angles: Optional[np.ndarray],
        lidar_distances: Optional[np.ndarray],
        planned_path: List[Tuple[float, float]],
        goal: Optional[Tuple[float, float]],
        cam_pos: Tuple[float, float, float],
        cam_target: Tuple[float, float, float],
        sim_time: float,
        predictions: Optional[List[dict]] = None,
        start_pos: Optional[Tuple[float, float]] = None,
        original_path: Optional[List[Tuple[float, float]]] = None,
        replan_count: int = 0,
        locations: Optional[Iterable[object]] = None,
        current_location_name: str = "",
        selected_destination_name: str = "",
    ) -> None:
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glMatrixMode(GL_MODELVIEW)
        glLoadIdentity()
        gluLookAt(
            cam_pos[0], cam_pos[1], cam_pos[2],
            cam_target[0], cam_target[1], cam_target[2],
            0.0, 1.0, 0.0,
        )

        # Keep static walls + floor cached in a display list
        static_walls = [o for o in obstacles if o.category == "wall" and not o.is_dynamic]
        if self.static_list_id is None or self._static_env_key != env_key:
            self._build_static_display_list(env_key, bounds, floor_tex, static_walls)

        if self.static_list_id is not None:
            glCallList(self.static_list_id)

        # Frustum culling helper (view cone check)
        vx = cam_target[0] - cam_pos[0]
        vz = cam_target[2] - cam_pos[2]
        vlen = max(1e-5, math.hypot(vx, vz))
        vx /= vlen
        vz /= vlen

        visible_obs: List[Obstacle] = []
        for o in obstacles:
            if o.category == "wall" and not o.is_dynamic:
                continue
            if config.ENABLE_FRUSTUM_CULLING:
                dx = o.x - cam_pos[0]
                dz = o.z - cam_pos[2]
                dist = math.hypot(dx, dz)
                if dist > 45.0:
                    continue
                if dist > 6.0 and (dx * vx + dz * vz) / dist < -0.25:
                    continue
            visible_obs.append(o)

        humans_list = list(humans)

        # Fast planar shadows on the floor
        if config.ENABLE_SHADOWS:
            glDisable(GL_LIGHTING)
            glEnable(GL_BLEND)
            glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
            glDepthMask(False)
            glPushMatrix()
            glMultMatrixf(self.shadow_matrix)
            glColor4f(0.0, 0.0, 0.0, 0.24)
            for o in visible_obs:
                self._draw_obstacle_model(o, shadow_pass=True)
            self.draw_robot(robot, shadow_pass=True)
            for h in humans_list:
                self.draw_human(h, shadow_pass=True)
            glPopMatrix()
            glDepthMask(True)
            glDisable(GL_BLEND)
            glEnable(GL_LIGHTING)

        # Opaque obstacles first, then transparent glass partitions
        for o in visible_obs:
            if not o.is_transparent:
                self._draw_obstacle_model(o, shadow_pass=False)
        for o in visible_obs:
            if o.is_transparent:
                self._draw_obstacle_model(o, shadow_pass=False)

        # Robot & humans
        self.draw_robot(robot, shadow_pass=False)
        for h in humans_list:
            self.draw_human(h, shadow_pass=False)

        # Paths, Goal, Predictions, LiDAR
        dyn_obs = [o for o in obstacles if o.is_dynamic]
        self.draw_paths_and_goal(
            planned_path,
            robot.trajectory,
            goal,
            sim_time,
            predictions,
            start_pos=start_pos,
            original_path=original_path,
            replan_count=replan_count,
            dynamic_obstacles=dyn_obs,
        )
        if lidar_angles is not None and lidar_distances is not None:
            self.draw_lidar_rays(robot, lidar_angles, lidar_distances)
        if locations:
            self.draw_location_labels(locations, current_location_name, selected_destination_name)

    def _get_label_texture(self, loc_id: str, text: str, style: str) -> Tuple[int, int, int]:
        key = (loc_id, style)
        if key in self.label_textures:
            return self.label_textures[key]
        import pygame
        if self._label_font is None:
            pygame.font.init()
            self._label_font = pygame.font.SysFont("consolas", 13, bold=True)
        if style == "dest":
            bg, bd, fg = (10, 10, 10, 230), (255, 32, 149, 245), (255, 255, 255)
        elif style == "curr":
            bg, bd, fg = (10, 10, 10, 225), (0, 175, 230, 245), (240, 248, 255)
        else:
            bg, bd, fg = (10, 10, 10, 200), (0, 123, 167, 215), (225, 234, 242)
        txt_surf = self._label_font.render(text, True, fg)
        pw = txt_surf.get_width() + 14
        ph = txt_surf.get_height() + 8
        surf = pygame.Surface((pw, ph), pygame.SRCALPHA)
        pygame.draw.rect(surf, bg, (0, 0, pw, ph), border_radius=5)
        pygame.draw.rect(surf, bd, (0, 0, pw, ph), width=1, border_radius=5)
        surf.blit(txt_surf, (7, 4))
        raw = pygame.image.tostring(surf, "RGBA", True)
        tex_id = int(glGenTextures(1))
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, pw, ph, 0, GL_RGBA, GL_UNSIGNED_BYTE, raw)
        self.label_textures[key] = (tex_id, pw, ph)
        return self.label_textures[key]

    def draw_location_labels(
        self,
        locations: Iterable[object],
        current_location_name: str = "",
        selected_destination_name: str = "",
    ) -> None:
        """Project room/zone coordinates to screen space and draw crisp non-overlapping labels."""
        vp = glGetIntegerv(GL_VIEWPORT)
        mv = glGetDoublev(GL_MODELVIEW_MATRIX)
        pj = glGetDoublev(GL_PROJECTION_MATRIX)
        vw, vh = int(vp[2]), int(vp[3])
        if vw <= 0 or vh <= 0:
            return

        projected = []
        for loc in locations:
            lx, lz = loc.position
            try:
                sx, sy, sz = gluProject(float(lx), 2.55, float(lz), mv, pj, vp)
            except Exception:
                continue
            if 0.0 < sz < 1.0 and 20 < sx < vw - 20 and 20 < sy < vh - 20:
                style = "dest" if loc.name == selected_destination_name else ("curr" if loc.name == current_location_name else "norm")
                projected.append((sz, loc, sx, sy, style))

        if not projected:
            return
        projected.sort(key=lambda item: item[0])

        glDisable(GL_LIGHTING)
        glDisable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_TEXTURE_2D)

        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        glOrtho(0, vw, 0, vh, -1, 1)
        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()
        glColor4f(1.0, 1.0, 1.0, 1.0)

        placed: List[Tuple[float, float, float, float]] = []
        hud_rects = self._hud_occlusion_rects(vw, vh, pad=6.0)
        for _, loc, sx, sy, style in projected:
            label_txt = loc.name
            if style == "dest":
                label_txt = f"{loc.name} [GOAL]"
            elif style == "curr":
                label_txt = f"{loc.name} [HERE]"
            tex_id, pw, ph = self._get_label_texture(loc.location_id, label_txt, style)
            pos = self._place_label_avoiding_occlusion(sx, sy, pw, ph, vw, vh, placed, hud_rects)
            if pos is None:
                continue
            x0, y0 = pos
            placed.append((x0, y0, x0 + pw, y0 + ph))
            glBindTexture(GL_TEXTURE_2D, tex_id)
            glBegin(GL_QUADS)
            glTexCoord2f(0.0, 0.0); glVertex2f(x0, y0)
            glTexCoord2f(1.0, 0.0); glVertex2f(x0 + pw, y0)
            glTexCoord2f(1.0, 1.0); glVertex2f(x0 + pw, y0 + ph)
            glTexCoord2f(0.0, 1.0); glVertex2f(x0, y0 + ph)
            glEnd()

        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)
        glDisable(GL_TEXTURE_2D)
        glDisable(GL_BLEND)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)

    @staticmethod
    def _hud_occlusion_rects(vw: int, vh: int, pad: float = 6.0) -> List[Tuple[float, float, float, float]]:
        """Screen-space rectangles occupied by Hud3D panels (OpenGL bottom-left origin)."""
        return [
            (14 - pad, vh - 14 - 188 - pad, 14 + 340 + pad, vh - 14 + pad),
            (vw - 14 - 265 - pad, vh - 14 - 175 - pad, vw - 14 + pad, vh - 14 + pad),
            (vw - 14 - 360 - pad, 14 - pad, vw - 14 + pad, 14 + 365 + pad),
        ]

    @staticmethod
    def _place_label_avoiding_occlusion(
        sx: float,
        sy: float,
        pw: float,
        ph: float,
        vw: int,
        vh: int,
        placed: List[Tuple[float, float, float, float]],
        hud_rects: List[Tuple[float, float, float, float]],
    ) -> Optional[Tuple[float, float]]:
        """Find a readable screen-space position avoiding HUD panels and other labels."""
        base_x = sx - pw * 0.5
        base_y = sy - ph * 0.5
        step_y = ph + 6.0
        step_x = max(40.0, pw * 0.6)
        offsets = [
            (0.0, 0.0),
            (0.0, step_y),
            (0.0, -step_y),
            (-step_x, 0.0),
            (step_x, 0.0),
            (0.0, 2.0 * step_y),
            (0.0, -2.0 * step_y),
        ]
        blockers = placed + hud_rects
        for dx, dy in offsets:
            x0 = base_x + dx
            y0 = base_y + dy
            x1 = x0 + pw
            y1 = y0 + ph
            if x0 < 8.0 or x1 > vw - 8.0 or y0 < 8.0 or y1 > vh - 8.0:
                continue
            if not any(not (x1 < bx0 or x0 > bx1 or y1 < by0 or y0 > by1) for (bx0, by0, bx1, by1) in blockers):
                return (x0, y0)
        return None
