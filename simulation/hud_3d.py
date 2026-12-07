"""
Advanced 3D HUD Overlay for AIRA-NAV.

Renders a crisp, uncluttered semi-transparent telemetry HUD directly over
the PyOpenGL viewport displaying:
- Robot position, speed, battery
- Destination & navigation progress
- LiDAR status, AI confidence, current AI action
- Collision risk, Time-To-Collision (TTC)
- Replans, recovery status, human-agent count, FPS & mission status
"""

from __future__ import annotations

from typing import Any, Dict

import pygame
from OpenGL.GL import (
    GL_BLEND,
    GL_DEPTH_TEST,
    GL_LIGHTING,
    GL_LINEAR,
    GL_MODELVIEW,
    GL_ONE_MINUS_SRC_ALPHA,
    GL_PROJECTION,
    GL_QUADS,
    GL_RGBA,
    GL_SRC_ALPHA,
    GL_TEXTURE_2D,
    GL_TEXTURE_MAG_FILTER,
    GL_TEXTURE_MIN_FILTER,
    GL_UNSIGNED_BYTE,
    glBegin,
    glBindTexture,
    glBlendFunc,
    glColor4f,
    glDisable,
    glEnable,
    glEnd,
    glGenTextures,
    glLoadIdentity,
    glMatrixMode,
    glOrtho,
    glPopMatrix,
    glPushMatrix,
    glTexCoord2f,
    glTexImage2D,
    glTexParameteri,
    glVertex2f,
)


class Hud3D:
    """OpenGL textured-quad HUD overlay."""

    def __init__(self) -> None:
        pygame.font.init()
        self.font_title = pygame.font.SysFont("consolas", 16, bold=True)
        self.font_body = pygame.font.SysFont("consolas", 13)
        self.font_compact = pygame.font.SysFont("consolas", 11)
        self.tex_left: int | None = None
        self.tex_right: int | None = None
        self.tex_dest: int | None = None
        self._frame_counter = 0
        self._last_hud_key: tuple[Any, ...] | None = None
        self.hitboxes: list[tuple[pygame.Rect, str, Any]] = []

    def _surface_to_texture(self, surf: pygame.Surface, tex_id: int | None) -> int:
        if tex_id is None:
            tex_id = int(glGenTextures(1))
        raw = pygame.image.tostring(surf, "RGBA", True)
        w, h = surf.get_size()
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MIN_FILTER, GL_LINEAR)
        glTexParameteri(GL_TEXTURE_2D, GL_TEXTURE_MAG_FILTER, GL_LINEAR)
        glTexImage2D(GL_TEXTURE_2D, 0, GL_RGBA, w, h, 0, GL_RGBA, GL_UNSIGNED_BYTE, raw)
        return tex_id

    def _build_left_panel(self, t: Dict[str, Any]) -> pygame.Surface:
        w, h = 340, 188
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        nav_lbl = "PAUSED" if t.get("paused", False) else t.get("nav_status_label", t.get("mission_status", "WAITING"))
        alert = nav_lbl in ("REPLANNING", "FAILED")
        border_col = (255, 32, 149, 240) if alert else (0, 123, 167, 235)
        pygame.draw.rect(surf, (10, 10, 10, 215), (0, 0, w, h), border_radius=8)
        pygame.draw.rect(surf, border_col, (0, 0, w, h), width=1, border_radius=8)

        env_title = str(t.get("env_label", t.get("env_key", "")))
        if env_title.startswith("AIRA-NAV "):
            env_title = env_title[len("AIRA-NAV "):]
        title_surf = self.font_title.render(f"AIRA-NAV  |  {env_title}", True, (0, 165, 225))
        if title_surf.get_width() > w - 24:
            title_surf = self.font_body.render(f"AIRA-NAV  |  {env_title[:28]}", True, (0, 165, 225))
        surf.blit(title_surf, (12, 10))

        status_col = (255, 32, 149) if nav_lbl in ("REPLANNING", "FAILED", "ARRIVED") else (
            (0, 185, 240) if nav_lbl == "NAVIGATING" else (225, 232, 238)
        )
        pct = float(t.get("progress_pct", 0.0))
        rem = float(t.get("distance_remaining", 0.0))
        lines = [
            (f"Location   : {t.get('current_room', 'Unknown')}", (240, 244, 248)),
            (f"Destination: {t.get('destination_name', 'None')}", (255, 32, 149)),
            (f"Status     : {nav_lbl} ({t.get('waypoint_progress', '1/1')})", status_col),
            (f"Difficulty : {t.get('survival_mode', 'NORMAL')}", (215, 224, 232)),
            (f"Progress   : {pct:.0f}%  (Rem: {rem:.1f}m)", (0, 185, 240)),
        ]
        y = 40
        for text, col in lines:
            surf.blit(self.font_body.render(text[:40], True, col), (12, y))
            y += 23

        # Progress bar (Jet Black track, Cerulean Blue / Neon Rose fill)
        bar_rect = pygame.Rect(12, h - 22, w - 24, 10)
        pygame.draw.rect(surf, (22, 26, 30, 240), bar_rect, border_radius=5)
        fill_w = max(0, int((bar_rect.w - 2) * max(0.0, min(1.0, pct / 100.0))))
        if fill_w > 0:
            fill_col = (255, 32, 149, 245) if nav_lbl == "ARRIVED" else (0, 123, 167, 245)
            pygame.draw.rect(surf, fill_col, (bar_rect.x + 1, bar_rect.y + 1, fill_w, bar_rect.h - 2), border_radius=4)
        pygame.draw.rect(surf, (0, 123, 167, 220), bar_rect, width=1, border_radius=5)
        return surf

    def _build_right_panel(self, width: int, height: int, t: Dict[str, Any]) -> pygame.Surface:
        w, h = 265, 175
        panel_x = width - 14 - w
        panel_y_top = 14
        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(surf, (10, 10, 10, 215), (0, 0, w, h), border_radius=8)
        pygame.draw.rect(surf, (0, 123, 167, 230), (0, 0, w, h), width=1, border_radius=8)

        surf.blit(self.font_title.render("GAME CONTROLS", True, (0, 165, 225)), (12, 10))

        paused = bool(t.get("paused", False))
        nav_lbl = t.get("nav_status_label", "WAITING")
        # Row 1: START / PAUSE-RESUME
        b1 = pygame.Rect(12, 38, 116, 28)
        b2 = pygame.Rect(137, 38, 116, 28)
        if nav_lbl == "WAITING":
            b1_lbl, b1_act, b1_col, b1_bd = "START", "start_nav", (255, 32, 149, 240), (255, 32, 149, 255)
        elif paused:
            b1_lbl, b1_act, b1_col, b1_bd = "RESUME", "pause_resume", (0, 123, 167, 240), (0, 175, 235, 255)
        else:
            b1_lbl, b1_act, b1_col, b1_bd = "PAUSE", "pause_resume", (10, 10, 10, 235), (0, 123, 167, 240)
        pygame.draw.rect(surf, b1_col, b1, border_radius=5)
        pygame.draw.rect(surf, b1_bd, b1, width=1, border_radius=5)
        surf.blit(self.font_body.render(b1_lbl, True, (245, 250, 255)), (b1.x + 32, b1.y + 7))
        self.hitboxes.append((pygame.Rect(panel_x + b1.x, panel_y_top + b1.y, b1.w, b1.h), b1_act, None))

        pygame.draw.rect(surf, (10, 10, 10, 235), b2, border_radius=5)
        pygame.draw.rect(surf, (0, 123, 167, 240), b2, width=1, border_radius=5)
        surf.blit(self.font_body.render("RESET", True, (240, 246, 252)), (b2.x + 38, b2.y + 7))
        self.hitboxes.append((pygame.Rect(panel_x + b2.x, panel_y_top + b2.y, b2.w, b2.h), "reset_robot", None))

        # Row 2: CHANGE DEST | EXIT
        b3 = pygame.Rect(12, 74, 152, 28)
        b4 = pygame.Rect(172, 74, 81, 28)
        pygame.draw.rect(surf, (10, 10, 10, 235), b3, border_radius=5)
        pygame.draw.rect(surf, (0, 123, 167, 240), b3, width=1, border_radius=5)
        surf.blit(self.font_body.render("CHANGE DEST", True, (240, 246, 252)), (b3.x + 30, b3.y + 7))
        self.hitboxes.append((pygame.Rect(panel_x + b3.x, panel_y_top + b3.y, b3.w, b3.h), "change_dest", None))

        pygame.draw.rect(surf, (10, 10, 10, 235), b4, border_radius=5)
        pygame.draw.rect(surf, (255, 32, 149, 235), b4, width=1, border_radius=5)
        surf.blit(self.font_body.render("EXIT", True, (255, 32, 149)), (b4.x + 24, b4.y + 7))
        self.hitboxes.append((pygame.Rect(panel_x + b4.x, panel_y_top + b4.y, b4.w, b4.h), "exit_game", None))

        hints = [
            f"Cam: {t.get('camera_mode', 'THIRD_PERSON')} [C]",
            "Space: Pause | Esc: Exit",
            "Right-Click Floor: Custom",
        ]
        y = 112
        for hline in hints:
            surf.blit(self.font_compact.render(hline, True, (185, 200, 212)), (12, y))
            y += 18
        return surf

    def _build_dest_panel(self, width: int, height: int, t: Dict[str, Any]) -> pygame.Surface:
        w, h = 360, 365
        panel_x = width - 14 - w
        panel_y_top = height - 14 - h

        surf = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(surf, (10, 10, 10, 220), (0, 0, w, h), border_radius=8)
        pygame.draw.rect(surf, (0, 123, 167, 235), (0, 0, w, h), width=1, border_radius=8)

        nav_lbl = t.get("nav_status_label", "WAITING")
        hdr_text = "DESTINATION & MISSION CONTROL"
        if nav_lbl == "ARRIVED":
            hdr_text = "ARRIVED AT DESTINATION!"
        surf.blit(self.font_title.render(hdr_text, True, (255, 32, 149) if nav_lbl == "ARRIVED" else (0, 165, 225)), (12, 10))

        # Environment selector row: [<] EnvLabel [>]
        prev_r = pygame.Rect(12, 36, 28, 24)
        next_r = pygame.Rect(w - 40, 36, 28, 24)
        for r, lbl, act in ((prev_r, "<", "env_prev"), (next_r, ">", "env_next")):
            pygame.draw.rect(surf, (10, 10, 10, 235), r, border_radius=4)
            pygame.draw.rect(surf, (0, 123, 167, 235), r, width=1, border_radius=4)
            surf.blit(self.font_body.render(lbl, True, (235, 245, 255)), (r.x + 9, r.y + 4))
            self.hitboxes.append((pygame.Rect(panel_x + r.x, panel_y_top + r.y, r.w, r.h), act, None))
        env_lbl = str(t.get("env_label", t.get("env_key", "")))
        if env_lbl.startswith("AIRA-NAV "):
            env_lbl = env_lbl[len("AIRA-NAV "):]
        surf.blit(self.font_body.render(env_lbl[:30], True, (235, 240, 248)), (48, 40))

        # Available destinations (2-column grid, up to 10 + Smart Home 4-Room button)
        dests = list(t.get("available_destinations", []))[:10]
        sel_name = t.get("destination_name", "None")
        y0 = 70
        for idx, dname in enumerate(dests):
            col = idx % 2
            row = idx // 2
            rx = 12 + col * 170
            ry = y0 + row * 26
            rect = pygame.Rect(rx, ry, 164, 22)
            is_sel = (dname == sel_name)
            bg = (255, 32, 149, 230) if is_sel else (10, 10, 10, 230)
            bd = (255, 32, 149, 255) if is_sel else (0, 123, 167, 215)
            pygame.draw.rect(surf, bg, rect, border_radius=4)
            pygame.draw.rect(surf, bd, rect, width=1, border_radius=4)
            self._blit_fitted_button_label(surf, dname, rect, (255, 255, 255))
            self.hitboxes.append((pygame.Rect(panel_x + rect.x, panel_y_top + rect.y, rect.w, rect.h), "select_dest", dname))

        # Optional 4-Room sequential mission button for Smart Home
        rows_used = max(1, (len(dests) + 1) // 2)
        y_msg = y0 + rows_used * 26 + 6
        if t.get("env_key") == "smart_home":
            seq_r = pygame.Rect(12, y_msg, w - 24, 24)
            pygame.draw.rect(surf, (10, 10, 10, 235), seq_r, border_radius=4)
            pygame.draw.rect(surf, (0, 123, 167, 235), seq_r, width=1, border_radius=4)
            surf.blit(self.font_body.render("Smart Home 4-Room Sequence", True, (240, 248, 255)), (seq_r.x + 12, seq_r.y + 4))
            self.hitboxes.append((pygame.Rect(panel_x + seq_r.x, panel_y_top + seq_r.y, seq_r.w, seq_r.h), "select_4room", None))
            y_msg += 28

        # Status / error message
        err = t.get("selection_error", "")
        if err:
            surf.blit(self.font_body.render(err[:42], True, (255, 32, 149)), (12, y_msg))
        else:
            hint = "Click START ROBOT or Right-Click floor" if nav_lbl == "WAITING" else f"Status: {nav_lbl} | Rem: {t.get('distance_remaining', 0.0):.1f}m"
            surf.blit(self.font_body.render(hint[:42], True, (185, 220, 245)), (12, y_msg))

        # Control buttons row 1: START ROBOT | CANCEL
        btn_y1 = h - 64
        start_r = pygame.Rect(12, btn_y1, 196, 26)
        cancel_r = pygame.Rect(216, btn_y1, 132, 26)
        start_bg = (255, 32, 149, 245)
        pygame.draw.rect(surf, start_bg, start_r, border_radius=5)
        pygame.draw.rect(surf, (255, 110, 188, 245), start_r, width=1, border_radius=5)
        surf.blit(self.font_body.render("START ROBOT", True, (255, 255, 255)), (start_r.x + 48, start_r.y + 5))
        self.hitboxes.append((pygame.Rect(panel_x + start_r.x, panel_y_top + start_r.y, start_r.w, start_r.h), "start_nav", None))

        pygame.draw.rect(surf, (10, 10, 10, 235), cancel_r, border_radius=5)
        pygame.draw.rect(surf, (0, 123, 167, 235), cancel_r, width=1, border_radius=5)
        surf.blit(self.font_body.render("CANCEL", True, (235, 245, 255)), (cancel_r.x + 38, cancel_r.y + 5))
        self.hitboxes.append((pygame.Rect(panel_x + cancel_r.x, panel_y_top + cancel_r.y, cancel_r.w, cancel_r.h), "cancel_nav", None))

        # Control buttons row 2: CHANGE DESTINATION | RESET
        btn_y2 = h - 32
        chg_r = pygame.Rect(12, btn_y2, 196, 24)
        rst_r = pygame.Rect(216, btn_y2, 132, 24)
        pygame.draw.rect(surf, (10, 10, 10, 235), chg_r, border_radius=5)
        pygame.draw.rect(surf, (0, 123, 167, 235), chg_r, width=1, border_radius=5)
        surf.blit(self.font_body.render("CHANGE DESTINATION", True, (240, 248, 255)), (chg_r.x + 22, chg_r.y + 4))
        self.hitboxes.append((pygame.Rect(panel_x + chg_r.x, panel_y_top + chg_r.y, chg_r.w, chg_r.h), "change_dest", None))

        pygame.draw.rect(surf, (10, 10, 10, 235), rst_r, border_radius=5)
        pygame.draw.rect(surf, (0, 123, 167, 235), rst_r, width=1, border_radius=5)
        surf.blit(self.font_body.render("RESET ROBOT", True, (240, 248, 255)), (rst_r.x + 22, rst_r.y + 4))
        self.hitboxes.append((pygame.Rect(panel_x + rst_r.x, panel_y_top + rst_r.y, rst_r.w, rst_r.h), "reset_robot", None))
        return surf

    def _blit_fitted_button_label(
        self, surf: pygame.Surface, text: str, rect: pygame.Rect, color: tuple[int, int, int]
    ) -> None:
        """Render complete destination text inside a button using adaptive font sizing or wrapping."""
        max_w = rect.w - 10
        if self.font_body.size(text)[0] <= max_w:
            rendered = self.font_body.render(text, True, color)
            surf.blit(rendered, (rect.x + 5, rect.y + (rect.h - rendered.get_height()) // 2))
            return
        if self.font_compact.size(text)[0] <= max_w:
            rendered = self.font_compact.render(text, True, color)
            surf.blit(rendered, (rect.x + 5, rect.y + (rect.h - rendered.get_height()) // 2))
            return
        # Wrap onto 2 compact lines if still wider than button
        words = text.split()
        line1, line2 = "", ""
        for w in words:
            cand = f"{line1} {w}".strip()
            if self.font_compact.size(cand)[0] <= max_w or not line1:
                line1 = cand
            else:
                line2 = f"{line2} {w}".strip()
        r1 = self.font_compact.render(line1, True, color)
        surf.blit(r1, (rect.x + 5, rect.y + 1))
        if line2:
            r2 = self.font_compact.render(line2, True, color)
            surf.blit(r2, (rect.x + 5, rect.y + 11))

    def hit_test(self, sx: int, sy: int) -> tuple[str, Any] | None:
        for rect, action, payload in self.hitboxes:
            if rect.collidepoint(sx, sy):
                return (action, payload)
        return None

    def draw(self, width: int, height: int, telemetry: Dict[str, Any]) -> None:
        self._frame_counter += 1
        hud_key = (
            telemetry.get("env_key"),
            telemetry.get("nav_status_label"),
            telemetry.get("destination_name"),
            telemetry.get("current_room"),
            telemetry.get("selection_error"),
            telemetry.get("paused"),
            telemetry.get("sim_speed"),
        )
        # Rebuild immediately on mission-state transitions; otherwise throttle to every 3 frames
        if self.tex_left is None or hud_key != self._last_hud_key or self._frame_counter % 3 == 0:
            self._last_hud_key = hud_key
            self.hitboxes = []
            self.tex_left = self._surface_to_texture(self._build_left_panel(telemetry), self.tex_left)
            self.tex_right = self._surface_to_texture(self._build_right_panel(width, height, telemetry), self.tex_right)
            self.tex_dest = self._surface_to_texture(self._build_dest_panel(width, height, telemetry), self.tex_dest)

        glDisable(GL_LIGHTING)
        glDisable(GL_DEPTH_TEST)
        glEnable(GL_BLEND)
        glBlendFunc(GL_SRC_ALPHA, GL_ONE_MINUS_SRC_ALPHA)
        glEnable(GL_TEXTURE_2D)

        glMatrixMode(GL_PROJECTION)
        glPushMatrix()
        glLoadIdentity()
        glOrtho(0, width, 0, height, -1, 1)

        glMatrixMode(GL_MODELVIEW)
        glPushMatrix()
        glLoadIdentity()

        glColor4f(1.0, 1.0, 1.0, 1.0)
        # Top-left minimal game HUD card
        self._draw_quad(self.tex_left, 14, height - 14 - 188, 340, 188)
        # Top-right controls card
        self._draw_quad(self.tex_right, width - 14 - 265, height - 14 - 175, 265, 175)
        # Bottom-right destination & mission control panel
        if self.tex_dest is not None:
            self._draw_quad(self.tex_dest, width - 14 - 360, 14, 360, 365)

        glPopMatrix()
        glMatrixMode(GL_PROJECTION)
        glPopMatrix()
        glMatrixMode(GL_MODELVIEW)

        glDisable(GL_TEXTURE_2D)
        glDisable(GL_BLEND)
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)

    @staticmethod
    def _draw_quad(tex_id: int, x: float, y: float, w: float, h: float) -> None:
        glBindTexture(GL_TEXTURE_2D, tex_id)
        glBegin(GL_QUADS)
        glTexCoord2f(0.0, 0.0); glVertex2f(x, y)
        glTexCoord2f(1.0, 0.0); glVertex2f(x + w, y)
        glTexCoord2f(1.0, 1.0); glVertex2f(x + w, y + h)
        glTexCoord2f(0.0, 1.0); glVertex2f(x, y + h)
        glEnd()
