"""
AIRA-NAV Main Entry Point.

Supports interactive PyOpenGL 3D simulation, automated demo/screenshot
verification, and environment/destination/mode selection.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, Callable

import pygame

import config
from ai.dqn_agent import DuelingDoubleDQNAgent
from ai.model_manager import ModelManager
from environments.base_env import EnvironmentSpec
from environments.hospital import build_hospital
from simulation.hud_3d import Hud3D
from simulation.viewer_2d import Viewer2D
from simulation.viewer_3d import Viewer3D
from simulation.world import SimulationWorld


def get_environment_builders(
    maze_difficulty: str = "EXTREME", maze_seed: int = 42
) -> Dict[str, Callable[[], EnvironmentSpec]]:
    builders: Dict[str, Callable[[], EnvironmentSpec]] = {"hospital": build_hospital}
    optional = [
        ("college", "environments.college", "build_college"),
        ("classroom", "environments.classroom", "build_classroom"),
        ("office", "environments.office", "build_office"),
        ("supermarket", "environments.supermarket", "build_supermarket"),
        ("warehouse", "environments.warehouse", "build_warehouse"),
        ("smart_home", "environments.smart_home", "build_smart_home"),
    ]
    for key, mod_name, fn_name in optional:
        try:
            mod = __import__(mod_name, fromlist=[fn_name])
            builders[key] = getattr(mod, fn_name)
        except ImportError:
            pass
    try:
        from environments.extreme_maze import build_extreme_maze
        builders["extreme_maze"] = lambda: build_extreme_maze(difficulty=maze_difficulty, seed=maze_seed)
    except ImportError:
        pass
    return builders


def run_3d_simulation(
    env_name: str = "hospital",
    dest_name: str | None = None,
    nav_mode: str = "OPTIMIZED_HYBRID",
    survival: str = "NORMAL",
    checkpoint: str | None = None,
    demo_frames: int = 0,
    screenshot_path: str | None = None,
    maze_difficulty: str = "EXTREME",
    maze_seed: int = 42,
    view_2d: bool = False,
    select_dest: bool = False,
) -> None:
    builders = get_environment_builders(maze_difficulty=maze_difficulty, maze_seed=maze_seed)
    if env_name not in builders:
        raise ValueError(f"Unknown environment '{env_name}'. Available: {list(builders.keys())}")

    env_keys = list(builders.keys())
    env_idx = env_keys.index(env_name)
    env = builders[env_name]()
    agent = DuelingDoubleDQNAgent()
    if checkpoint:
        mm = ModelManager()
        ckpt_path = Path(checkpoint)
        if not ckpt_path.exists():
            ckpt_path = config.CHECKPOINTS_DIR / ckpt_path.name
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Requested checkpoint not found: {checkpoint}")
        meta = mm.load_checkpoint(agent, ckpt_path.name)
        print(f"Loaded DQN checkpoint: {ckpt_path.name} (episode={meta.get('episode', '?')})")

    world = SimulationWorld(env=env, agent=agent, nav_mode=nav_mode, survival_difficulty=survival, seed=maze_seed)
    dest_names = list(env.named_destinations.keys())
    dest_idx = 0
    auto_confirm = (not select_dest) and (dest_name is not None or demo_frames > 0 or env_name == "extreme_maze")
    if dest_name and isinstance(dest_name, list):
        world.set_multi_waypoint_destination(dest_name, confirm=auto_confirm)
    elif dest_name and dest_name in env.named_destinations:
        world.set_destination(dest_name, confirm=auto_confirm)
        dest_idx = dest_names.index(dest_name)
    elif dest_names:
        world.set_destination(dest_names[0], confirm=auto_confirm)

    if view_2d:
        viewer_2d = Viewer2D()
        paused = False
        sim_speed = 1.0
        running = True
        frame = 0
        dt = 1.0 / 60.0
        try:
            while running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                        running = False
                    elif event.type == pygame.KEYDOWN:
                        if event.key == pygame.K_SPACE:
                            paused = not paused
                        elif event.key == pygame.K_RIGHTBRACKET:
                            sim_speed = min(4.0, sim_speed * 1.5)
                        elif event.key == pygame.K_LEFTBRACKET:
                            sim_speed = max(0.25, sim_speed / 1.5)
                if not paused:
                    world.step(dt * sim_speed, train_dqn=False, eval_mode=True)
                dt = max(0.008, min(0.05, viewer_2d.render(world, paused=paused, sim_speed=sim_speed)))
                frame += 1
                if demo_frames > 0 and frame >= demo_frames:
                    running = False
        finally:
            viewer_2d.close()
        return

    viewer = Viewer3D()
    hud = Hud3D()
    surv_levels = ["NORMAL", "HARD", "EXTREME", "NIGHTMARE"]
    surv_idx = surv_levels.index(survival) if survival in surv_levels else 0

    running = True
    paused = False
    sim_speed = 1.0
    frame = 0
    dt = 1.0 / 60.0

    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_ESCAPE:
                        running = False
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                    elif event.key in (pygame.K_0, pygame.K_BACKSPACE):
                        viewer.reset_camera()
                    elif event.key in (pygame.K_RIGHTBRACKET, pygame.K_EQUALS):
                        sim_speed = min(4.0, sim_speed * 1.5)
                    elif event.key in (pygame.K_LEFTBRACKET, pygame.K_MINUS):
                        sim_speed = max(0.25, sim_speed / 1.5)
                    elif event.key == pygame.K_c:
                        viewer.cycle_camera_mode()
                    elif event.key == pygame.K_m:
                        idx = (world.NAV_MODES.index(world.nav_mode) + 1) % len(world.NAV_MODES)
                        world.nav_mode = world.NAV_MODES[idx]
                    elif event.key == pygame.K_n and dest_names:
                        dest_idx = (dest_idx + 1) % len(dest_names)
                        world.change_destination(dest_names[dest_idx], confirm=(not select_dest and world.mission.confirmed))
                    elif event.key == pygame.K_RETURN:
                        world.start_navigation()
                    elif event.key == pygame.K_x:
                        world.cancel_navigation()
                    elif event.key == pygame.K_r:
                        world.set_random_destination(confirm=True)
                    elif event.key == pygame.K_v:
                        surv_idx = (surv_idx + 1) % len(surv_levels)
                        world.reset(survival_difficulty=surv_levels[surv_idx])
                        if dest_names:
                            world.set_destination(dest_names[dest_idx], confirm=(not select_dest))
                    elif event.key == pygame.K_p:
                        out = viewer.capture_screenshot(config.RESULTS_DIR / f"screenshot_{env.key}_{frame}.png")
                        print(f"Saved screenshot: {out}")
                elif event.type == pygame.MOUSEBUTTONDOWN:
                    if event.button == 1:
                        hit = hud.hit_test(*event.pos)
                        if hit is not None:
                            act, payload = hit
                            if act in ("env_prev", "env_next"):
                                env_idx = (env_idx + (-1 if act == "env_prev" else 1)) % len(env_keys)
                                env = builders[env_keys[env_idx]]()
                                viewer.renderer.invalidate_static_cache()
                                world = SimulationWorld(env=env, agent=agent, nav_mode=world.nav_mode, survival_difficulty=surv_levels[surv_idx], seed=maze_seed)
                                dest_names = list(env.named_destinations.keys())
                                dest_idx = 0
                                if dest_names:
                                    world.set_destination(dest_names[0], confirm=False)
                            elif act == "select_dest" and payload:
                                world.change_destination(payload, confirm=False)
                            elif act == "select_4room":
                                world.change_destination(["Living Room", "Kitchen", "Bedroom", "Home Study"], confirm=False)
                            elif act == "start_nav":
                                world.start_navigation()
                            elif act == "cancel_nav":
                                world.cancel_navigation()
                            elif act == "change_dest" and dest_names:
                                dest_idx = (dest_idx + 1) % len(dest_names)
                                world.change_destination(dest_names[dest_idx], confirm=False)
                            elif act == "reset_robot":
                                world.reset_robot()
                            elif act == "pause_resume":
                                paused = not paused
                            elif act == "exit_game":
                                running = False
                            continue
                        if pygame.key.get_mods() & pygame.KMOD_SHIFT:
                            pt = viewer.screen_to_floor_xz(*event.pos, world.robot)
                            if pt is not None:
                                world.change_destination(pt, confirm=False)
                            continue
                    elif event.button == 3:
                        pt = viewer.screen_to_floor_xz(*event.pos, world.robot)
                        if pt is not None:
                            world.change_destination(pt, confirm=False)
                        continue
                viewer.handle_event(event)

            if not paused:
                world.step(dt * sim_speed, train_dqn=False, eval_mode=True)
            cam_pos, cam_target = viewer.get_camera_vectors(world.robot)
            lidar = world.last_reading.lidar if world.last_reading else None

            curr_loc = world.env.identify_location(world.robot.x, world.robot.z)
            viewer.renderer.render_scene(
                env_key=world.env.key,
                bounds=world.env.bounds,
                floor_tex=world.env.floor_texture,
                obstacles=world.obstacles,
                robot=world.robot,
                humans=world.humans,
                lidar_angles=lidar.angles if lidar else None,
                lidar_distances=lidar.distances if lidar else None,
                planned_path=world.planned_path,
                goal=world.mission.active_destination or world.mission.preview_destination,
                cam_pos=cam_pos,
                cam_target=cam_target,
                sim_time=world.sim_time,
                predictions=world.last_advisory.predictions if world.last_advisory else None,
                start_pos=(world.env.start_pose[0], world.env.start_pose[1]),
                original_path=world.original_planned_path,
                replan_count=world.planner.replan_count,
                locations=world.env.locations.values(),
                current_location_name=curr_loc.name if curr_loc else "",
                selected_destination_name=world.mission.active_destination_name,
            )

            fps = viewer.clock.get_fps() or (1.0 / max(1e-3, dt))
            telemetry = world.get_telemetry(fps=fps, camera_mode=viewer.camera_mode)
            telemetry["paused"] = paused
            telemetry["sim_speed"] = sim_speed
            hud.draw(viewer.width, viewer.height, telemetry)

            if screenshot_path and frame == max(1, demo_frames - 1):
                out = viewer.capture_screenshot(screenshot_path)
                print(f"Captured screenshot: {out}")

            dt = max(0.008, min(0.05, viewer.swap_buffers()))
            frame += 1
            if demo_frames > 0 and frame >= demo_frames:
                running = False
    finally:
        tel = world.get_telemetry(fps=viewer.clock.get_fps(), camera_mode=viewer.camera_mode)
        print(
            f"Summary | Env={tel['env_key']} | Pose=({tel['x']:.2f},{tel['z']:.2f}) | "
            f"Progress={tel['progress_pct']:.1f}% | FPS={tel['fps']:.1f} | "
            f"LiDAR={tel['lidar_status']} | Collisions={tel['collisions']}"
        )
        viewer.close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="AIRA-NAV 3D Autonomous Robotics Simulation")
    p.add_argument("--env", default="hospital", help="Environment name")
    p.add_argument("--dest", default=None, help="Named destination")
    p.add_argument("--mode", default="PHASE18_RECOVERY", choices=["PHASE18_RECOVERY", "PHASE21_RISK_GATED", "PHASE20_SAFE_PROGRESS", "PHASE19_SAFE", "PHASE15_SPATIAL", "PHASE17_OPTIMIZED", "PHASE16_MULTIROOM", "PHASE14_ADAPTIVE", "PHASE13_HYBRID", "OPTIMIZED_HYBRID", "LIVE_SURVIVAL", "IMPROVED_HYBRID", "HYBRID", "DQN", "ASTAR", "EXPLORE"])
    p.add_argument("--explore", action="store_true", help="Launch autonomous frontier exploration mode")
    p.add_argument("--survival", default="NORMAL", choices=["NORMAL", "HARD", "EXTREME", "NIGHTMARE"])
    p.add_argument("--live-challenge", default=None, choices=["hospital", "college", "classroom", "office", "supermarket", "warehouse", "smart_home", "hospital_emergency", "college_campus", "classroom_live", "warehouse_live"], help="Launch Live Survival Challenge on any of the 7 levels")
    p.add_argument("--difficulty", default="EXTREME", choices=["EASY", "MEDIUM", "HARD", "EXTREME"])
    p.add_argument("--seed", type=int, default=42, help="Procedural maze / world seed")
    p.add_argument("--challenge", action="store_true", help="Launch AIRA-NAV EXTREME AUTONOMOUS CHALLENGE")
    p.add_argument("--view-2d", action="store_true", help="Use 2D Pygame fallback viewer")
    p.add_argument("--select-dest", action="store_true", help="Start in User-Selected Destination Mode (wait for START NAVIGATION)")
    p.add_argument("--checkpoint", default=None, help="Optional checkpoint filename in checkpoints/")
    p.add_argument("--demo-frames", type=int, default=0, help="Run N frames then exit (0 = interactive)")
    p.add_argument("--screenshot", default=None, help="Save screenshot on final demo frame")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    env_name = "extreme_maze" if args.challenge else args.env
    dest_name = args.dest
    nav_mode = "EXPLORE" if args.explore else args.mode
    surv = "EXTREME" if args.challenge else args.survival
    if args.live_challenge:
        from simulation.live_survival import LIVE_CHALLENGES
        ch = LIVE_CHALLENGES[args.live_challenge]
        env_name = ch["env"]
        dest_name = dest_name or ch["destination"]
        nav_mode = "LIVE_SURVIVAL"
        if surv == "NORMAL":
            surv = "HARD"
    run_3d_simulation(
        env_name=env_name,
        dest_name=dest_name,
        nav_mode=nav_mode,
        survival=surv,
        checkpoint=args.checkpoint,
        demo_frames=args.demo_frames,
        screenshot_path=args.screenshot,
        maze_difficulty=args.difficulty,
        maze_seed=args.seed,
        view_2d=args.view_2d,
        select_dest=args.select_dest,
    )
    sys.exit(0)
