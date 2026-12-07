"""
Central Simulation World for AIRA-NAV.

Integrates:
- EnvironmentSpec (static & dynamic obstacles, bounds, destinations)
- Differential-drive Robot
- 360-degree LiDAR + SensorSuite
- HumanAgents + LiveSurvivalController
- DuelingDoubleDQNAgent
- A* / Dijkstra PathPlanner
- Hybrid Confidence-Aware Controller (DQN primary + Planner fallback on low confidence)
- PredictiveAvoidance (TTC & evasive steering)
- Autonomous RecoveryController
- MissionPlanner & real-time performance telemetry
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import config
from ai.dqn_agent import DuelingDoubleDQNAgent, build_state_vector
from ai.reward_system import compute_reward
from environments.base_env import EnvironmentSpec
from simulation.adaptive_controller import AdaptiveSafetyProgressController
from simulation.collision import check_and_resolve_robot_collision
from simulation.doorway_intelligence import DoorwayAssessment, DoorwayIntelligence
from simulation.human_agents import HumanAgent
from simulation.live_survival import LiveSurvivalController
from simulation.mission_planner import MissionPlanner
from simulation.obstacles import Obstacle
from simulation.path_planning import PathPlanner
from simulation.predictive_avoidance import AvoidanceAdvisory, PredictiveAvoidance
from simulation.recovery_controller import RecoveryController
from simulation.robot import Robot
from simulation.sensors import SensorReading, SensorSuite
from simulation.spatial_intelligence import SpatialIntelligence, SpatialState
from simulation.safety_shield import PredictiveSafetyShield, ShieldDecision
from simulation.safe_progression import IntelligentSafeProgressionController, ProgressionDecision
from simulation.risk_gated_recovery import RiskGatedRecoveryController


class SimulationWorld:
    """Complete autonomous robotics simulation loop & state coordinator."""

    NAV_MODES = ("PHASE21_RISK_GATED", "PHASE20_SAFE_PROGRESS", "PHASE19_SAFE", "PHASE18_RECOVERY", "PHASE17_OPTIMIZED", "PHASE15_SPATIAL", "PHASE16_MULTIROOM", "PHASE14_ADAPTIVE", "PHASE13_HYBRID", "OPTIMIZED_HYBRID", "LIVE_SURVIVAL", "IMPROVED_HYBRID", "HYBRID", "DQN", "ASTAR", "EXPLORE")

    def __init__(
        self,
        env: EnvironmentSpec,
        agent: Optional[DuelingDoubleDQNAgent] = None,
        nav_mode: str = "PHASE18_RECOVERY",
        survival_difficulty: str = "NORMAL",
        seed: int = 42,
    ) -> None:
        self.env = env
        self.agent = agent if agent is not None else DuelingDoubleDQNAgent()
        self.nav_mode = nav_mode if nav_mode in self.NAV_MODES else "HYBRID"
        self.seed = seed

        self.robot = Robot(*env.start_pose)
        self.sensors = SensorSuite()
        self.planner = PathPlanner(env.bounds)
        self.recovery = RecoveryController()
        self.predictive = PredictiveAvoidance()
        self.adaptive = AdaptiveSafetyProgressController()
        self.spatial = SpatialIntelligence(env.bounds)
        self.doorway = DoorwayIntelligence()
        self.safety_shield = PredictiveSafetyShield()
        self.safe_progression = IntelligentSafeProgressionController()
        self.risk_recovery = RiskGatedRecoveryController()
        self.enable_phase20_recovery: bool = True
        self.survival = LiveSurvivalController()
        self.mission = MissionPlanner(env)

        self.obstacles: List[Obstacle] = []
        self.humans: List[HumanAgent] = []
        self.original_planned_path: List[Tuple[float, float]] = []
        self.planned_path: List[Tuple[float, float]] = []
        self.last_reading: Optional[SensorReading] = None
        self.last_advisory: Optional[AvoidanceAdvisory] = None
        self.last_spatial: Optional[SpatialState] = None
        self.last_doorway: Optional[DoorwayAssessment] = None
        self.last_shield: Optional[ShieldDecision] = None
        self.last_progression: Optional[ProgressionDecision] = None
        self.safety_events: List[Dict[str, Any]] = []
        self._last_near_miss_time: float = -10.0
        self._human_clear_sum: float = 0.0
        self._human_clear_steps: int = 0
        self.nav_strategy: str = "CRUISE"
        self.replan_reason: str = "INITIAL"
        self._shield_active: bool = False
        self._last_path_dev: float = 0.0

        self.sim_time = 0.0
        self.step_count = 0
        self.collisions = 0
        self.collision_events = 0
        self.human_collisions = 0
        self._last_collision_time = -10.0
        self.near_misses = 0
        self.unnecessary_stops = 0
        self._safety_dist_sum = 0.0
        self.dqn_steps = 0
        self.planner_interventions = 0
        self._ctrl_counts = {"dqn": 0, "planner": 0, "predictive": 0, "recovery": 0, "ebrake": 0}
        self._ctrl_counts = {"dqn": 0, "planner": 0, "predictive": 0, "recovery": 0, "ebrake": 0}
        self.last_action_idx = 6
        self.last_confidence = 0.0
        self.last_controller_source = "HOLD"
        self.initial_goal_dist = 1.0
        self.prev_goal_dist = 1.0
        self.last_state: Optional[np.ndarray] = None
        self._replan_timer = 0.0
        self._last_replan_time = -10.0
        self._waypoint_idx = 0
        self._planner_hold_steps = 0
        self._yield_wait_steps = 0
        self._explore_frontier_steps = 0

        self.reset(survival_difficulty=survival_difficulty, seed=seed)

    def reset(
        self,
        env: Optional[EnvironmentSpec] = None,
        survival_difficulty: str = "NORMAL",
        seed: Optional[int] = None,
    ) -> None:
        if env is not None:
            self.env = env
            self.planner = PathPlanner(env.bounds)
            self.mission = MissionPlanner(env)
            self.spatial.reset(env.bounds)
        else:
            self.spatial.reset()
        if seed is not None:
            self.seed = seed

        self.robot.reset(*self.env.start_pose)
        self.recovery.reset()
        self.predictive.reset()
        self.adaptive.reset()
        self.doorway.reset()
        self.safe_progression.reset()
        self.risk_recovery.reset()
        self.last_shield = None
        self.last_progression = None
        self.safety_events.clear()
        self._last_near_miss_time = -10.0
        self._human_clear_sum = 0.0
        self._human_clear_steps = 0
        self.survival.configure(survival_difficulty, enabled=(survival_difficulty != "NORMAL"), seed=self.seed)
        self.obstacles, self.humans = self.survival.spawn_dynamic_elements(self.env, seed=self.seed)
        self.planner.build_occupancy_grid(self.obstacles, include_dynamic=True)
        self.planner.replan_count = 0

        self.original_planned_path = []
        self.planned_path = []
        self.sim_time = 0.0
        self.step_count = 0
        self.collisions = 0
        self.collision_events = 0
        self.human_collisions = 0
        self._last_collision_time = -10.0
        self.near_misses = 0
        self.unnecessary_stops = 0
        self._safety_dist_sum = 0.0
        self.dqn_steps = 0
        self.planner_interventions = 0
        self._ctrl_counts = {"dqn": 0, "planner": 0, "predictive": 0, "recovery": 0, "ebrake": 0}
        self._ctrl_counts = {"dqn": 0, "planner": 0, "predictive": 0, "recovery": 0, "ebrake": 0}
        self.last_action_idx = 6
        self.last_confidence = 0.0
        self.last_controller_source = "HOLD"
        self.last_state = None
        self._replan_timer = 0.0
        self._last_replan_time = -10.0
        self._waypoint_idx = 0
        self._planner_hold_steps = 0
        self._yield_wait_steps = 0
        self._explore_frontier_steps = 0
        self.selection_error = ""

        self.last_reading = self.sensors.read(self.robot, self.obstacles, self.humans, self.env.bounds)
        self.last_advisory = self.predictive.evaluate(self.robot, self.humans)
        self.last_spatial = self.spatial.analyze(self.robot, self.last_reading.lidar, update_map=True)
        self.nav_strategy = "CRUISE"

    def set_destination(self, name: str, confirm: bool = True) -> bool:
        self.original_planned_path = []
        ok = self.mission.set_named_destination(name, (self.robot.x, self.robot.z), confirm=confirm)
        if ok and self.mission.preview_destination is not None:
            dest = self.mission.preview_destination
            self.selection_error = ""
            self.initial_goal_dist = max(0.5, math.hypot(dest[0] - self.robot.x, dest[1] - self.robot.z))
            self.prev_goal_dist = self.initial_goal_dist
            self._replan_path()
        elif not ok:
            self.selection_error = f"Destination '{name}' is unreachable"
        return ok

    def select_custom_destination(self, x: float, z: float, label: str = "Custom Point", confirm: bool = False) -> bool:
        min_x, max_x, min_z, max_z = self.env.bounds
        if not (min_x + 0.35 <= x <= max_x - 0.35 and min_z + 0.35 <= z <= max_z - 0.35):
            self.selection_error = "Invalid click: outside navigable bounds"
            return False
        ok = self.mission.set_manual_destination(x, z, (self.robot.x, self.robot.z), label=label, confirm=confirm)
        if not ok:
            self.selection_error = "Invalid target: blocked or unreachable"
            return False
        self.selection_error = ""
        self.original_planned_path = []
        dest = self.mission.preview_destination
        if dest is not None:
            self.initial_goal_dist = max(0.5, math.hypot(dest[0] - self.robot.x, dest[1] - self.robot.z))
            self.prev_goal_dist = self.initial_goal_dist
            self._replan_path()
        return True

    def start_navigation(self) -> bool:
        if self.mission.preview_destination is None:
            self.selection_error = "Select a destination before starting"
            return False
        self.mission.mission_status = "PLANNING"
        ok = self.mission.confirm_navigation((self.robot.x, self.robot.z))
        if not ok:
            self.mission.mission_status = "AWAITING_DESTINATION"
            self.selection_error = "Selected destination is unreachable"
            return False
        self.selection_error = ""
        dest = self.mission.active_destination
        if dest is not None:
            self.initial_goal_dist = max(0.5, math.hypot(dest[0] - self.robot.x, dest[1] - self.robot.z))
            self.prev_goal_dist = self.initial_goal_dist
        self._replan_path()
        return True

    def cancel_navigation(self) -> None:
        self.robot.emergency_brake()
        self.mission.cancel_navigation()
        self.last_controller_source = "HOLD"
        self.selection_error = ""

    def change_destination(self, target: Any, confirm: bool = False) -> bool:
        self.robot.emergency_brake()
        self.last_controller_source = "HOLD"
        if isinstance(target, str):
            return self.set_destination(target, confirm=confirm)
        if isinstance(target, list):
            return self.set_multi_waypoint_destination(target, confirm=confirm)
        if isinstance(target, (tuple, list)) and len(target) == 2:
            return self.select_custom_destination(float(target[0]), float(target[1]), confirm=confirm)
        return False

    def reset_robot(self) -> None:
        saved_wps = list(self.mission.waypoints)
        self.reset(survival_difficulty=self.survival.difficulty, seed=self.seed)
        if saved_wps:
            self.mission.waypoints = saved_wps
            self.mission.current_idx = 0
            self.mission.confirmed = False
            self.mission.mission_status = "AWAITING_DESTINATION"
            self._replan_path()

    def set_multi_waypoint_destination(self, names: List[str], confirm: bool = True) -> bool:
        self.original_planned_path = []
        ok = self.mission.set_multi_waypoint_mission(names, (self.robot.x, self.robot.z), confirm=confirm)
        if ok and self.mission.preview_destination is not None:
            dest = self.mission.preview_destination
            self.selection_error = ""
            self.initial_goal_dist = max(0.5, math.hypot(dest[0] - self.robot.x, dest[1] - self.robot.z))
            self.prev_goal_dist = self.initial_goal_dist
            self._replan_path()
        return ok

    def set_random_destination(self, seed: Optional[int] = None, confirm: bool = True) -> str:
        self.original_planned_path = []
        name = self.mission.set_random_destination((self.robot.x, self.robot.z), seed=seed, confirm=confirm)
        if self.mission.preview_destination is not None:
            dest = self.mission.preview_destination
            self.selection_error = ""
            self.initial_goal_dist = max(0.5, math.hypot(dest[0] - self.robot.x, dest[1] - self.robot.z))
            self.prev_goal_dist = self.initial_goal_dist
            self._replan_path()
        return name

    def _replan_path(self) -> None:
        dest = self.mission.active_destination or self.mission.preview_destination
        if dest is None:
            self.planned_path = []
            self._waypoint_idx = 0
            return
        dead_cells = {
            self.planner.world_to_cell(c[0] * self.recovery.cell_size, c[1] * self.recovery.cell_size)
            for c in self.recovery.dead_end_cells
        }
        risk_pts: List[Tuple[float, float, float]] = []
        if self.nav_mode in ("PHASE13_HYBRID", "PHASE14_ADAPTIVE", "PHASE15_SPATIAL", "PHASE16_MULTIROOM", "PHASE17_OPTIMIZED") and self.last_advisory is not None:
            weight = 0.9 if self.nav_mode in ("PHASE14_ADAPTIVE", "PHASE15_SPATIAL", "PHASE16_MULTIROOM", "PHASE17_OPTIMIZED") else 2.2
            for pred in self.last_advisory.predictions:
                if pred.get("risk", 0.0) > 0.25:
                    for px, pz in pred.get("future_positions", [])[:3]:
                        risk_pts.append((px, pz, weight * pred["risk"]))

        self.planner.build_occupancy_grid(self.obstacles, include_dynamic=True)
        path = self.planner.plan(
            (self.robot.x, self.robot.z), dest, algorithm="astar", dead_end_cells=dead_cells, risk_points=risk_pts
        )
        # Fallback to static-only grid if a dynamic obstacle temporarily blocks the sole narrow corridor
        if not path:
            self.planner.build_occupancy_grid(self.obstacles, include_dynamic=False)
            path = self.planner.plan(
                (self.robot.x, self.robot.z), dest, algorithm="astar", dead_end_cells=dead_cells, risk_points=risk_pts
            )
        self.planned_path = path
        self._waypoint_idx = 1 if len(path) > 1 else 0
        if not self.original_planned_path and self.planned_path:
            self.original_planned_path = list(self.planned_path)
        self.planner.replan_count += 1
        self._last_replan_time = self.sim_time

    def _should_replan(self) -> bool:
        if self.sim_time - self._last_replan_time < 2.5:
            return False
        if not self.planned_path:
            return True
        if self._waypoint_idx < len(self.planned_path):
            wx, wz = self.planned_path[self._waypoint_idx]
            if math.hypot(wx - self.robot.x, wz - self.robot.z) > 3.8:
                return True
        # Only replan on static/unexpected blockages; transient moving carts/humans are handled by predictive avoidance
        return self.planner.is_path_blocked(
            self.planned_path[self._waypoint_idx :], (self.robot.x, self.robot.z), lookahead_dist=4.0
        )

    def _follow_path_command(self, speed_scale: float, steering_bias: float, corner_safe: bool = True) -> Tuple[float, float, int]:
        """Convert the next A* waypoint into corner-safe differential-drive (v, w, approx_action)."""
        if not self.planned_path:
            dest = self.mission.active_destination
            if dest is None:
                return (0.0, 0.0, 6)
            target = dest
        else:
            while self._waypoint_idx < len(self.planned_path) - 1:
                wx, wz = self.planned_path[self._waypoint_idx]
                if math.hypot(wx - self.robot.x, wz - self.robot.z) <= 0.65:
                    self._waypoint_idx += 1
                else:
                    break
            target = self.planned_path[min(self._waypoint_idx, len(self.planned_path) - 1)]

        dx = target[0] - self.robot.x
        dz = target[1] - self.robot.z
        desired_yaw = math.atan2(dz, dx)
        err = (desired_yaw - self.robot.yaw + math.pi) % (2.0 * math.pi) - math.pi

        w = max(-config.ROBOT_MAX_ANGULAR_VEL, min(config.ROBOT_MAX_ANGULAR_VEL, 2.3 * err + steering_bias))
        if corner_safe:
            # Smoothly reduce forward speed during sharp corner turns to avoid clipping walls
            align = max(0.0, math.cos(err)) ** 1.6
            if abs(err) > 0.75:
                v = 0.10 * speed_scale
                act = 3 if err < 0 else 4
            else:
                v = config.ROBOT_MAX_LINEAR_VEL * speed_scale * max(0.18, align)
                act = 1 if err < -0.25 else (2 if err > 0.25 else 0)
        else:
            if abs(err) > 0.85:
                v = 0.25 * speed_scale
                act = 3 if err < 0 else 4
            else:
                v = config.ROBOT_MAX_LINEAR_VEL * speed_scale * max(0.35, math.cos(err))
                act = 1 if err < -0.25 else (2 if err > 0.25 else 0)
        return (v, w, act)

    @staticmethod
    def _apply_lidar_safety_shield(v: float, w: float, lidar: Any, robot_speed: float = 0.0, best_gap_angle: float = 0.0) -> Tuple[float, float]:
        """Physics-aware LiDAR emergency braking (stopping distance) & corner-clearance repulsion."""
        d_stop = (robot_speed * robot_speed) / (2.0 * config.ROBOT_EMERGENCY_DECEL) + 0.12
        stop_thresh = max(0.46, config.ROBOT_RADIUS + d_stop)

        # Only brake forward motion when FRONT path is obstructed (do not freeze when side walls are close in narrow corridors)
        if lidar.front_min < stop_thresh and v > 0.0:
            v = 0.0
            turn_dir = best_gap_angle if abs(best_gap_angle) > 0.1 else lidar.free_space_angle
            turn = 1.85 if turn_dir >= 0.0 else -1.85
            w = max(-config.ROBOT_MAX_ANGULAR_VEL, min(config.ROBOT_MAX_ANGULAR_VEL, w + turn))
        elif lidar.front_min < 0.80 and v > 0.0:
            scale = (lidar.front_min - 0.44) / (0.80 - 0.44)
            v *= max(0.22, min(1.0, scale))

        # Gentle lateral wall/desk repulsion in narrow corridors & classrooms
        lat_bias = 0.0
        if lidar.left_min < 0.58:
            lat_bias += (0.58 - lidar.left_min) * 2.4
        if lidar.right_min < 0.58:
            lat_bias -= (0.58 - lidar.right_min) * 2.4
        w = max(-config.ROBOT_MAX_ANGULAR_VEL, min(config.ROBOT_MAX_ANGULAR_VEL, w + lat_bias))
        return (v, w)

    def step(self, dt: float, train_dqn: bool = False, eval_mode: bool = True) -> Dict[str, Any]:
        """Advance the entire world by dt seconds."""
        dt = min(0.08, max(0.001, dt))
        self.sim_time += dt
        self.step_count += 1

        # 1. Update dynamic obstacles and human agents
        rpos = (self.robot.x, self.robot.z)
        for obs in self.obstacles:
            obs.update_dynamic(dt, self.env.bounds, robot_pos=rpos)
        for h in self.humans:
            h.update(dt, self.obstacles, self.humans, self.robot, self.env.bounds)

        goal = self.mission.active_destination
        layout_changed = self.survival.update(dt, self.env, self.obstacles, self.robot, goal)
        if layout_changed and goal is not None:
            self._replan_path()

        # 2. Sensors, Spatial Understanding & LiDAR-based Predictive Avoidance
        reading = self.sensors.read(self.robot, self.obstacles, self.humans, self.env.bounds)
        spatial_state = self.spatial.analyze(self.robot, reading.lidar, update_map=True)
        self.last_spatial = spatial_state
        in_narrow = spatial_state.classification in ("NARROW_CORRIDOR", "DOORWAY_APPROACH", "BLOCKED_PASSAGE")
        if self.nav_mode in ("LIVE_SURVIVAL", "PHASE13_HYBRID", "PHASE14_ADAPTIVE", "PHASE15_SPATIAL", "PHASE16_MULTIROOM", "PHASE17_OPTIMIZED", "PHASE18_RECOVERY", "PHASE19_SAFE", "PHASE20_SAFE_PROGRESS", "PHASE21_RISK_GATED", "EXPLORE"):
            advisory = self.predictive.evaluate_from_lidar(
                self.robot, reading.lidar.angles, reading.lidar.distances, reading.lidar.hit_types, dt, in_narrow=in_narrow
            )
            # Ground-truth predictions kept only for 3D visualization overlay
            self._vis_predictions = advisory.predictions or self.predictive.evaluate(self.robot, self.humans, self.obstacles).predictions
        else:
            advisory = self.predictive.evaluate(self.robot, self.humans, self.obstacles)
            self._vis_predictions = advisory.predictions
        if advisory.detected_people_count > 0:
            self._human_clear_sum += float(advisory.min_separation)
            self._human_clear_steps += 1
        self.last_doorway = self.doorway.assess(reading.lidar, spatial_state, advisory)
        self.last_reading = reading
        self.last_advisory = advisory
        self._safety_dist_sum += reading.lidar.min_distance

        # Exploration Mode: automatically pick reachable unexplored frontier targets with failure memory & timeout
        if self.nav_mode == "EXPLORE":
            if goal is not None and self.mission.mission_status == "NAVIGATING":
                self._explore_frontier_steps += 1
                if self._explore_frontier_steps >= 45 or self.recovery.active:
                    self.spatial.occ_map.mark_failed_frontier(goal[0], goal[1])
                    self.mission.mission_status = "AWAITING_DESTINATION"
                    goal = None
                    self._explore_frontier_steps = 0
            if goal is None or self.mission.mission_status != "NAVIGATING":
                for _ in range(16):
                    ft = self.spatial.occ_map.select_frontier_target(self.robot)
                    if ft is None:
                        break
                    ok = self.mission.set_manual_destination(ft[0], ft[1], (self.robot.x, self.robot.z), label="Frontier", confirm=True)
                    if ok and self.mission.mission_status == "NAVIGATING":
                        goal = self.mission.active_destination
                        self._explore_frontier_steps = 0
                        self._replan_path()
                        break
                    self.spatial.occ_map.mark_failed_frontier(ft[0], ft[1])
                if goal is None or self.mission.mission_status != "NAVIGATING":
                    # Open-space LiDAR probe fallback when all sampled frontiers are blocked
                    probe_yaw = self.robot.yaw + spatial_state.best_gap_angle
                    for probe_d in (2.2, 1.5, 1.0):
                        px = self.robot.x + probe_d * math.cos(probe_yaw)
                        pz = self.robot.z + probe_d * math.sin(probe_yaw)
                        if self.mission.set_manual_destination(px, pz, (self.robot.x, self.robot.z), label="ExploreGap", confirm=True):
                            goal = self.mission.active_destination
                            self._explore_frontier_steps = 0
                            self._replan_path()
                            break

        # Hold stationary if user has not confirmed a destination
        if goal is None or self.mission.mission_status != "NAVIGATING":
            self.robot.emergency_brake()
            self.robot.step(dt)
            self.last_controller_source = "HOLD"
            self.last_action_idx = 6
            return {"done": False, "reached_goal": False, "collided": False, "reward": 0.0}

        # Intelligent replanning: event-driven
        self._replan_timer += dt
        if self.nav_mode in ("PHASE21_RISK_GATED", "PHASE20_SAFE_PROGRESS", "PHASE19_SAFE", "PHASE18_RECOVERY", "PHASE17_OPTIMIZED", "PHASE16_MULTIROOM", "PHASE15_SPATIAL", "PHASE14_ADAPTIVE", "PHASE13_HYBRID", "LIVE_SURVIVAL", "OPTIMIZED_HYBRID", "IMPROVED_HYBRID", "EXPLORE"):
            if self.nav_mode in ("PHASE18_RECOVERY", "PHASE19_SAFE", "PHASE20_SAFE_PROGRESS", "PHASE21_RISK_GATED"):
                perm_blocked = (spatial_state.classification == "BLOCKED_PASSAGE" and advisory.detected_people_count == 0)
                if (self.recovery.repeated_recovery_warning or perm_blocked) and not self.recovery.active and (self.sim_time - self._last_replan_time >= 1.6):
                    self.replan_reason = "RECOVERY_REROUTE" if self.recovery.repeated_recovery_warning else "PERMANENT_BLOCKAGE"
                    self._replan_path()
                elif self._replan_timer >= 1.2:
                    self._replan_timer = 0.0
                    if not self.recovery.active and (self.sim_time - self._last_replan_time >= 2.6) and self._should_replan():
                        self.replan_reason = "PATH_DEVIATION_OR_BLOCKED"
                        self._replan_path()
            elif self.nav_mode == "PHASE17_OPTIMIZED":
                if self._replan_timer >= 1.5:
                    self._replan_timer = 0.0
                    if not self.recovery.active and (self.sim_time - self._last_replan_time >= 3.5) and self._should_replan():
                        self.replan_reason = "PATH_DEVIATION_OR_BLOCKED"
                        self._replan_path()
            elif self.nav_mode == "PHASE15_SPATIAL" and (spatial_state.classification == "BLOCKED_PASSAGE" or spatial_state.map_changes_detected >= 3) and not self.recovery.active and (self.sim_time - self._last_replan_time >= 2.5):
                self.replan_reason = "MAP_BLOCKAGE"
                self._replan_path()
            elif self.nav_mode == "PHASE14_ADAPTIVE" and advisory.request_reroute and advisory.min_separation < 0.85 and not self.recovery.active and (self.sim_time - self._last_replan_time >= 3.5):
                self.replan_reason = "GROUP_REROUTE"
                self._replan_path()
            elif self.nav_mode == "PHASE13_HYBRID" and advisory.request_reroute and not self.recovery.active and (self.sim_time - self._last_replan_time >= 2.5):
                self.replan_reason = "GROUP_REROUTE"
                self._replan_path()
            elif self._replan_timer >= 1.2:
                self._replan_timer = 0.0
                if not self.recovery.active and self._should_replan():
                    self.replan_reason = "PATH_BLOCKED"
                    self._replan_path()
        elif self._replan_timer >= 2.5:
            self._replan_timer = 0.0
            if self.nav_mode in ("ASTAR", "HYBRID"):
                self._replan_path()

        # 3. Build 48-dim DQN state
        revisit = self.recovery.get_revisit_density(self.robot.x, self.robot.z)
        dead_end = 1.0 if self.recovery.is_near_dead_end(self.robot.x, self.robot.z) else 0.0
        state, curr_dist, angle_err = build_state_vector(
            self.robot,
            reading.lidar,
            goal[0],
            goal[1],
            self.prev_goal_dist,
            revisit_density=revisit,
            dead_end_flag=dead_end,
            predictive_risk=advisory.max_risk,
        )

        # 4. Decision-making: Recovery -> Nav Mode (DQN / A* / Hybrid)
        action_idx, confidence, _ = self.agent.select_action(state, eval_mode=eval_mode)
        self.last_confidence = confidence

        shield_holding = (self.last_shield is not None and abs(self.last_shield.v) < 0.05 and self.last_shield.intervened and advisory.detected_people_count > 0 and advisory.min_separation < 1.35)
        is_waiting_state = (self.last_controller_source == "PREDICTIVE_YIELD" or shield_holding)
        ped_cls = self.last_progression.ped_profile.classification if self.last_progression else "NONE"
        prog_req = (self.last_progression is not None and self.last_progression.request_replan)

        if self.nav_mode == "PHASE21_RISK_GATED" and self.risk_recovery.evaluate_trigger(
            self.robot, reading.lidar, advisory, spatial_state, self.sim_time,
            is_waiting=is_waiting_state, ped_motion_class=ped_cls, progression_requested=prog_req,
        ):
            tv, tw = self.risk_recovery.step(
                dt, self.sim_time, self.robot, reading.lidar, advisory, spatial_state, self.safety_shield, goal=goal
            )
            self.robot.set_velocity_command(tv, tw)
            self.last_controller_source = f"RECOVERY({self.risk_recovery.state}:{self.risk_recovery.selected_action})"
            self._ctrl_counts["recovery"] += 1
            if self.risk_recovery.needs_replan:
                self.replan_reason = "RISK_GATED_RECOVERY_REPLAN"
                self._replan_path()
                self.risk_recovery.needs_replan = False
        elif self.nav_mode != "PHASE21_RISK_GATED" and ((self.nav_mode != "PHASE20_SAFE_PROGRESS") or self.enable_phase20_recovery) and self.recovery.check_and_trigger(self.robot, reading.lidar, self.sim_time, is_yielding=is_waiting_state):
            tv, tw = self.recovery.step_recovery(self.robot, reading.lidar, dt)
            if self.nav_mode in ("PHASE15_SPATIAL", "PHASE18_RECOVERY", "PHASE19_SAFE", "PHASE20_SAFE_PROGRESS"):
                sdec = self.safety_shield.evaluate(tv, tw, self.robot, reading.lidar, advisory, spatial_state)
                self.last_shield = sdec
                self._shield_active = sdec.intervened
                if sdec.status == "EMERGENCY_STOP":
                    self.recovery.record_shield_block()
                tv, tw = sdec.v, sdec.w
            self.robot.set_velocity_command(tv, tw)
            self.last_controller_source = f"RECOVERY({self.recovery.reason}:{self.recovery.current_maneuver})"
            self._ctrl_counts["recovery"] += 1
            self._planner_hold_steps = 8
            if not self.recovery.active and self.recovery.needs_replan:
                self.recovery.record_recovery_outcome(self.recovery.recovery_progress)
                self.replan_reason = "POST_RECOVERY"
                self._replan_path()
                self.recovery.needs_replan = False
        elif self.nav_mode in ("PHASE21_RISK_GATED", "PHASE20_SAFE_PROGRESS", "PHASE19_SAFE", "PHASE18_RECOVERY", "PHASE14_ADAPTIVE", "PHASE15_SPATIAL", "PHASE16_MULTIROOM", "PHASE17_OPTIMIZED", "EXPLORE"):
            wp_pt = self.planned_path[min(self._waypoint_idx, len(self.planned_path) - 1)] if self.planned_path else goal
            wp_dist = math.hypot(wp_pt[0] - self.robot.x, wp_pt[1] - self.robot.z)
            self._last_path_dev = round(wp_dist, 3)
            adec = self.adaptive.decide(reading.lidar, advisory, confidence, angle_err, wp_dist, curr_dist)

            if self.nav_mode in ("PHASE20_SAFE_PROGRESS", "PHASE21_RISK_GATED"):
                if adec.use_planner:
                    tv_nom, tw_nom, action_idx = self._follow_path_command(adec.speed_scale, adec.steering_bias, corner_safe=True)
                    self.planner_interventions += 1
                    self._ctrl_counts["planner"] += 1
                    src_base = "PLANNER_ASSIST"
                else:
                    self.robot.apply_action(action_idx, speed_scale=adec.speed_scale)
                    tv_nom = self.robot.target_linear_vel
                    tw_nom = self.robot.target_angular_vel + adec.steering_bias
                    self.dqn_steps += 1
                    self._ctrl_counts["dqn"] += 1
                    src_base = "DQN"

                pdec = self.safe_progression.decide(
                    dt, tv_nom, tw_nom, self.robot, reading.lidar, advisory, spatial_state,
                    self.last_doorway, self.safety_shield, self.recovery.shield_blocked_count,
                )
                self.last_progression = pdec
                self.last_shield = pdec.shield_decision
                self._shield_active = pdec.shield_decision.intervened
                self.nav_strategy = pdec.action_name
                if pdec.action_name in ("WAIT_CROSSING", "TEMP_STOP"):
                    self.last_controller_source = "PREDICTIVE_YIELD"
                    self._ctrl_counts["predictive"] += 1
                else:
                    self.last_controller_source = src_base
                if pdec.request_replan:
                    self.replan_reason = "PROGRESSION_REROUTE"
                    self._replan_path()
                    self.recovery.shield_blocked_count = 0
                self.robot.set_velocity_command(pdec.v, pdec.w)
            elif self.nav_mode in ("PHASE18_RECOVERY", "PHASE19_SAFE"):
                ped_congestion = advisory.detected_people_count > 0 and advisory.min_separation < 1.35
                gap_min_sep = 1.05 if self.nav_mode == "PHASE19_SAFE" else 0.92
                gap_min_w = 1.42 if self.nav_mode == "PHASE19_SAFE" else 1.32
                if adec.use_yield and advisory.min_separation > gap_min_sep and spatial_state.best_gap_width > gap_min_w:
                    adec.use_yield = False
                    adec.speed_scale = 0.62 if self.nav_mode == "PHASE19_SAFE" else (0.68 if ped_congestion else 0.72)
                    adec.steering_bias += max(-1.1, min(1.1, spatial_state.best_gap_angle * 0.8))
                    self.nav_strategy = "GAP_NEGOTIATE"
                elif adec.use_yield:
                    self.nav_strategy = "PED_YIELD" if ped_congestion else "YIELD"
                elif spatial_state.classification == "DOORWAY_APPROACH" and self.last_doorway is not None and self.last_doorway.state == "PARTIALLY_OBSTRUCTED":
                    adec.speed_scale = min(adec.speed_scale, 0.58 if self.nav_mode == "PHASE19_SAFE" else 0.65)
                    self.nav_strategy = "DOOR_APPROACH"
                elif abs(adec.steering_bias) > 0.35:
                    self.nav_strategy = "PASS_BEHIND"
                else:
                    self.nav_strategy = "CRUISE"
            elif self.nav_mode == "PHASE17_OPTIMIZED":
                # Non-intrusive intelligent controller: planned path stays authoritative; doorway gating only in true DOORWAY_APPROACH
                if adec.use_yield and advisory.min_separation > 0.90 and spatial_state.best_gap_width > 1.30:
                    adec.use_yield = False
                    adec.speed_scale = 0.68
                    adec.steering_bias += max(-1.0, min(1.0, spatial_state.best_gap_angle * 0.7))
                    self.nav_strategy = "GAP_NEGOTIATE"
                elif adec.use_yield:
                    self.nav_strategy = "YIELD"
                elif spatial_state.classification == "DOORWAY_APPROACH" and self.last_doorway is not None and self.last_doorway.state == "PARTIALLY_OBSTRUCTED":
                    adec.speed_scale = min(adec.speed_scale, 0.65)
                    self.nav_strategy = "DOOR_APPROACH"
                elif abs(adec.steering_bias) > 0.35:
                    self.nav_strategy = "PASS_BEHIND"
                else:
                    self.nav_strategy = "CRUISE"
            elif self.nav_mode == "PHASE16_MULTIROOM" and self.last_doorway is not None:
                if self.last_doorway.crossing_decision == "WAIT_FOR_OPENING" and self.last_doorway.state in ("CLOSED_DOORWAY", "PEDESTRIAN_BLOCKED") and reading.lidar.front_min < 0.78:
                    adec.use_yield = True
                    self.nav_strategy = "DOOR_WAIT"
                elif self.last_doorway.crossing_decision == "ALIGN_APPROACH":
                    adec.speed_scale = min(adec.speed_scale, 0.58)
                    adec.steering_bias += max(-1.0, min(1.0, spatial_state.best_gap_angle * 0.6))
                    self.nav_strategy = "DOOR_ALIGN"
                elif adec.use_yield and advisory.min_separation > 0.90 and spatial_state.best_gap_width > 1.30:
                    adec.use_yield = False
                    adec.speed_scale = 0.65
                    adec.steering_bias += max(-1.2, min(1.2, spatial_state.best_gap_angle * 0.9))
                    self.nav_strategy = "GAP_NEGOTIATE"
                elif adec.use_yield:
                    self.nav_strategy = "YIELD"
                elif abs(adec.steering_bias) > 0.35:
                    self.nav_strategy = "PASS_BEHIND"
                else:
                    self.nav_strategy = "CRUISE"
            # Phase 15 Spatial & Forklift/Crowd Negotiation
            elif self.nav_mode in ("PHASE15_SPATIAL", "EXPLORE"):
                if adec.use_yield and advisory.min_separation > 0.92 and spatial_state.best_gap_width > 1.35:
                    adec.use_yield = False
                    adec.speed_scale = 0.65
                    adec.steering_bias += max(-1.2, min(1.2, spatial_state.best_gap_angle * 0.9))
                    self.nav_strategy = "GAP_NEGOTIATE"
                elif adec.use_yield:
                    self.nav_strategy = "YIELD"
                elif abs(adec.steering_bias) > 0.35:
                    self.nav_strategy = "PASS_BEHIND"
                elif self.nav_mode == "EXPLORE":
                    self.nav_strategy = "EXPLORE"
                else:
                    self.nav_strategy = "CRUISE"
            else:
                self.nav_strategy = "YIELD" if adec.use_yield else "CRUISE"

            if self.nav_mode == "EXPLORE" and reading.lidar.front_min < 1.25:
                adec.speed_scale = min(adec.speed_scale, 0.62)

            if self.nav_mode in ("PHASE20_SAFE_PROGRESS", "PHASE21_RISK_GATED"):
                pass
            elif adec.use_yield:
                self._shield_active = True
                self.robot.emergency_brake()
                self.last_controller_source = "PREDICTIVE_YIELD"
                self._ctrl_counts["predictive"] += 1
                self._ctrl_counts["ebrake"] += 1
                action_idx = 6
            elif adec.use_planner:
                tv, tw, action_idx = self._follow_path_command(adec.speed_scale, adec.steering_bias, corner_safe=True)
                if self.nav_mode == "PHASE19_SAFE":
                    sdec = self.safety_shield.evaluate(tv, tw, self.robot, reading.lidar, advisory, spatial_state)
                    self.last_shield = sdec
                    tv_s, tw = sdec.v, sdec.w
                    self._shield_active = sdec.intervened
                else:
                    tv_s, tw = self._apply_lidar_safety_shield(tv, tw, reading.lidar, self.robot.speed, spatial_state.best_gap_angle)
                    self._shield_active = (tv_s < tv - 0.05)
                self.robot.set_velocity_command(tv_s, tw)
                self.planner_interventions += 1
                self._ctrl_counts["planner"] += 1
                if abs(adec.steering_bias) > 0.25:
                    self._ctrl_counts["predictive"] += 1
                self.last_controller_source = "PLANNER_ASSIST"
            else:
                self.robot.apply_action(action_idx, speed_scale=adec.speed_scale)
                tv_raw = self.robot.target_linear_vel
                tw_raw = self.robot.target_angular_vel + adec.steering_bias
                if self.nav_mode == "PHASE19_SAFE":
                    sdec = self.safety_shield.evaluate(tv_raw, tw_raw, self.robot, reading.lidar, advisory, spatial_state)
                    self.last_shield = sdec
                    tv_s, tw = sdec.v, sdec.w
                    self._shield_active = sdec.intervened
                else:
                    tv_s, tw = self._apply_lidar_safety_shield(
                        tv_raw,
                        tw_raw,
                        reading.lidar,
                        self.robot.speed,
                        spatial_state.best_gap_angle,
                    )
                    self._shield_active = (tv_s < tv_raw - 0.05)
                self.robot.set_velocity_command(tv_s, tw)
                self.dqn_steps += 1
                self._ctrl_counts["dqn"] += 1
                if abs(adec.steering_bias) > 0.25:
                    self._ctrl_counts["predictive"] += 1
                self.last_controller_source = "DQN"
        elif self.nav_mode == "ASTAR":
            tv, tw, action_idx = self._follow_path_command(advisory.speed_scale, advisory.steering_bias, corner_safe=True)
            tv, tw = self._apply_lidar_safety_shield(tv, tw, reading.lidar)
            self.robot.set_velocity_command(tv, tw)
            self.planner_interventions += 1
            self.last_controller_source = "ASTAR"
        elif self.nav_mode == "DQN":
            self.robot.apply_action(action_idx, speed_scale=advisory.speed_scale)
            if abs(advisory.steering_bias) > 0.15:
                self.robot.set_velocity_command(
                    self.robot.target_linear_vel,
                    self.robot.target_angular_vel + advisory.steering_bias,
                )
            self.dqn_steps += 1
            self.last_controller_source = "DQN"
        elif self.nav_mode in ("PHASE13_HYBRID", "OPTIMIZED_HYBRID", "LIVE_SURVIVAL"):
            if self.nav_mode in ("LIVE_SURVIVAL", "PHASE13_HYBRID") and advisory.recommended_behavior == "WAIT_FOR_PEDESTRIAN" and self._yield_wait_steps < 16:
                self._yield_wait_steps += 1
                self.robot.emergency_brake()
                self.last_controller_source = "PREDICTIVE_YIELD"
                action_idx = 6
            else:
                if advisory.recommended_behavior != "WAIT_FOR_PEDESTRIAN":
                    self._yield_wait_steps = 0
                needs_assist = (
                    confidence < 0.22
                    or reading.lidar.front_min < 0.65
                    or ((reading.lidar.corridor_detected or reading.lidar.narrow_passage) and abs(angle_err) > 0.75)
                )
                if needs_assist and self._planner_hold_steps <= 0:
                    self._planner_hold_steps = 10 if self.nav_mode == "PHASE13_HYBRID" else 16
                # Adaptive early release in PHASE13_HYBRID when corridor is clear & aligned (fixes Warehouse hysteresis)
                if self.nav_mode == "PHASE13_HYBRID" and self._planner_hold_steps > 0 and self._planner_hold_steps <= 4:
                    if reading.lidar.front_min > 1.25 and abs(angle_err) < 0.35 and confidence >= 0.22:
                        self._planner_hold_steps = 0

                if self._planner_hold_steps > 0:
                    self._planner_hold_steps -= 1
                    tv, tw, action_idx = self._follow_path_command(advisory.speed_scale, advisory.steering_bias, corner_safe=True)
                    tv, tw = self._apply_lidar_safety_shield(tv, tw, reading.lidar)
                    self.robot.set_velocity_command(tv, tw)
                    self.planner_interventions += 1
                    self.last_controller_source = "PLANNER_ASSIST"
                else:
                    self.robot.apply_action(action_idx, speed_scale=advisory.speed_scale)
                    tv, tw = self._apply_lidar_safety_shield(
                        self.robot.target_linear_vel,
                        self.robot.target_angular_vel + advisory.steering_bias,
                        reading.lidar,
                    )
                    self.robot.set_velocity_command(tv, tw)
                    self.dqn_steps += 1
                    self.last_controller_source = "DQN"
        elif self.nav_mode == "IMPROVED_HYBRID":
            low_conf = confidence < config.HYBRID_CONFIDENCE_THRESHOLD
            blocked_front = reading.lidar.front_min < 0.78 and abs(angle_err) < 0.7
            if low_conf or blocked_front:
                tv, tw, action_idx = self._follow_path_command(advisory.speed_scale, advisory.steering_bias, corner_safe=True)
                tv, tw = self._apply_lidar_safety_shield(tv, tw, reading.lidar)
                self.robot.set_velocity_command(tv, tw)
                self.planner_interventions += 1
                self.last_controller_source = "PLANNER_ASSIST"
            else:
                self.robot.apply_action(action_idx, speed_scale=advisory.speed_scale)
                tv, tw = self._apply_lidar_safety_shield(
                    self.robot.target_linear_vel,
                    self.robot.target_angular_vel + advisory.steering_bias,
                    reading.lidar,
                )
                self.robot.set_velocity_command(tv, tw)
                self.dqn_steps += 1
                self.last_controller_source = "DQN"
        else:  # Legacy HYBRID baseline
            low_conf = confidence < config.HYBRID_CONFIDENCE_THRESHOLD
            blocked_front = reading.lidar.front_min < 0.72 and abs(angle_err) < 0.6
            if low_conf or blocked_front:
                tv, tw, action_idx = self._follow_path_command(advisory.speed_scale, advisory.steering_bias, corner_safe=False)
                self.robot.set_velocity_command(tv, tw)
                self.planner_interventions += 1
                self.last_controller_source = "PLANNER_ASSIST"
            else:
                self.robot.apply_action(action_idx, speed_scale=advisory.speed_scale)
                if abs(advisory.steering_bias) > 0.15:
                    self.robot.set_velocity_command(
                        self.robot.target_linear_vel,
                        self.robot.target_angular_vel + advisory.steering_bias,
                    )
                self.dqn_steps += 1
                self.last_controller_source = "DQN"

        self.last_action_idx = action_idx
        # 5. Physics & Collision Resolution
        self.robot.step(dt)
        col = check_and_resolve_robot_collision(self.robot, self.obstacles, self.humans, self.env.bounds)
        self.recovery.update_telemetry(
            self.robot, self.sim_time, action_idx, collided=col.collided,
            is_yielding=(self.last_controller_source == "PREDICTIVE_YIELD"),
        )
        self.risk_recovery.update_telemetry(
            self.robot, self.sim_time, collided=col.collided,
            is_waiting=(self.last_controller_source == "PREDICTIVE_YIELD"),
        )
        if col.collided:
            self.collisions += 1
            if self.sim_time - self._last_collision_time >= 0.5:
                self.collision_events += 1
                if col.collider_type == "human":
                    self.human_collisions += 1
                self._last_collision_time = self.sim_time
                is_p21 = (self.nav_mode == "PHASE21_RISK_GATED")
                self.safety_events.append({
                    "event_type": "COLLISION",
                    "env": self.env.key,
                    "difficulty": self.survival.difficulty,
                    "seed": self.seed,
                    "sim_time": round(self.sim_time, 2),
                    "obstacle_type": col.collider_type,
                    "is_human": (col.collider_type == "human"),
                    "robot_speed": round(self.robot.speed, 3),
                    "obstacle_distance": round(reading.lidar.min_distance, 3),
                    "ttc": round(advisory.min_ttc, 2) if math.isfinite(advisory.min_ttc) else None,
                    "min_clearance": round(reading.lidar.min_distance, 3),
                    "active_controller": self.last_controller_source,
                    "recovery_state": self.risk_recovery.state if is_p21 else (self.recovery.phase if self.recovery.active else "NONE"),
                    "previous_recovery_attempts": self.risk_recovery.recovery_count if is_p21 else self.recovery.recovery_count,
                    "selected_recovery_action": self.risk_recovery.selected_action if is_p21 else self.recovery.current_maneuver,
                    "previously_unsuccessful_action": self.risk_recovery.prev_failed_action if is_p21 else self.recovery.prev_failed_action,
                    "shield_decision": self.last_shield.decision_reason if self.last_shield else "LEGACY_SHIELD",
                    "location": (round(self.robot.x, 2), round(self.robot.z, 2)),
                    "waypoint": self.mission.active_destination_name,
                })
        elif col.near_miss or (advisory.detected_people_count > 0 and (advisory.min_separation < 0.72 or advisory.min_ttc < 0.75)) or reading.lidar.min_distance < 0.42:
            self.near_misses += 1
            if self.sim_time - self._last_near_miss_time >= 0.5:
                self._last_near_miss_time = self.sim_time
                is_hum_nm = advisory.detected_people_count > 0 and advisory.min_separation < 0.85
                self.safety_events.append({
                    "event_type": "NEAR_MISS",
                    "env": self.env.key,
                    "difficulty": self.survival.difficulty,
                    "seed": self.seed,
                    "sim_time": round(self.sim_time, 2),
                    "obstacle_type": "human" if is_hum_nm else "obstacle",
                    "is_human": is_hum_nm,
                    "robot_speed": round(self.robot.speed, 3),
                    "obstacle_distance": round(reading.lidar.min_distance, 3),
                    "ttc": round(advisory.min_ttc, 2) if math.isfinite(advisory.min_ttc) else 99.0,
                    "min_clearance": round(reading.lidar.min_distance, 3),
                    "active_controller": self.last_controller_source,
                    "recovery_state": self.recovery.phase if self.recovery.active else "NONE",
                    "shield_decision": self.last_shield.decision_reason if self.last_shield else "LEGACY_SHIELD",
                    "location": (round(self.robot.x, 2), round(self.robot.z, 2)),
                    "waypoint": self.mission.active_destination_name,
                })

        if self.robot.speed < 0.05 and reading.lidar.min_distance > 1.8 and advisory.max_risk < 0.2:
            self.unnecessary_stops += 1

        # 6. Check Goal Completion & RL Training Update
        reached_wp = self.mission.check_waypoint_reached(self.robot.x, self.robot.z, threshold=0.80)
        mission_done = self.mission.mission_status == "COMPLETED"
        if reached_wp and not mission_done and self.mission.active_destination is not None:
            dest = self.mission.active_destination
            self.initial_goal_dist = max(0.5, math.hypot(dest[0] - self.robot.x, dest[1] - self.robot.z))
            self.prev_goal_dist = self.initial_goal_dist
            self.adaptive.reset()
            self.doorway.reset()
            self.recovery._pos_history.clear()
            self._replan_path()

        rb = compute_reward(
            prev_goal_dist=self.prev_goal_dist,
            curr_goal_dist=curr_dist,
            goal_angle_error=angle_err,
            min_clearance=col.min_clearance,
            collided=col.collided,
            near_miss=col.near_miss,
            reached_goal=mission_done,
            revisit_penalty=revisit,
            action_idx=action_idx,
        )

        if train_dqn and self.last_state is not None:
            self.agent.store_transition(self.last_state, action_idx, rb.total, state, mission_done)
            self.agent.train_step()

        self.last_state = state
        self.prev_goal_dist = curr_dist

        return {
            "done": mission_done,
            "reached_goal": mission_done,
            "collided": col.collided,
            "near_miss": col.near_miss,
            "reward": rb.total,
            "goal_dist": curr_dist,
        }

    def get_telemetry(self, fps: float = 0.0, camera_mode: str = "THIRD_PERSON") -> Dict[str, Any]:
        dest = self.mission.active_destination or self.mission.preview_destination
        dist_rem = round(math.hypot(dest[0] - self.robot.x, dest[1] - self.robot.z), 2) if dest else 0.0
        progress = 0.0
        if self.mission.mission_status == "COMPLETED":
            progress = 100.0
            dist_rem = 0.0
        elif dest and self.initial_goal_dist > 1e-3:
            progress = max(0.0, min(100.0, (1.0 - dist_rem / self.initial_goal_dist) * 100.0))
        if self.mission.mission_status == "NAVIGATING" and (self.sim_time - self._last_replan_time) < 0.4:
            nav_status_lbl = "REPLANNING"
        else:
            nav_status_lbl = self.mission.ui_status

        reading = self.last_reading
        advisory = self.last_advisory
        survival_score = max(0, 100 - 25 * self.collision_events - min(30, self.near_misses // 5))
        tot_c = max(1, self._ctrl_counts["dqn"] + self._ctrl_counts["planner"] + self._ctrl_counts["recovery"] + self._ctrl_counts["ebrake"])
        # Identify current room/zone from centralized EnvironmentSpec.locations metadata
        curr_loc = self.env.identify_location(self.robot.x, self.robot.z)
        curr_room = curr_loc.name if curr_loc else self.env.label
        curr_loc_id = curr_loc.location_id if curr_loc else ""
        curr_loc_cat = curr_loc.category if curr_loc else ""
        selectable_names = [loc.name for loc in self.env.get_selectable_locations()] or list(self.env.named_destinations.keys())
        wp_prog = f"{min(self.mission.current_idx + 1, max(1, len(self.mission.waypoints)))}/{max(1, len(self.mission.waypoints))}"
        return {
            "env_key": self.env.key,
            "env_label": self.env.label,
            "mission_status": self.mission.mission_status,
            "nav_status_label": nav_status_lbl,
            "destination_name": self.mission.active_destination_name,
            "destination_confirmed": self.mission.confirmed,
            "available_destinations": selectable_names,
            "current_location_id": curr_loc_id,
            "current_location_category": curr_loc_cat,
            "distance_remaining": dist_rem,
            "selection_error": self.selection_error,
            "progress_pct": progress,
            "x": self.robot.x,
            "z": self.robot.z,
            "yaw": self.robot.yaw,
            "speed": self.robot.speed,
            "battery": self.robot.battery,
            "fps": fps,
            "nav_mode": self.nav_mode,
            "controller_source": self.last_controller_source,
            "action_name": config.ACTION_NAMES[self.last_action_idx],
            "confidence": self.last_confidence,
            "lidar_status": reading.status_label if reading else "CLEAR",
            "min_dist": reading.lidar.min_distance if reading else 10.0,
            "collision_risk": max(reading.lidar.risk_score if reading else 0.0, advisory.max_risk if advisory else 0.0),
            "ttc": advisory.min_ttc if advisory else float("inf"),
            "recovery_status": self.recovery.reason if self.recovery.active else "NONE",
            "replans": self.planner.replan_count,
            "human_count": len(self.humans),
            "survival_mode": self.survival.difficulty,
            "survival_score": survival_score,
            "camera_mode": camera_mode,
            "collisions": self.collisions,
            "collision_events": self.collision_events,
            "human_collisions": self.human_collisions,
            "near_misses": self.near_misses,
            "unnecessary_stops": self.unnecessary_stops,
            "avg_safety_distance": round(self._safety_dist_sum / max(1, self.step_count), 3),
            "nearby_agents": reading.nearby_humans_count if reading else 0,
            "detected_obstacles": reading.nearby_dynamic_obs_count if reading else 0,
            "avoidance_behavior": advisory.recommended_behavior if advisory else "PROCEED",
            "explainable_reason": advisory.explainable_reason if advisory else "SAFE PASSAGE AVAILABLE — RESUMING",
            "estimated_wait_sec": advisory.estimated_wait_sec if advisory else 0.0,
            "detected_tracks": advisory.detected_people_count if advisory else 0,
            "group_count": advisory.group_count if advisory else 0,
            "min_ped_clearance": advisory.min_separation if advisory else 10.0,
            "spatial_class": self.last_spatial.classification if self.last_spatial else "OPEN_SPACE",
            "corridor_width": self.last_spatial.corridor_width if self.last_spatial else 0.0,
            "doorway_clearance": self.last_spatial.doorway_clearance if self.last_spatial else 0.0,
            "exploration_coverage": self.last_spatial.exploration_coverage if self.last_spatial else 0.0,
            "revisit_ratio": self.spatial.occ_map.revisit_ratio,
            "nav_strategy": self.nav_strategy,
            "current_room": curr_room,
            "waypoint_progress": wp_prog,
            "doorway_state": self.last_doorway.state if self.last_doorway else "OPEN_DOORWAY",
            "crossing_decision": self.last_doorway.crossing_decision if self.last_doorway else "CROSS_NOW",
            "replan_reason": self.replan_reason,
            "path_deviation_m": self._last_path_dev,
            "safety_shield_active": self._shield_active,
            "waypoints_completed": self.mission.current_idx,
            "dqn_pct": round(100.0 * self._ctrl_counts["dqn"] / tot_c, 1),
            "planner_pct": round(100.0 * self._ctrl_counts["planner"] / tot_c, 1),
            "predictive_pct": round(100.0 * self._ctrl_counts["predictive"] / tot_c, 1),
            "recovery_pct": round(100.0 * self._ctrl_counts["recovery"] / tot_c, 1),
            "ebrake_pct": round(100.0 * self._ctrl_counts["ebrake"] / tot_c, 1),
            "dqn_steps": self.dqn_steps,
            "planner_interventions": self.planner_interventions,
            "braking_distance": self.last_shield.braking_distance if self.last_shield else round(self.safety_shield.compute_braking_distance(self.robot.speed), 3),
            "min_safe_clearance": self.last_shield.min_safe_clearance if self.last_shield else round(config.ROBOT_RADIUS + 0.14, 3),
            "safe_speed_limit": self.last_shield.safe_speed_limit if self.last_shield else config.ROBOT_MAX_LINEAR_VEL,
            "shield_status": self.last_shield.status if self.last_shield else ("SHIELD" if self._shield_active else "CLEAR"),
            "safety_decision": self.last_shield.decision_reason if self.last_shield else self.nav_strategy,
            "closest_obstacle_dist": round(reading.lidar.min_distance, 3) if reading else None,
            "closest_pedestrian_dist": round(advisory.min_separation, 3) if (advisory and advisory.detected_people_count > 0) else None,
            "avg_human_clearance": round(self._human_clear_sum / max(1, self._human_clear_steps), 3) if self._human_clear_steps > 0 else None,
            "safety_event_count": len(self.safety_events),
            "collision_warning": bool((reading and reading.lidar.min_distance < 0.50) or (advisory and advisory.min_ttc < 0.9)),
            "nav_decision": self.last_progression.action_name if self.last_progression else self.nav_strategy,
            "ped_motion_class": self.last_progression.ped_profile.classification if self.last_progression else "NONE",
            "ped_direction_deg": self.last_progression.ped_profile.estimated_direction_deg if self.last_progression else 0.0,
            "ped_confidence": self.last_progression.ped_profile.confidence if self.last_progression else 1.0,
            "candidates_evaluated": self.last_progression.candidates_evaluated if self.last_progression else 0,
            "candidates_rejected": self.last_progression.candidates_rejected if self.last_progression else 0,
            "shield_rejection_reasons": self.last_progression.rejection_reasons if self.last_progression else [],
            "predicted_risk_score": round(advisory.max_risk, 3) if advisory else 0.0,
            "risk_estimation_method": "LIDAR_MULTI_HORIZON_KALMAN",
            "waiting_duration": self.last_progression.waiting_duration if self.last_progression else 0.0,
            "selected_alternative": self.last_progression.selected_alternative if self.last_progression else "NONE",
            "progress_delta": self.last_progression.progress_delta if self.last_progression else 0.0,
            **self.recovery.get_telemetry(),
            **self.risk_recovery.get_telemetry(),
        }
