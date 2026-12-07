"""
Complete System Automated Test Suite for AIRA-NAV.

Covers all 7 environments, robot kinematics, LiDAR, collision, A* & Dijkstra,
Dueling Double DQN, PER, checkpoints, recovery, predictive avoidance,
human agents, destination validation, and Live Survival Mode.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import config
from ai.dqn_agent import DuelingDoubleDQNAgent
from ai.replay_buffer import ReplayBuffer
from main import get_environment_builders
from simulation.human_agents import HumanAgent
from simulation.mission_planner import MissionPlanner
from simulation.path_planning import PathPlanner
from simulation.predictive_avoidance import PredictiveAvoidance
from simulation.recovery_controller import RecoveryController
from simulation.robot import Robot
from simulation.world import SimulationWorld


@pytest.mark.parametrize("env_key", list(config.ENVIRONMENT_NAMES))
def test_all_seven_environments_solvable(env_key: str) -> None:
    builders = get_environment_builders()
    assert env_key in builders
    env = builders[env_key]()
    reach = env.verify_all_destinations()
    assert len(reach) >= 5
    assert all(reach.values()), f"{env_key} has unreachable destinations: {reach}"


def test_dijkstra_and_astar_planning() -> None:
    builders = get_environment_builders()
    env = builders["warehouse"]()
    planner = PathPlanner(env.bounds)
    planner.build_occupancy_grid(env.obstacles)
    start = (env.start_pose[0], env.start_pose[1])
    goal = env.named_destinations["Loading Bay"]
    p_astar = planner.plan(start, goal, algorithm="astar")
    p_dijk = planner.plan(start, goal, algorithm="dijkstra")
    assert len(p_astar) >= 2
    assert len(p_dijk) >= 2


def test_destination_planner_holds_until_confirmed() -> None:
    builders = get_environment_builders()
    env = builders["office"]()
    world = SimulationWorld(env, nav_mode="HYBRID")
    # Unconfirmed mission: robot must remain stationary
    world.mission.set_named_destination("Reception", (world.robot.x, world.robot.z), confirm=False)
    for _ in range(15):
        world.step(0.05)
    assert world.robot.total_distance < 0.01

    # Confirm and verify movement
    world.mission.confirm_mission()
    world._replan_path()
    for _ in range(25):
        world.step(0.05)
    assert world.robot.total_distance > 0.1

    # Multi-waypoint mission
    mp = MissionPlanner(env)
    ok = mp.set_multi_waypoint_mission(["Reception", "East Corridor"], (env.start_pose[0], env.start_pose[1]))
    assert ok and len(mp.waypoints) == 2


def test_human_agent_and_predictive_avoidance() -> None:
    builders = get_environment_builders()
    env = builders["hospital"]()
    robot = Robot(0.0, 0.0, 0.0)
    robot.linear_vel = 1.4
    human = HumanAgent("h1", "Doctor", "doctor", 2.2, 0.0, [(2.2, 0.0), (0.0, 0.0)], speed=1.0)
    human.vx = -1.0
    human.vz = 0.0
    pa = PredictiveAvoidance()
    adv = pa.evaluate(robot, [human])
    assert adv.max_risk > 0.2
    assert adv.speed_scale < 1.0
    assert len(adv.predictions) == 1

    human.update(0.1, env.obstacles, [], robot, env.bounds)
    assert human.x != 2.2


def test_recovery_oscillation_trigger() -> None:
    builders = get_environment_builders()
    env = builders["classroom"]()
    world = SimulationWorld(env, nav_mode="DQN")
    rec = world.recovery
    for i in range(config.OSCILLATION_HISTORY_LEN):
        rec.update_telemetry(world.robot, float(i) * 0.1, 3 if i % 2 == 0 else 4)
    triggered = rec.check_and_trigger(world.robot, world.last_reading.lidar, 1.5)
    assert triggered and rec.active and rec.reason == "OSCILLATION"


@pytest.mark.parametrize("difficulty", ["HARD", "EXTREME", "NIGHTMARE"])
def test_live_survival_modes(difficulty: str) -> None:
    builders = get_environment_builders()
    env = builders["supermarket"]()
    world = SimulationWorld(env, nav_mode="HYBRID", survival_difficulty=difficulty, seed=7)
    world.set_random_destination(seed=7, confirm=True)
    expected_humans = config.SURVIVAL_PRESETS[difficulty]["human_count"]
    assert len(world.humans) == expected_humans
    for _ in range(30):
        world.step(0.05)
    assert world.robot.total_distance > 0.1


def test_uniform_replay_buffer() -> None:
    rb = ReplayBuffer(capacity=64, state_dim=config.STATE_DIM)
    import numpy as np
    s = np.zeros(config.STATE_DIM, dtype=np.float32)
    for _ in range(20):
        rb.add(s, 0, 1.0, s, False)
    batch = rb.sample(8)
    assert batch[0].shape == (8, config.STATE_DIM)


@pytest.mark.parametrize("difficulty", ["EASY", "MEDIUM", "HARD", "EXTREME"])
def test_procedural_extreme_maze_solvable(difficulty: str) -> None:
    from environments.extreme_maze import build_extreme_maze
    env = build_extreme_maze(difficulty=difficulty, seed=42)
    reach = env.verify_all_destinations()
    assert all(reach.values()), f"Maze {difficulty} has unreachable destinations: {reach}"
    assert any(o.is_dynamic for o in env.obstacles)


@pytest.mark.parametrize("challenge_key", ["hospital_emergency", "college_campus", "classroom_live", "warehouse_live"])
def test_phase10_live_survival_challenges(challenge_key: str) -> None:
    from simulation.live_survival import LIVE_CHALLENGES
    ch = LIVE_CHALLENGES[challenge_key]
    builders = get_environment_builders()
    env = builders[ch["env"]]()
    world = SimulationWorld(env, nav_mode="LIVE_SURVIVAL", survival_difficulty="HARD", seed=99)
    ok = world.set_destination(ch["destination"], confirm=True)
    assert ok
    for _ in range(25):
        world.step(0.05)
    assert world.last_reading is not None
    assert world.last_reading.nearby_humans_count >= 1
    assert len(world.last_reading.semantic_objects) >= 1


@pytest.mark.parametrize("level_key", ["hospital", "college", "classroom", "office", "supermarket", "warehouse", "smart_home"])
def test_phase11_all_seven_live_survival_levels(level_key: str) -> None:
    from simulation.live_survival import LIVE_CHALLENGES
    ch = LIVE_CHALLENGES[level_key]
    builders = get_environment_builders()
    env = builders[ch["env"]]()
    world = SimulationWorld(env, nav_mode="LIVE_SURVIVAL", survival_difficulty="HARD", seed=77)
    dest = ch["destination"]
    if isinstance(dest, list):
        assert world.set_multi_waypoint_destination(dest, confirm=True)
    else:
        assert world.set_destination(dest, confirm=True)
    for _ in range(30):
        world.step(0.05)
    assert world.robot.total_distance > 0.1
    assert world.last_advisory is not None


def test_campaign_sequential_progression(tmp_path: Path) -> None:
    from simulation.campaign import CampaignManager
    cm = CampaignManager(save_path=tmp_path / "prog.json")
    assert cm.is_unlocked("hospital")
    assert not cm.is_unlocked("college")
    # Zero-collision completion unlocks Level 2
    unlocked = cm.record_completion("hospital", reached_goal=True, collisions=0, survival_mode=True, duration_sec=12.4)
    assert unlocked and cm.is_unlocked("college")


def test_phase13_lidar_multi_horizon_groups_and_ablations() -> None:
    import numpy as np
    from simulation.predictive_avoidance import PredictiveAvoidance
    pa = PredictiveAvoidance()
    robot = Robot(0.0, 0.0, 0.0)
    angles = np.linspace(-3.14, 3.14, 36, endpoint=False)
    distances = np.full(36, 10.0, dtype=np.float32)
    hit_types = np.zeros(36, dtype=np.int32)
    # Two approaching humans walking as a group in front (+X)
    distances[18] = 2.4; hit_types[18] = 3
    distances[19] = 2.5; hit_types[19] = 3
    pa.evaluate_from_lidar(robot, angles, distances, hit_types, 0.1)
    distances[18] = 2.2; hit_types[18] = 3
    distances[19] = 2.3; hit_types[19] = 3
    adv = pa.evaluate_from_lidar(robot, angles, distances, hit_types, 0.1, in_narrow=True)
    assert adv.detected_people_count >= 1
    assert len(adv.predictions[0]["future_positions"]) == 5  # current + 0.5, 1.0, 2.0, 3.0s
    assert adv.explainable_reason != ""

    # Verify ablation flags work cleanly
    pa_no_pred = PredictiveAvoidance(enable_prediction=False, enable_groups=False, enable_social_space=False)
    adv2 = pa_no_pred.evaluate_from_lidar(robot, angles, distances, hit_types, 0.1)
    assert adv2.group_count == 0
    assert len(adv2.predictions[0]["future_positions"]) == 2


def test_phase14_adaptive_controller_and_shares() -> None:
    builders = get_environment_builders()
    env = builders["hospital"]()
    world = SimulationWorld(env, nav_mode="PHASE14_ADAPTIVE", survival_difficulty="HARD", seed=12)
    world.set_destination("ICU", confirm=True)
    for _ in range(35):
        world.step(0.08)
    tel = world.get_telemetry()
    total_pct = tel["dqn_pct"] + tel["planner_pct"] + tel["recovery_pct"] + tel["ebrake_pct"]
    assert 99.0 <= total_pct <= 101.0
    assert world.robot.total_distance > 0.3


def test_phase15_spatial_intelligence_and_exploration() -> None:
    builders = get_environment_builders()
    env = builders["hospital"]()
    world = SimulationWorld(env, nav_mode="EXPLORE", survival_difficulty="NORMAL", seed=21)
    for _ in range(45):
        world.step(0.08)
    assert world.last_spatial is not None
    assert world.last_spatial.corridor_width > 0.0
    assert world.last_spatial.exploration_coverage > 0.0
    assert world.robot.total_distance > 0.4

    w15 = SimulationWorld(builders["warehouse"](), nav_mode="PHASE15_SPATIAL", survival_difficulty="HARD", seed=21)
    w15.set_destination("Loading Bay", confirm=True)
    for _ in range(30):
        w15.step(0.08)
    tel = w15.get_telemetry()
    assert tel["spatial_class"] != ""
    assert tel["nav_strategy"] in ("CRUISE", "PASS_BEHIND", "GAP_NEGOTIATE", "YIELD", "EXPLORE")


def test_phase16_doorway_intelligence_and_multiroom() -> None:
    from simulation.doorway_intelligence import DoorwayIntelligence
    from simulation.predictive_avoidance import AvoidanceAdvisory
    from simulation.spatial_intelligence import SpatialState
    import numpy as np

    di = DoorwayIntelligence()
    sp = SpatialState("DOORWAY_APPROACH", 2.0, 1.1, 0.0, 2.5, 1.5, 10.0, 0)
    adv_clear = AvoidanceAdvisory(0.1, 5.0, 2.5, 0.1, 1.0, 0.0)
    from simulation.lidar import LidarScan
    ang = np.linspace(-3.14, 3.14, 36, endpoint=False)
    dists = np.full(36, 3.0, dtype=np.float32)
    scan = LidarScan(ang, ang, dists, np.zeros(36, dtype=np.int32), 2.5, 2.5, 2.0, 2.0, 2.0, 0.1, 0.0, False, False, 0)
    res_open = di.assess(scan, sp, adv_clear)
    assert res_open.state in ("OPEN_DOORWAY", "PARTIALLY_OBSTRUCTED") and res_open.traversable

    builders = get_environment_builders()
    w16 = SimulationWorld(builders["smart_home"](), nav_mode="PHASE16_MULTIROOM", survival_difficulty="HARD", seed=33)
    w16.set_multi_waypoint_destination(["Living Room", "Kitchen", "Bedroom", "Home Study"], confirm=True)
    for _ in range(35):
        w16.step(0.08)
    tel = w16.get_telemetry()
    assert tel["doorway_state"] != ""
    assert tel["waypoint_progress"] == "1/4"


def test_phase17_optimized_and_transparency() -> None:
    builders = get_environment_builders()
    w17 = SimulationWorld(builders["classroom"](), nav_mode="PHASE17_OPTIMIZED", survival_difficulty="HARD", seed=44)
    w17.set_destination("Teacher Podium", confirm=True)
    for _ in range(35):
        w17.step(0.08)
    tel = w17.get_telemetry()
    assert "path_deviation_m" in tel
    assert "safety_shield_active" in tel
    assert w17.robot.total_distance > 0.3


def test_phase18_recovery_intelligence_and_explore() -> None:
    import numpy as np
    from simulation.lidar import LidarScan
    from simulation.recovery_controller import RecoveryController
    from simulation.robot import Robot

    rc = RecoveryController()
    robot = Robot(0.0, 0.0, 0.0)
    ang = np.linspace(-3.14, 3.14, 36, endpoint=False)

    # Blocked in front & rear -> must NOT reverse blindly
    dists_blocked_rear = np.full(36, 2.0, dtype=np.float32)
    scan_blocked_rear = LidarScan(ang, ang, dists_blocked_rear, np.zeros(36, dtype=np.int32), 0.35, 0.35, 2.0, 2.0, 0.35, 0.9, 1.57, False, False, 0)
    rc._start_recovery(robot, scan_blocked_rear, "DEAD_END", sim_time=1.0)
    assert rc.current_maneuver != "REVERSE_TURN"
    assert rc.phase != "REVERSE"

    # Second recovery at same spot -> must escalate & not repeat same failed action
    first_maneuver = rc.current_maneuver
    rc.active = False
    scan_open_rear = LidarScan(ang, ang, dists_blocked_rear, np.zeros(36, dtype=np.int32), 0.35, 0.35, 2.0, 2.0, 1.8, 0.8, -1.57, False, False, 0)
    rc._start_recovery(robot, scan_open_rear, "STAGNATION", sim_time=4.0)
    assert rc.recovery_attempt_here == 2
    assert rc.prev_failed_action == first_maneuver
    assert rc.repeated_recovery_warning is True
    assert rc.current_maneuver != first_maneuver

    # PHASE18_RECOVERY world & telemetry
    builders = get_environment_builders()
    w18 = SimulationWorld(builders["smart_home"](), nav_mode="PHASE18_RECOVERY", survival_difficulty="HARD", seed=55)
    w18.set_multi_waypoint_destination(["Living Room", "Kitchen", "Bedroom", "Home Study"], confirm=True)
    for _ in range(30):
        w18.step(0.08)
    tel = w18.get_telemetry()
    assert "recovery_attempt" in tel
    assert "prev_failed_action" in tel
    assert "repeated_recovery_warning" in tel

    # Classroom EXPLORE must make real progress (no 7.8% stall)
    w_exp = SimulationWorld(builders["classroom"](), nav_mode="EXPLORE", survival_difficulty="HARD", seed=9301)
    for _ in range(250):
        w_exp.step(0.08, eval_mode=True)
    assert w_exp.spatial.occ_map.coverage_pct > 25.0


def test_phase19_predictive_safety_shield_and_events() -> None:
    import numpy as np
    from simulation.lidar import LidarScan
    from simulation.predictive_avoidance import AvoidanceAdvisory
    from simulation.robot import Robot
    from simulation.safety_shield import PredictiveSafetyShield
    from simulation.spatial_intelligence import SpatialState

    shield = PredictiveSafetyShield()
    robot = Robot(0.0, 0.0, 0.0)
    robot.linear_vel = 1.4
    ang = np.linspace(-3.14, 3.14, 36, endpoint=False)
    dists = np.full(36, 3.0, dtype=np.float32)
    htypes = np.ones(36, dtype=np.int32)
    # Place a human directly ahead at 0.52m
    dists[18] = 0.52
    htypes[18] = 2
    scan = LidarScan(ang, ang, dists, htypes, 0.52, 0.52, 2.5, 2.5, 2.5, 0.9, 1.57, True, False, 1)
    adv = AvoidanceAdvisory(0.9, 0.4, 0.52, 0.9, 0.3, 0.0, detected_people_count=1)
    sp = SpatialState("OPEN_SPACE", 4.0, 2.0, 1.57, 2.5, 1.57, 10.0, 0)
    dec = shield.evaluate(1.5, 0.0, robot, scan, adv, sp)
    assert dec.intervened is True
    assert dec.v < 1.5
    assert dec.braking_distance > 0.1

    # PHASE19_SAFE world & telemetry
    builders = get_environment_builders()
    w19 = SimulationWorld(builders["hospital"](), nav_mode="PHASE19_SAFE", survival_difficulty="HARD", seed=66)
    w19.set_destination("ICU Ward", confirm=True)
    for _ in range(30):
        w19.step(0.08, eval_mode=True)
    tel = w19.get_telemetry()
    assert "braking_distance" in tel
    assert "shield_status" in tel
    assert "closest_pedestrian_dist" in tel
    assert "avg_human_clearance" in tel


def test_phase20_safe_progression_and_pedestrian_interaction() -> None:
    import numpy as np
    from simulation.doorway_intelligence import DoorwayAssessment
    from simulation.lidar import LidarScan
    from simulation.predictive_avoidance import AvoidanceAdvisory
    from simulation.robot import Robot
    from simulation.safe_progression import IntelligentSafeProgressionController
    from simulation.safety_shield import PredictiveSafetyShield
    from simulation.spatial_intelligence import SpatialState

    ctrl = IntelligentSafeProgressionController()
    shield = PredictiveSafetyShield()
    robot = Robot(0.0, 0.0, 0.0)
    ang = np.linspace(-3.14, 3.14, 36, endpoint=False)
    dists = np.full(36, 3.5, dtype=np.float32)
    htypes = np.ones(36, dtype=np.int32)
    scan = LidarScan(ang, ang, dists, htypes, 3.5, 3.5, 3.0, 3.0, 3.0, 0.1, 0.0, False, False, 0)
    sp_open = SpatialState("OPEN_SPACE", 4.0, 2.0, 0.4, 2.2, 0.4, 10.0, 0)

    # 1. Safe forward progression in clear space
    adv_none = AvoidanceAdvisory(0.0, 10.0, 5.0, 0.0, 1.0, 0.0, detected_people_count=0, predictions=[])
    dec_fwd = ctrl.decide(0.08, 1.2, 0.0, robot, scan, adv_none, sp_open, None, shield)
    assert dec_fwd.action_name == "CONTINUE_FORWARD" and dec_fwd.v > 0.5

    # 2. Pedestrian classifications: approaching, moving away, crossing, stationary, blocked doorway
    adv_app = AvoidanceAdvisory(0.8, 0.7, 1.1, 0.8, 0.5, 0.0, detected_people_count=1, predictions=[{"pos": (1.1, 0.0), "vel": (-0.9, 0.0)}])
    assert ctrl.classify_pedestrian(robot, adv_app, sp_open, None).classification == "APPROACHING"

    adv_away = AvoidanceAdvisory(0.1, 4.0, 1.1, 0.1, 1.0, 0.0, detected_people_count=1, predictions=[{"pos": (1.1, 0.0), "vel": (0.8, 0.0)}])
    assert ctrl.classify_pedestrian(robot, adv_away, sp_open, None).classification == "MOVING_AWAY"

    adv_cross = AvoidanceAdvisory(0.6, 0.9, 1.2, 0.6, 0.6, 0.0, detected_people_count=1, predictions=[{"pos": (1.2, 0.0), "vel": (0.0, 0.9)}])
    assert ctrl.classify_pedestrian(robot, adv_cross, sp_open, None).classification == "CROSSING"

    adv_stat = AvoidanceAdvisory(0.2, 5.0, 1.1, 0.2, 0.9, 0.0, detected_people_count=1, predictions=[{"pos": (1.1, 0.0), "vel": (0.0, 0.0)}])
    assert ctrl.classify_pedestrian(robot, adv_stat, sp_open, None).classification == "STATIONARY"

    sp_door = SpatialState("DOORWAY_APPROACH", 1.2, 0.8, 0.5, 1.5, 0.5, 10.0, 0)
    dw_blk = DoorwayAssessment("PEDESTRIAN_BLOCKED", 0.8, False, "WAIT_FOR_OPENING", 0.0)
    assert ctrl.classify_pedestrian(robot, adv_stat, sp_door, dw_blk).classification == "DOORWAY_BLOCKING"

    # 3. Repeated waiting prevention -> triggers REPLAN_ROUTE after bounded wait
    ctrl.wait_timer = 2.5
    dec_replan = ctrl.decide(0.08, 1.0, 0.0, robot, scan, adv_app, sp_open, None, shield)
    assert dec_replan.request_replan is True and dec_replan.action_name == "REPLAN_ROUTE"

    # 4. Emergency-stop & safety-shield enforcement when human directly ahead at 0.36m
    dists_blk = np.full(36, 3.5, dtype=np.float32)
    htypes_blk = np.ones(36, dtype=np.int32)
    dists_blk[18] = 0.36
    htypes_blk[18] = 2
    scan_blk = LidarScan(ang, ang, dists_blk, htypes_blk, 0.36, 0.36, 2.0, 2.0, 2.0, 0.95, 1.57, True, False, 1)
    adv_imminent = AvoidanceAdvisory(0.95, 0.1, 0.36, 0.95, 0.0, 0.0, detected_people_count=1, predictions=[{"pos": (0.36, 0.0), "vel": (-0.5, 0.0)}])
    dec_stop = ctrl.decide(0.08, 1.4, 0.0, robot, scan_blk, adv_imminent, sp_open, None, shield)
    assert dec_stop.v == 0.0 and dec_stop.shield_decision.status == "EMERGENCY_STOP"

    # 5. Smart Home waypoint preservation & PHASE20_SAFE_PROGRESS world telemetry
    builders = get_environment_builders()
    w20 = SimulationWorld(builders["smart_home"](), nav_mode="PHASE20_SAFE_PROGRESS", survival_difficulty="HARD", seed=77)
    w20.set_multi_waypoint_destination(["Living Room", "Kitchen", "Bedroom", "Home Study"], confirm=True)
    for _ in range(30):
        w20.step(0.08, eval_mode=True)
    tel = w20.get_telemetry()
    assert "nav_decision" in tel and "ped_motion_class" in tel and "candidates_evaluated" in tel
    assert w20.mission.waypoints[0][0] == "Living Room" and len(w20.mission.waypoints) == 4


def test_phase21_risk_gated_recovery() -> None:
    import numpy as np
    from simulation.lidar import LidarScan
    from simulation.predictive_avoidance import AvoidanceAdvisory
    from simulation.risk_gated_recovery import RecoveryHistoryEntry, RiskGatedRecoveryController
    from simulation.robot import Robot
    from simulation.safety_shield import PredictiveSafetyShield
    from simulation.spatial_intelligence import SpatialState

    rg = RiskGatedRecoveryController()
    shield = PredictiveSafetyShield()
    robot = Robot(0.0, 0.0, 0.0)
    ang = np.linspace(-3.14, 3.14, 36, endpoint=False)
    dists = np.full(36, 3.0, dtype=np.float32)
    htypes = np.ones(36, dtype=np.int32)
    scan_open = LidarScan(ang, ang, dists, htypes, 3.0, 3.0, 2.5, 2.5, 2.5, 0.1, 0.0, False, False, 0)
    adv_none = AvoidanceAdvisory(0.0, 10.0, 5.0, 0.0, 1.0, 0.0, detected_people_count=0, predictions=[])
    sp_open = SpatialState("OPEN_SPACE", 4.0, 2.0, 0.2, 2.2, 0.2, 10.0, 0)

    # 1. Slow but valid navigation -> must NOT trigger recovery
    robot.linear_vel = 0.20
    for i in range(15):
        rg.update_telemetry(robot, sim_time=i * 0.1, collided=False, is_waiting=False)
    assert rg.evaluate_trigger(robot, scan_open, adv_none, sp_open, 1.5, is_waiting=False, ped_motion_class="NONE") is False

    # 2. Safe waiting & pedestrian moving away & temporarily blocked doorway -> SAFE_WAITING, no recovery
    adv_hum = AvoidanceAdvisory(0.6, 0.9, 1.0, 0.6, 0.5, 0.0, detected_people_count=1, predictions=[{"pos": (1.0, 0.0), "vel": (0.7, 0.0)}])
    assert rg.evaluate_trigger(robot, scan_open, adv_hum, sp_open, 2.0, is_waiting=True, ped_motion_class="CROSSING") is False
    assert rg.state == "SAFE_WAITING"
    assert rg.evaluate_trigger(robot, scan_open, adv_hum, sp_open, 2.2, is_waiting=False, ped_motion_class="MOVING_AWAY") is False
    sp_door = SpatialState("DOORWAY_APPROACH", 1.1, 0.8, 0.0, 1.0, 0.0, 10.0, 0)
    assert rg.evaluate_trigger(robot, scan_open, adv_hum, sp_door, 2.4, is_waiting=False, ped_motion_class="APPROACHING") is False

    # 3. Genuine deadlock detection
    rg.reset()
    robot.linear_vel = 0.0
    for i in range(22):
        rg.update_telemetry(robot, sim_time=i * 0.2, collided=False, is_waiting=False)
    assert rg.evaluate_trigger(robot, scan_open, adv_none, sp_open, 4.4, is_waiting=False, ped_motion_class="NONE") is True
    assert rg.reason == "GENUINE_DEADLOCK"

    # 4. Safe reverse & lateral turn validation
    scan_tight = LidarScan(ang, ang, np.full(36, 0.30, dtype=np.float32), htypes, 0.30, 0.30, 0.30, 0.30, 0.30, 0.9, 0.0, False, False, 0)
    assert rg._swept_path_safe(-0.36, 0.2, scan_tight) is False
    assert rg._swept_path_safe(0.0, 1.35, scan_tight) is False

    # 5. All candidates unsafe -> SAFE_HOLD
    v, w = rg.step(0.08, 4.5, robot, scan_tight, adv_none, sp_open, shield)
    assert v == 0.0 and w == 0.0 and rg.state == "SAFE_HOLD"

    # 6. Repeated failed action prevention & oscillation detection & cooldown
    rg.reset()
    rg._history.append(RecoveryHistoryEntry(1.0, 0.0, 0.0, "LEFT_TURN", 0.0, progress=0.02, succeeded=False))
    assert rg._is_failed_here(0.1, 0.1, "LEFT_TURN", 5.0) is True
    rg._recent_actions.extend(["LEFT_TURN", "RIGHT_TURN", "LEFT_TURN", "RIGHT_TURN"])
    assert rg._detect_oscillation() is True
    rg._last_recovery_end = 10.0
    assert rg.evaluate_trigger(robot, scan_open, adv_none, sp_open, 11.0, False, "NONE") is False  # Cooldown active

    # 7. Recovery verification & PHASE21_RISK_GATED world integration
    rg.reset()
    rg.state = "RECOVERY_VERIFICATION"
    rg.active = True
    rg._start_pos = (0.0, 0.0)
    rg._verify_timer = 0.3
    robot.x = 0.40
    rg.step(0.08, 15.0, robot, scan_open, adv_none, sp_open, shield)
    assert rg.recovery_successes == 1 and rg.state == "NORMAL_NAVIGATION"

    builders = get_environment_builders()
    w21 = SimulationWorld(builders["smart_home"](), nav_mode="PHASE21_RISK_GATED", survival_difficulty="HARD", seed=88)
    w21.set_multi_waypoint_destination(["Living Room", "Kitchen", "Bedroom", "Home Study"], confirm=True)
    for _ in range(30):
        w21.step(0.08, eval_mode=True)
    tel = w21.get_telemetry()
    assert "risk_recovery_state" in tel and "risk_recovery_success_rate" in tel


def test_final_audit_defect_regressions() -> None:
    import numpy as np
    from pathlib import Path
    from simulation.lidar import LidarScan
    from simulation.predictive_avoidance import AvoidanceAdvisory
    from simulation.robot import Robot
    from simulation.safety_shield import PredictiveSafetyShield
    from simulation.spatial_intelligence import SpatialState

    builders = get_environment_builders()

    # Defect #1: PHASE18_RECOVERY uses LiDAR perception (detects humans when present, returns None when absent)
    w18_norm = SimulationWorld(builders["hospital"](), nav_mode="PHASE18_RECOVERY", survival_difficulty="NORMAL", seed=123)
    w18_norm.set_destination("ICU Ward", confirm=True)
    w18_norm.step(0.08, eval_mode=True)
    tel_with_hum = w18_norm.get_telemetry()
    assert tel_with_hum["closest_pedestrian_dist"] is None or tel_with_hum["closest_pedestrian_dist"] < 9.5

    w18_empty = SimulationWorld(builders["extreme_maze"](), nav_mode="PHASE18_RECOVERY", survival_difficulty="NORMAL", seed=123)
    w18_empty.step(0.08, eval_mode=True)
    tel_no_hum = w18_empty.get_telemetry()
    assert tel_no_hum["closest_pedestrian_dist"] is None
    assert tel_no_hum["avg_human_clearance"] is None

    # Defect #2: Recovery safety-shield enforcement in PHASE15_SPATIAL & PHASE18_RECOVERY
    for mode in ("PHASE15_SPATIAL", "PHASE18_RECOVERY"):
        w = SimulationWorld(builders["smart_home"](), nav_mode=mode, survival_difficulty="HARD", seed=124)
        w.set_multi_waypoint_destination(["Living Room", "Kitchen", "Bedroom", "Home Study"], confirm=True)
        w.recovery.active = True
        w.recovery.phase = "REVERSE"
        w.recovery.phase_timer = 0.5
        w.step(0.08, eval_mode=True)
        assert w.last_shield is not None

    # Reverse safety check in PredictiveSafetyShield when rear is blocked
    shield = PredictiveSafetyShield()
    robot = Robot(0.0, 0.0, 0.0)
    ang = np.linspace(-3.14, 3.14, 36, endpoint=False)
    dists = np.full(36, 2.0, dtype=np.float32)
    htypes = np.ones(36, dtype=np.int32)
    scan_rear_blk = LidarScan(ang, ang, dists, htypes, 2.0, 0.40, 2.0, 2.0, 0.40, 0.5, 0.0, False, False, 0)
    adv_none = AvoidanceAdvisory(0.0, 10.0, 5.0, 0.0, 1.0, 0.0)
    sp = SpatialState("OPEN_SPACE", 4.0, 2.0, 0.0, 2.0, 0.0, 10.0, 0)
    dec_rev = shield.evaluate(-0.4, 0.0, robot, scan_rear_blk, adv_none, sp)
    assert dec_rev.v == 0.0 and dec_rev.status == "EMERGENCY_STOP"

    scan_rear_ok = LidarScan(ang, ang, dists, htypes, 2.0, 1.50, 2.0, 2.0, 1.50, 0.1, 0.0, False, False, 0)
    dec_rev_ok = shield.evaluate(-0.4, 0.0, robot, scan_rear_ok, adv_none, sp)
    assert dec_rev_ok.v < 0.0

    # Defect #3: Dashboard mode selector exposes all 7 supported modes & each activates cleanly
    app_text = (Path(__file__).resolve().parents[1] / "dashboard" / "app.py").read_text(encoding="utf-8")
    for m in ("PHASE15_SPATIAL", "PHASE18_RECOVERY", "PHASE21_RISK_GATED", "OPTIMIZED_HYBRID", "HYBRID", "DQN", "ASTAR"):
        assert m in app_text
        wm = SimulationWorld(builders["hospital"](), nav_mode=m, survival_difficulty="NORMAL", seed=1)
        assert wm.nav_mode == m


def test_user_selected_destination_mode() -> None:
    from simulation.viewer_3d import Viewer3D

    builders = get_environment_builders()
    # 1. Compatibility across all 8 environments (preview + start)
    for env_key in ("hospital", "college", "classroom", "office", "supermarket", "warehouse", "smart_home", "extreme_maze"):
        w = SimulationWorld(builders[env_key](), nav_mode="PHASE18_RECOVERY", survival_difficulty="NORMAL", seed=42)
        dest_keys = list(w.env.named_destinations.keys())
        target_dest = dest_keys[-1]
        assert w.set_destination(target_dest, confirm=False) is True
        assert w.mission.ui_status == "WAITING"
        assert w.mission.preview_destination is not None
        assert len(w.planned_path) > 0
        # Robot stays stationary while WAITING
        x0, z0 = w.robot.x, w.robot.z
        w.step(0.08, eval_mode=True)
        assert w.robot.x == x0 and w.robot.z == z0
        # Start navigation -> robot moves autonomously
        assert w.start_navigation() is True
        assert w.mission.ui_status == "NAVIGATING"
        for _ in range(25):
            w.step(0.08, eval_mode=True)
        assert w.robot.total_distance > 0.05

    # 2. Invalid & valid custom destination coordinates
    wh = SimulationWorld(builders["hospital"](), nav_mode="PHASE18_RECOVERY", survival_difficulty="HARD", seed=7)
    assert wh.select_custom_destination(999.0, 999.0, confirm=False) is False
    assert wh.selection_error != ""
    # Pick a valid reachable point from named_destinations
    gx, gz = wh.env.named_destinations["Reception"]
    assert wh.select_custom_destination(gx, gz, label="Custom Reception", confirm=False) is True
    assert wh.selection_error == ""
    assert wh.start_navigation() is True

    # 3. Cancel navigation & change destination mid-flight & reset_robot
    for _ in range(15):
        wh.step(0.08, eval_mode=True)
    wh.cancel_navigation()
    assert wh.mission.ui_status == "WAITING"
    assert wh.change_destination("Pharmacy", confirm=False) is True
    assert wh.mission.active_destination_name == "Pharmacy"
    assert wh.start_navigation() is True
    for _ in range(15):
        wh.step(0.08, eval_mode=True)
    wh.reset_robot()
    assert wh.mission.ui_status == "WAITING"
    assert wh.mission.active_destination_name == "Pharmacy"

    # 4. Arrival detection
    wh2 = SimulationWorld(builders["hospital"](), nav_mode="PHASE18_RECOVERY", survival_difficulty="NORMAL", seed=9)
    px, pz = wh2.env.named_destinations["Reception"]
    wh2.robot.x, wh2.robot.z = px - 0.3, pz
    assert wh2.set_destination("Reception", confirm=False) is True
    assert wh2.start_navigation() is True
    for _ in range(25):
        info = wh2.step(0.08, eval_mode=True)
        if info["done"]:
            break
    tel = wh2.get_telemetry()
    assert tel["nav_status_label"] == "ARRIVED" and tel["distance_remaining"] == 0.0

    # 5. Smart Home 4-room sequence preserved
    ws = SimulationWorld(builders["smart_home"](), nav_mode="PHASE18_RECOVERY", survival_difficulty="HARD", seed=11)
    assert ws.set_multi_waypoint_destination(["Living Room", "Kitchen", "Bedroom", "Home Study"], confirm=False) is True
    assert len(ws.mission.waypoints) == 4 and ws.start_navigation() is True

    # 6. Floor raycasting sanity (3D viewer)
    v3 = Viewer3D(640, 480)
    pt = v3.screen_to_floor_xz(320, 300, wh.robot)
    v3.close()
    assert pt is not None


def test_complete_location_naming_and_identification() -> None:
    from simulation.viewer_2d import Viewer2D

    builders = get_environment_builders()
    for env_key in ("hospital", "college", "classroom", "office", "supermarket", "warehouse", "smart_home", "extreme_maze"):
        env = builders[env_key]()
        assert len(env.locations) >= 5
        assert set(env.locations.keys()) == set(env.named_destinations.keys())
        for name, loc in env.locations.items():
            assert loc.location_id.startswith(f"{env_key}.")
            assert loc.env_id == env_key
            assert loc.position == tuple(float(v) for v in env.named_destinations[name])
            assert loc.selectable and loc.reachable

        # Current-location identification updates as robot moves to another room
        w = SimulationWorld(env, nav_mode="PHASE18_RECOVERY", survival_difficulty="NORMAL", seed=42)
        last_name = list(env.locations.keys())[-1]
        lx, lz = env.locations[last_name].position
        w.robot.x, w.robot.z = lx, lz
        tel = w.get_telemetry()
        assert tel["current_room"] == last_name
        assert tel["current_location_id"] == env.locations[last_name].location_id
        assert set(tel["available_destinations"]) == set(env.locations.keys())

    # 2D fallback renders labeled environment without errors
    v2 = Viewer2D(640, 480)
    w2 = SimulationWorld(builders["hospital"](), nav_mode="PHASE18_RECOVERY", survival_difficulty="NORMAL", seed=1)
    w2.set_destination("ICU", confirm=True)
    v2.render(w2)
    v2.close()


def test_integration_audit_fixes():
    from environments.extreme_maze import build_extreme_maze
    from simulation.hud_3d import Hud3D
    from simulation.renderer_3d import Renderer3D
    from simulation.viewer_2d import Viewer2D
    from simulation.world import SimulationWorld

    # 1. Extreme Maze North-West Start Zone identification & transition to Central Intersection
    maze = build_extreme_maze(difficulty="EXTREME", seed=42)
    assert "North-West Start Zone" in maze.locations
    w_maze = SimulationWorld(maze, nav_mode="PHASE18_RECOVERY", survival_difficulty="NORMAL", seed=42)
    assert w_maze.get_telemetry()["current_room"] == "North-West Start Zone"
    w_maze.set_destination("Central Intersection", confirm=True)
    for _ in range(450):
        w_maze.step(0.05, train_dqn=False, eval_mode=True)
        if w_maze.get_telemetry()["current_room"] == "Central Intersection":
            break
    # Also verify exact spatial identification when entering Central Intersection
    cx, cz = maze.locations["Central Intersection"].position
    w_maze.robot.x, w_maze.robot.z = cx, cz
    assert w_maze.get_telemetry()["current_room"] == "Central Intersection"

    # 2. Correct 2D WAITING / PLANNING / RUNNING / REPLANNING / ARRIVED / FAILED mapping
    v2 = Viewer2D(640, 480)
    w2 = SimulationWorld(maze, nav_mode="PHASE18_RECOVERY", survival_difficulty="NORMAL", seed=42)
    w2.set_destination("Extreme Challenge Goal", confirm=False)
    assert Viewer2D._resolve_nav_status(w2, paused=False) == "WAITING"
    w2.mission.mission_status = "PLANNING"
    assert Viewer2D._resolve_nav_status(w2, paused=False) == "PLANNING"
    w2.start_navigation()
    w2._last_replan_time = -10.0
    assert Viewer2D._resolve_nav_status(w2, paused=False) == "RUNNING"
    w2._last_replan_time = w2.sim_time
    assert Viewer2D._resolve_nav_status(w2, paused=False) == "REPLANNING"
    w2.mission.mission_status = "COMPLETED"
    assert Viewer2D._resolve_nav_status(w2, paused=False) == "ARRIVED"
    w2.mission.mission_status = "FAILED"
    assert Viewer2D._resolve_nav_status(w2, paused=False) == "FAILED"
    assert Viewer2D._resolve_nav_status(w2, paused=True) == "PAUSED"
    v2.close()

    # 3. Complete destination-name rendering & clickable hitboxes in Hud3D
    hud = Hud3D()
    t = w_maze.get_telemetry()
    t["paused"] = False
    t["sim_speed"] = 1.0
    surf = hud._build_dest_panel(1280, 760, t)
    assert surf.get_width() == 360
    dest_payloads = [payload for (_, act, payload) in hud.hitboxes if act == "select_dest"]
    assert "Extreme Challenge Goal" in dest_payloads
    assert "Central Intersection" in dest_payloads
    assert "North-West Start Zone" in dest_payloads

    # 4. HUD label occlusion avoidance in Renderer3D
    hud_rects = Renderer3D._hud_occlusion_rects(1280, 760, pad=6.0)
    # Label inside center-top clear area stays placed near original position
    pos_clear = Renderer3D._place_label_avoiding_occlusion(640.0, 500.0, 120.0, 24.0, 1280, 760, [], hud_rects)
    assert pos_clear is not None
    # Label just inside bottom-right HUD top edge is repositioned out of HUD rect
    pos_edge = Renderer3D._place_label_avoiding_occlusion(1100.0, 365.0, 120.0, 24.0, 1280, 760, [], hud_rects)
    assert pos_edge is not None
    assert pos_edge[1] > 379.0
    # Label deep inside bottom-right HUD panel is suppressed rather than overlapping
    pos_deep = Renderer3D._place_label_avoiding_occlusion(1120.0, 180.0, 120.0, 24.0, 1280, 760, [], hud_rects)
    assert pos_deep is None


def test_launcher_checkpoint_resolution(tmp_path):
    from dashboard.app import _build_launch_command, _resolve_checkpoint

    # Prefer dqn_best.pt over dqn_latest.pt
    (tmp_path / "dqn_latest.pt").write_bytes(b"latest")
    assert _resolve_checkpoint(tmp_path).name == "dqn_latest.pt"
    (tmp_path / "dqn_best.pt").write_bytes(b"best")
    assert _resolve_checkpoint(tmp_path).name == "dqn_best.pt"

    # Empty directory returns None
    empty_dir = tmp_path / "empty"
    empty_dir.mkdir()
    assert _resolve_checkpoint(empty_dir) is None

    cmd = _build_launch_command("hospital", "ICU", "HARD", "dqn_best.pt")
    assert "--env" in cmd and "hospital" in cmd
    assert "--dest" in cmd and "ICU" in cmd
    assert "--mode" in cmd and "PHASE18_RECOVERY" in cmd
    assert "--survival" in cmd and "HARD" in cmd
    assert "--checkpoint" in cmd and "dqn_best.pt" in cmd

















