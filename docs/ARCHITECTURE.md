# AIRA-NAV System Architecture

## 1. High-Level Control Loop
`SimulationWorld.step(dt)` (`simulation/world.py`) executes the closed-loop robotics pipeline at each simulation tick:

1. **Dynamic World Update**: Advances dynamic obstacles (`simulation/obstacles.py`), walking pedestrian agents (`simulation/human_agents.py`), and Live Survival layout events (`simulation/live_survival.py`).
2. **Sensor Acquisition**: `SensorSuite` (`simulation/sensors.py`) generates a 36-ray 360° `LidarScan` (`simulation/lidar.py`) with per-ray hit types (`free`, `static`, `dynamic_obs`, `human`).
3. **Spatial & Pedestrian Perception**:
   - `SpatialIntelligence` (`simulation/spatial_intelligence.py`) classifies local topology (`OPEN_SPACE`, `NARROW_CORRIDOR`, `DOORWAY_APPROACH`, `BLOCKED_PASSAGE`, etc.) and updates the dynamic occupancy grid.
   - `DoorwayIntelligence` (`simulation/doorway_intelligence.py`) evaluates doorway traversability.
   - `PredictiveAvoidance.evaluate_from_lidar(...)` (`simulation/predictive_avoidance.py`) tracks dynamic clusters purely from LiDAR hits and estimates TTC and collision risk.
4. **Decision & Control**:
   - **RL Policy**: `DuelingDoubleDQNAgent` (`ai/dqn_agent.py`, `ai/neural_network.py`) takes a 48D state vector and outputs one of 7 discrete differential-drive actions plus confidence.
   - **Global Path Planning**: `PathPlanner` (`simulation/path_planning.py`) computes A* / Dijkstra routes and `MissionPlanner` (`simulation/mission_planner.py`) manages single and multi-waypoint missions (including Smart Home's 4-room sequence).
   - **Controller Modes**:
     - `PHASE18_RECOVERY` *(default)*: Confidence-aware hybrid DQN/A* navigation with recovery-history anti-loop intelligence (`simulation/recovery_controller.py`) and safety-shielded recovery.
     - `PHASE15_SPATIAL`: Spatial topology & gap-negotiation controller.
     - `PHASE21_RISK_GATED`: Integrates `IntelligentSafeProgressionController` (`simulation/safe_progression.py`) and the 8-state `RiskGatedRecoveryController` (`simulation/risk_gated_recovery.py`).
5. **Safety Validation**: `PredictiveSafetyShield` (`simulation/safety_shield.py`) performs multi-horizon rollout (`0.18s–0.95s`), braking-distance speed clamping, rear-clearance reverse gating, and human-priority clearance checks.
6. **Physics & Telemetry**: `Robot.step(dt)` (`simulation/robot.py`) integrates differential-drive kinematics, `collision.py` resolves contacts and near misses, and `hud_3d.py` / `viewer_2d.py` / `dashboard/app.py` expose runtime telemetry.

## 2. AI Training Pipeline (`ai/`, `training/`)
- **State Space (`48D`)**: 36 normalized LiDAR rays + robot speed, angular velocity, goal distance, goal heading error, progress delta, revisit density, dead-end flag, predictive risk, and local clearances.
- **Action Space (`7`)**: Forward, soft left/right, sharp left/right, reverse, and brake.
- **Replay & Curriculum**: `PrioritizedReplayBuffer` (`ai/prioritized_replay.py` SumTree) + `CurriculumManager` (`ai/curriculum_learning.py`, 4 stages) + `reward_system.py`.
