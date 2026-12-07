# AIRA-NAV — Adaptive Intelligence & Reinforcement-based Autonomous Navigation System

[![Python 3.13](https://img.shields.io/badge/Python-3.13-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Dueling%20Double%20DQN-ee4c2c.svg)](https://pytorch.org/)
[![Tests](https://img.shields.io/badge/pytest-51%20passing-brightgreen.svg)](tests/)

**AIRA-NAV** is a 3D autonomous robotics simulation and reinforcement-learning navigation system built in Python with **PyTorch**, **Pygame**, **PyOpenGL**, **NumPy**, **SciPy**, and **Streamlit**. Users launch the game-style mission launcher, pick one of eight 3D environments, select a named destination and difficulty, press **START ROBOT**, and watch the AI-controlled differential-drive robot navigate autonomously using onboard 36-ray LiDAR perception.

> **Disclaimer**: AIRA-NAV is a software simulation testbed. It is **not** a physically validated or safety-certified autonomous robot, and does **not** guarantee collision-free operation in real-world deployments.

---

## 1. Project Objectives
- Combine **48-dimensional Dueling Double DQN** reinforcement learning with **A\* / Dijkstra hybrid planning**, **adaptive recovery**, and **predictive safety filtering**.
- Navigate complex indoor environments using **sensor-derived 360° LiDAR perception** rather than ground-truth obstacle coordinates.
- Deliver an interactive **game-style mission launcher** (`dashboard/app.py`) paired with a **native PyOpenGL 3D simulation** (`main.py`) and minimal HUD.

---

## 2. Main Features
- **Game-Style Mission Launcher** (`dashboard/app.py`): Jet Black (`#0A0A0A`), Cerulean Blue (`#007BA7`), and Neon Rose (`#FF2095`) interface for Main Menu → Environment Selection → Mission Briefing → `START ROBOT` launch.
- **User-Selected Destination Mode**: Select any named room/zone in the launcher or 3D HUD, or right-click any reachable floor point, while keeping the robot stationary until navigation is confirmed.
- **Centralized Location Naming & 3D/2D Labels**: In-world projected labels (`[HERE]`, `[GOAL]`) with HUD occlusion avoidance and real-time current-location tracking.
- **8 Real-Time 3D Environments**: `hospital`, `college`, `classroom`, `office`, `supermarket`, `warehouse`, `smart_home`, and procedural `extreme_maze`.
- **Default `PHASE18_RECOVERY` Navigation Pipeline**: Balances mission progression, doorway traversal, adaptive recovery, and collision avoidance across `NORMAL`, `HARD`, `EXTREME`, and `NIGHTMARE` Live Survival modes.
- **58–61 FPS PyOpenGL 3D Renderer + 2D Pygame Fallback**: Planar shadows, procedural floor/wall textures, 360° LiDAR beams, planned/replanned routes, and minimal game HUD (`START`, `PAUSE`, `RESUME`, `RESET`, `CHANGE DEST`, `EXIT`).

---

## 3. Game Interface & Gameplay Showcase

| Main Game Menu | Environment Selection |
| :---: | :---: |
| ![Main Game Menu](results/game_interface_showcase/01_main_menu.png) | ![Environment Selection](results/game_interface_showcase/02_environment_selection.png) |

| Destination Briefing | Hospital 3D Gameplay |
| :---: | :---: |
| ![Destination Selection](results/game_interface_showcase/03_destination_selection.png) | ![Hospital Gameplay](results/game_interface_showcase/04_hospital_gameplay.png) |

| College Campus | Warehouse |
| :---: | :---: |
| ![College Gameplay](results/game_interface_showcase/05_college_gameplay.png) | ![Warehouse Gameplay](results/game_interface_showcase/09_warehouse_gameplay.png) |

| Smart Home | Extreme Maze |
| :---: | :---: |
| ![Smart Home Gameplay](results/game_interface_showcase/10_smart_home_gameplay.png) | ![Extreme Maze Gameplay](results/game_interface_showcase/11_extreme_maze_gameplay.png) |

| Active Autonomous Navigation |
| :---: |
| ![Robot Navigating](results/game_interface_showcase/12_robot_navigating.png) |

---

## 4. Eight Navigation Environments
1. **Hospital** (`hospital`): 9 named zones (`Reception`, `Waiting Area`, `Patient Room A`, `ICU`, `Nurse Station`, `Emergency Dept`, `Pharmacy`, `Patient Room B`, `Medical Storage`).
2. **College Campus** (`college`): 7 named zones (`Main Entrance`, `Lecture Hall`, `Robotics Lab`, `Dean Office`, `Central Library`, `Student Plaza`, `East Walkway`).
3. **Classroom** (`classroom`): 6 named zones (`Teacher Podium`, `Front Left Aisle`, `Center Aisle`, `Back Row`, `East Cupboard`, `Back Right Corner`).
4. **Modern Office** (`office`): 7 named zones (`Reception`, `Workstation North`, `Workstation South`, `Meeting Room A`, `Meeting Room B`, `Break Lounge`, `East Corridor`).
5. **Supermarket** (`supermarket`): 6 named zones (`Entrance`, `Dairy Section`, `Frozen Foods`, `Aisle 2`, `Produce East`, `Checkout Lane`).
6. **Warehouse** (`warehouse`): 6 named zones (`Dispatch Desk`, `Rack Aisle North`, `Rack Aisle South`, `East Staging`, `Loading Bay`, `Freight Gate`).
7. **Smart Home** (`smart_home`): 6 named zones (`Hallway`, `Living Room`, `Kitchen`, `Dining Area`, `Bedroom`, `Home Study`) + 4-room sequential mission.
8. **Extreme Maze** (`extreme_maze`): 6 named zones (`North-West Start Zone`, `Extreme Challenge Goal`, `Central Intersection`, `North-East Sector`, `South-West Sector`, `East Approach`).

---

## 5. AI & Robotics Architecture
See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the full control-loop breakdown.
- **Dueling Double DQN** (`ai/dqn_agent.py`, `ai/neural_network.py`): 48-dimensional state vector (`STATE_DIM=48`), 7 discrete motion actions (`ACTION_DIM=7`), separate value $V(s)$ and advantage $A(s, a)$ streams with `LayerNorm`.
- **Prioritized Experience Replay** (`ai/prioritized_replay.py`): SumTree replay buffer prioritizing high-TD-error transitions alongside uniform replay (`ai/replay_buffer.py`).
- **Curriculum Learning** (`ai/curriculum_learning.py`): 4-stage progressive difficulty training across indoor layouts.
- **36-Ray 360° LiDAR Perception** (`simulation/lidar.py`, `simulation/sensors.py`): Classifies static, dynamic obstacle, and human hits; feeds `SpatialIntelligence` (`simulation/spatial_intelligence.py`), `DoorwayIntelligence` (`simulation/doorway_intelligence.py`), and `PredictiveAvoidance` (`simulation/predictive_avoidance.py`) via `evaluate_from_lidar(...)`.
- **Hybrid Planning & Dynamic Replanning** (`simulation/planner.py`, `simulation/mission_planner.py`): Global A\* / Dijkstra pathing combined with local DQN control and obstacle-triggered replanning.
- **Recovery Controller & Predictive Safety Shield** (`simulation/recovery_controller.py`, `simulation/safety_shield.py`): `PHASE18_RECOVERY` tracks failed maneuvers and progress deltas to prevent oscillation loops, while `PredictiveSafetyShield` enforces braking-distance limits, rear-clearance reverse gating, and human-priority clearance.

---

## 6. Technology Stack & Folder Structure
**Stack**: Python 3.13 · PyTorch · Pygame · PyOpenGL · NumPy · SciPy · Pillow · Streamlit · pytest

```text
AIRA-NAV/
├── ai/                  # Dueling Double DQN, PER, Curriculum Learning, ModelManager
├── checkpoints/         # Trained weights (dqn_best.pt, dqn_latest.pt) & metadata JSON
├── dashboard/           # Game-style Streamlit mission launcher (app.py)
├── docs/                # Architecture documentation & images
├── environments/        # 8 environment builders + centralized LocationRecord metadata
├── results/             # Evaluation JSONs & game_interface_showcase/ screenshots
├── simulation/          # World loop, LiDAR, safety shield, recovery, 3D/2D renderers & HUD
├── tests/               # 51 automated tests (test_foundation.py, test_full_system.py)
├── training/            # DQN training & phase evaluation scripts
├── config.py            # Global simulation, AI, LiDAR, and reward constants
├── main.py              # Native 3D / 2D simulation entry point & CLI
└── requirements.txt     # Python package dependencies
```

---

## 7. Installation
```bash
cd AIRA-NAV
pip install -r requirements.txt
```

---

## 8. Running the Game & CLI Options

### Launch the Game-Style Mission Launcher
```bash
streamlit run dashboard/app.py
```
Select an environment → choose a named destination and difficulty (`NORMAL`, `HARD`, `EXTREME`, `NIGHTMARE`) → click **START ROBOT** (automatically loads `checkpoints/dqn_best.pt`, falling back to `checkpoints/dqn_latest.pt`).

### Launch the Native 3D Simulation Directly
```bash
# Interactive 3D simulation (default PHASE18_RECOVERY)
python main.py --env hospital --dest "ICU" --checkpoint dqn_best.pt

# Start in User-Selected Destination Mode (waits for START ROBOT)
python main.py --env hospital --select-dest --checkpoint dqn_best.pt

# Extreme Maze Challenge
python main.py --challenge --select-dest --checkpoint dqn_best.pt

# 2D Pygame fallback viewer
python main.py --env warehouse --view-2d --checkpoint dqn_best.pt
```

### CLI Options (`main.py`)
| Flag | Description |
| :--- | :--- |
| `--env` | Environment key (`hospital`, `college`, `classroom`, `office`, `supermarket`, `warehouse`, `smart_home`, `extreme_maze`) |
| `--dest` | Named destination inside the selected environment |
| `--select-dest` | Start in User-Selected Destination Mode (`WAITING` until **START ROBOT** / `Enter`) |
| `--mode` | Controller mode (default `PHASE18_RECOVERY`; also `PHASE15_SPATIAL`, `PHASE21_RISK_GATED`, `HYBRID`, `DQN`, `ASTAR`, `EXPLORE`, etc.) |
| `--survival` | Difficulty preset: `NORMAL`, `HARD`, `EXTREME`, `NIGHTMARE` |
| `--live-challenge` | Launch a Live Survival preset (`hospital`, `smart_home`, etc.) |
| `--challenge` | Launch `extreme_maze` at `EXTREME` difficulty |
| `--difficulty` | Procedural maze difficulty (`EASY`, `MEDIUM`, `HARD`, `EXTREME`) |
| `--seed` | Procedural seed (default `42`) |
| `--checkpoint` | Checkpoint filename in `checkpoints/` (e.g. `dqn_best.pt` or `dqn_latest.pt`) |
| `--view-2d` | Launch 2D Pygame fallback viewer instead of PyOpenGL 3D |
| `--explore` | Launch autonomous frontier exploration mode |
| `--demo-frames` | Run `N` frames then exit (`0` = interactive) |
| `--screenshot` | Save screenshot path on final demo frame |

---

## 9. Training, Checkpoints & Automated Testing
- **Checkpoints**: `checkpoints/dqn_best.pt` (episode `89`, `rolling_success_rate=1.0`, `inference_ms=0.72`) and `checkpoints/dqn_latest.pt`.
- **Train DQN**:
  ```bash
  python training/train_dqn.py --episodes 60 --env hospital
  ```
- **Run Complete Automated Test Suite (51 tests)**:
  ```bash
  pytest tests/ -v
  ```

---

## 10. Verified AI Benchmark Results
Results from live execution of `python training/evaluate_phase21.py` (saved in `results/phase21_results.json`; peak RAM `59.1 MB`):

| Benchmark | `PHASE18_RECOVERY` *(Default)* | `PHASE21_RISK_GATED` |
| :--- | :--- | :--- |
| **Tier `NORMAL`** | `SR=0.81`, `0Col=0.62`, `HCol=0.00`, `RCol=0.05` | `SR=0.67`, `0Col=0.67`, `HCol=0.00`, `RCol=0.00` |
| **Tier `HARD`** | `SR=0.91`, `0Col=0.86`, `HCol=0.14`, `RCol=0.05` | `SR=0.52`, `0Col=0.48`, `HCol=0.29`, `RCol=0.10` |
| **Tier `EXTREME`** | `SR=0.57`, `0Col=0.38`, `HCol=0.24`, `RCol=0.05` | `SR=0.48`, `0Col=0.29`, `HCol=0.62`, `RCol=0.05` |
| **Tier `NIGHTMARE`** | `SR=0.38`, `0Col=0.24`, `HCol=1.48`, `RCol=0.76` | `SR=0.29`, `0Col=0.10`, `HCol=1.38`, `RCol=0.10` |
| **Smart Home `HARD` (`N=50`)** | `SR=0.42`, `0Col=0.10`, `HCol=0.72`, `WPs=3.1/4` | `SR=0.02`, `0Col=0.00`, `HCol=0.66`, `WPs=1.92/4` |
| **`NIGHTMARE` Ped (`N=30`)** | `SR=0.50`, `0Col=0.30`, `HCol=2.33`, `RCol=1.23` | `SR=0.30`, `0Col=0.23`, `HCol=2.30`, `RCol=0.47` |
| **Recovery Stress (`N=50`)** | `SR=0.42`, `0Col=0.38`, `RCol=0.38`, `Succ=0.41` | `SR=0.26`, `0Col=0.16`, `RCol=0.16`, `Succ=0.50` |

> Note: Running `python training/evaluate_benchmarks.py --trials 10` exceeded a `120s` execution timeout during release auditing; previously saved comparative results are stored in `results/benchmark_results.json` and `results/final_verification_results.json`.

---

## 11. Known Limitations
- Dense `NIGHTMARE` pedestrian crowds (`HCol=1.48–2.33`) and narrow `Smart Home HARD` doorways (`SR=0.42`) remain challenging under purely sensor-derived LiDAR tracking.
- In-game `PAUSE`, `RESUME`, `RESET`, `CHANGE DEST`, and `EXIT` controls operate inside the native PyOpenGL window, while Streamlit serves as the pre-mission launcher and subprocess controller.
- `Hud3D` destination grid displays up to 10 destinations per environment (covering all current environments, max 9 in `hospital`).

---

## 12. Contributing
See [CONTRIBUTING.md](CONTRIBUTING.md).
#   A I R A - N A V  
 