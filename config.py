"""
AIRA-NAV Global Configuration.

Centralizes physical constants, rendering parameters, sensor specifications,
reinforcement-learning hyperparameters, hybrid navigation thresholds, and
survival-mode presets.
"""

from pathlib import Path

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
TRAINING_DIR = BASE_DIR / "training"
RESULTS_DIR = BASE_DIR / "results"
ASSETS_DIR = BASE_DIR / "assets"
TEXTURES_DIR = ASSETS_DIR / "textures"
MODELS_DIR = ASSETS_DIR / "models"
ENV_ASSETS_DIR = ASSETS_DIR / "environments"
DOCUMENTATION_DIR = BASE_DIR / "documentation"
BACKUPS_DIR = BASE_DIR / "backups"

for _d in (
    CHECKPOINTS_DIR,
    TRAINING_DIR,
    RESULTS_DIR,
    TEXTURES_DIR,
    MODELS_DIR,
    ENV_ASSETS_DIR,
    DOCUMENTATION_DIR,
    BACKUPS_DIR,
):
    _d.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# Display & PyOpenGL Rendering
# ---------------------------------------------------------------------------
WINDOW_WIDTH = 1280
WINDOW_HEIGHT = 720
TARGET_FPS = 60
FOV = 55.0
NEAR_PLANE = 0.15
FAR_PLANE = 140.0
ENABLE_SHADOWS = True
ENABLE_FRUSTUM_CULLING = True

# ---------------------------------------------------------------------------
# Robot Physical & Kinematic Parameters (metric: meters, seconds, radians)
# Visual model and collision geometry share these exact dimensions.
# ---------------------------------------------------------------------------
ROBOT_RADIUS = 0.34
ROBOT_CHASSIS_LENGTH = 0.56
ROBOT_CHASSIS_WIDTH = 0.44
ROBOT_CHASSIS_HEIGHT = 0.18
ROBOT_WHEEL_BASE = 0.46
ROBOT_WHEEL_RADIUS = 0.10
ROBOT_WHEEL_WIDTH = 0.055
ROBOT_CASTER_RADIUS = 0.04
ROBOT_LIDAR_HEIGHT = 0.34

ROBOT_MAX_LINEAR_VEL = 1.80
ROBOT_MAX_REVERSE_VEL = -0.65
ROBOT_MAX_ANGULAR_VEL = 2.60
ROBOT_LINEAR_ACCEL = 3.50
ROBOT_LINEAR_DECEL = 4.50
ROBOT_EMERGENCY_DECEL = 9.00
ROBOT_ANGULAR_ACCEL = 6.50

# ---------------------------------------------------------------------------
# 360-Degree LiDAR & Sensors
# ---------------------------------------------------------------------------
LIDAR_NUM_RAYS = 36
LIDAR_MAX_RANGE = 10.0
LIDAR_MIN_RANGE = 0.15
LIDAR_SAFE_DIST = 2.0
LIDAR_CAUTION_DIST = 1.0
ULTRASONIC_RANGE = 1.8

# ---------------------------------------------------------------------------
# Reinforcement Learning (Dueling Double DQN + PER)
# ---------------------------------------------------------------------------
STATE_DIM = 48
ACTION_DIM = 7  # Forward, Fwd-Left, Fwd-Right, Turn-Left, Turn-Right, Reverse, Brake

ACTION_NAMES = (
    "FORWARD",
    "FWD_LEFT",
    "FWD_RIGHT",
    "TURN_LEFT",
    "TURN_RIGHT",
    "REVERSE",
    "BRAKE",
)

HIDDEN_DIMS = (256, 256, 128)
LEARNING_RATE = 3e-4
GAMMA = 0.99
BATCH_SIZE = 64
REPLAY_CAPACITY = 100_000
PER_ALPHA = 0.6
PER_BETA_START = 0.4
PER_BETA_END = 1.0
PER_BETA_FRAMES = 50_000
TARGET_UPDATE_TAU = 0.005
EPSILON_START = 1.0
EPSILON_END = 0.05
EPSILON_DECAY = 0.992

# ---------------------------------------------------------------------------
# Hybrid Navigation & Autonomous Recovery
# ---------------------------------------------------------------------------
HYBRID_CONFIDENCE_THRESHOLD = 0.35
PLANNER_CELL_SIZE = 0.40
STAGNATION_WINDOW_SEC = 2.8
STAGNATION_MIN_PROGRESS = 0.18
OSCILLATION_HISTORY_LEN = 12
RECOVERY_REVERSE_SEC = 0.75
RECOVERY_TURN_SEC = 0.85

# ---------------------------------------------------------------------------
# Predictive Human Avoidance
# ---------------------------------------------------------------------------
PREDICTION_HORIZON_SEC = 2.5
HUMAN_PERSONAL_SPACE = 0.75
TTC_CRITICAL_SEC = 1.2
TTC_CAUTION_SEC = 2.5

# ---------------------------------------------------------------------------
# Live Survival Mode Presets
# ---------------------------------------------------------------------------
SURVIVAL_PRESETS = {
    "NORMAL": {
        "human_count": 6,
        "human_speed_range": (0.6, 1.1),
        "dynamic_obstacles": 2,
        "blockage_interval": 0.0,
        "description": "Standard dynamic environment with moderate pedestrian traffic.",
    },
    "HARD": {
        "human_count": 10,
        "human_speed_range": (0.8, 1.4),
        "dynamic_obstacles": 4,
        "blockage_interval": 18.0,
        "description": "Moving people, dynamic obstacles, moderate crowd density.",
    },
    "EXTREME": {
        "human_count": 16,
        "human_speed_range": (1.0, 1.8),
        "dynamic_obstacles": 7,
        "blockage_interval": 11.0,
        "description": "Increased population, faster agents, frequent temporary blockages.",
    },
    "NIGHTMARE": {
        "human_count": 24,
        "human_speed_range": (1.2, 2.2),
        "dynamic_obstacles": 11,
        "blockage_interval": 6.5,
        "description": "High crowd density, rapid obstacle changes, unexpected blockages.",
    },
}

# ---------------------------------------------------------------------------
# Environments
# ---------------------------------------------------------------------------
ENVIRONMENT_NAMES = (
    "hospital",
    "college",
    "classroom",
    "office",
    "supermarket",
    "warehouse",
    "smart_home",
    "extreme_maze",
)

ENVIRONMENT_LABELS = {
    "hospital": "Level 1 - Hospital",
    "college": "Level 2 - College Campus",
    "classroom": "Level 3 - Classroom",
    "office": "Level 4 - Modern Office",
    "supermarket": "Level 5 - Supermarket",
    "warehouse": "Level 6 - Warehouse",
    "smart_home": "Level 7 - Smart Home",
    "extreme_maze": "AIRA-NAV EXTREME AUTONOMOUS CHALLENGE",
}
