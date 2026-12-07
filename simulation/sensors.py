"""
Multi-Sensor Fusion & Ground-Truth Semantic Perception Layer for AIRA-NAV.

Explicitly separates:
1. Raw 360-degree LiDAR & ultrasonic distance measurements (geometry only).
2. Simulation ground-truth semantic object classification (humans, dynamic
   obstacles, doors) within sensor range.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Iterable, List, Tuple

import config
from simulation.lidar import LidarScan, LidarSensor
from simulation.obstacles import Obstacle
from simulation.robot import Robot


@dataclass
class SemanticObject:
    obj_id: str
    obj_type: str  # "human", "dynamic_obstacle", "door"
    name: str
    x: float
    z: float
    vx: float
    vz: float
    distance: float


@dataclass
class SensorReading:
    lidar: LidarScan
    ultrasonic_front: float
    ultrasonic_left: float
    ultrasonic_right: float
    ultrasonic_rear: float
    linear_vel: float
    angular_vel: float
    battery: float
    status_label: str
    semantic_objects: List[SemanticObject] = field(default_factory=list)
    nearby_humans_count: int = 0
    nearby_dynamic_obs_count: int = 0


class SensorSuite:
    """Fuses 360-degree LiDAR, ultrasonics, and semantic ground-truth perception."""

    def __init__(self) -> None:
        self.lidar = LidarSensor(config.LIDAR_NUM_RAYS, config.LIDAR_MAX_RANGE)

    def read(
        self,
        robot: Robot,
        obstacles: List[Obstacle],
        humans: Iterable[object],
        bounds: Tuple[float, float, float, float],
    ) -> SensorReading:
        scan = self.lidar.scan(robot, obstacles, humans, bounds)
        u_max = config.ULTRASONIC_RANGE
        u_f = min(u_max, scan.front_min)
        u_l = min(u_max, scan.left_min)
        u_r = min(u_max, scan.right_min)
        u_b = min(u_max, scan.rear_min)

        if scan.min_distance < config.LIDAR_CAUTION_DIST:
            status = "DANGER"
        elif scan.min_distance < config.LIDAR_SAFE_DIST:
            status = "CAUTION"
        else:
            status = "CLEAR"

        # Semantic ground-truth perception within LiDAR range
        sem_objs: List[SemanticObject] = []
        human_cnt = 0
        dyn_cnt = 0
        for h in humans:
            hx = getattr(h, "x", 0.0)
            hz = getattr(h, "z", 0.0)
            d = math.hypot(hx - robot.x, hz - robot.z)
            if d <= config.LIDAR_MAX_RANGE:
                human_cnt += 1
                sem_objs.append(
                    SemanticObject(
                        obj_id=getattr(h, "agent_id", "human"),
                        obj_type="human",
                        name=getattr(h, "name", "Human"),
                        x=hx,
                        z=hz,
                        vx=getattr(h, "vx", 0.0),
                        vz=getattr(h, "vz", 0.0),
                        distance=d,
                    )
                )

        for obs in obstacles:
            if not (obs.is_dynamic or obs.is_door):
                continue
            d = math.hypot(obs.x - robot.x, obs.z - robot.z)
            if d <= config.LIDAR_MAX_RANGE:
                dyn_cnt += 1
                sem_objs.append(
                    SemanticObject(
                        obj_id=obs.obs_id,
                        obj_type="door" if obs.is_door else "dynamic_obstacle",
                        name=obs.name,
                        x=obs.x,
                        z=obs.z,
                        vx=obs.vx,
                        vz=obs.vz,
                        distance=d,
                    )
                )

        return SensorReading(
            lidar=scan,
            ultrasonic_front=u_f,
            ultrasonic_left=u_l,
            ultrasonic_right=u_r,
            ultrasonic_rear=u_b,
            linear_vel=robot.linear_vel,
            angular_vel=robot.angular_vel,
            battery=robot.battery,
            status_label=status,
            semantic_objects=sem_objs,
            nearby_humans_count=human_cnt,
            nearby_dynamic_obs_count=dyn_cnt,
        )
