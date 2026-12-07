"""
Level 1 - Hospital Environment for AIRA-NAV.

Zones:
- Reception & Waiting Area
- Patient Room A & Patient Room B
- ICU
- Emergency Department
- Nurse Station
- Pharmacy & Medical Storage

Obstacles: Hospital beds, stretchers, IV stands, medical trolleys (dynamic),
wheelchairs, counters, benches, pharmacy racks.
Human Agents: Doctors, nurses, and moving patients.
"""

from __future__ import annotations

from typing import List

from environments.base_env import EnvironmentSpec
from simulation.obstacles import Obstacle


def _wall(obs_id: str, x: float, z: float, w: float, d: float, h: float = 2.6) -> Obstacle:
    return Obstacle(
        obs_id=obs_id,
        name="Hospital Wall",
        category="wall",
        x=x,
        z=z,
        width=w,
        depth=d,
        height=h,
        color=(0.86, 0.90, 0.93),
        accent_color=(0.55, 0.65, 0.72),
        texture="wall",
    )


def build_hospital() -> EnvironmentSpec:
    bounds = (-14.0, 14.0, -11.0, 11.0)
    obstacles: List[Obstacle] = [
        # Perimeter walls
        _wall("h_n", 0.0, -10.8, 28.0, 0.4),
        _wall("h_s", 0.0, 10.8, 28.0, 0.4),
        _wall("h_w", -13.8, 0.0, 0.4, 22.0),
        _wall("h_e", 13.8, 0.0, 0.4, 22.0),

        # North Wing partitions (Reception | Patient Room A | ICU) with wide doorways
        _wall("h_nw1", -4.5, -7.2, 0.28, 6.8),
        _wall("h_nw2", 4.5, -7.2, 0.28, 6.8),
        _wall("h_nf_l", -11.0, -3.6, 5.4, 0.28),
        _wall("h_nf_m1", -2.2, -3.6, 4.4, 0.28),
        _wall("h_nf_m2", 3.2, -3.6, 2.4, 0.28),
        _wall("h_nf_r", 11.0, -3.6, 5.4, 0.28),

        # South Wing partitions (Emergency | Pharmacy | Medical Storage & Patient Room B)
        _wall("h_sw1", -4.5, 7.2, 0.28, 6.8),
        _wall("h_sw2", 4.5, 7.2, 0.28, 6.8),
        _wall("h_sf_l", -11.0, 3.6, 5.4, 0.28),
        _wall("h_sf_m1", -2.2, 3.6, 4.4, 0.28),
        _wall("h_sf_m2", 3.2, 3.6, 2.4, 0.28),
        _wall("h_sf_r", 11.0, 3.6, 5.4, 0.28),

        # Reception Desk & Waiting Area (North-West)
        Obstacle("h_rec_desk", "Reception Desk", "counter", -10.2, -8.2, 3.2, 0.9, 1.05,
                 color=(0.32, 0.56, 0.74), accent_color=(0.22, 0.26, 0.32)),
        Obstacle("h_wait_b1", "Waiting Bench 1", "bench", -7.2, -6.2, 2.0, 0.65, 0.85,
                 color=(0.26, 0.52, 0.76), accent_color=(0.20, 0.25, 0.30)),
        Obstacle("h_wait_b2", "Waiting Bench 2", "bench", -7.2, -8.4, 2.0, 0.65, 0.85,
                 color=(0.26, 0.52, 0.76), accent_color=(0.20, 0.25, 0.30)),

        # Patient Room A (North-Center)
        Obstacle("h_bed_a1", "Patient Bed A1", "bed", -2.2, -8.5, 2.1, 1.05, 0.95,
                 color=(0.92, 0.94, 0.96), accent_color=(0.30, 0.62, 0.85)),
        Obstacle("h_bed_a2", "Patient Bed A2", "bed", 2.2, -8.5, 2.1, 1.05, 0.95,
                 color=(0.92, 0.94, 0.96), accent_color=(0.30, 0.62, 0.85)),
        Obstacle("h_iv_a1", "IV Stand A1", "iv_stand", -0.7, -8.3, 0.45, 0.45, 1.75, shape="cylinder", radius=0.22),
        Obstacle("h_iv_a2", "IV Stand A2", "iv_stand", 0.7, -8.3, 0.45, 0.45, 1.75, shape="cylinder", radius=0.22),

        # ICU (North-East)
        Obstacle("h_icu_b1", "ICU Bed 1", "bed", 7.2, -8.6, 2.1, 1.05, 0.95,
                 color=(0.90, 0.95, 0.97), accent_color=(0.18, 0.65, 0.62)),
        Obstacle("h_icu_b2", "ICU Bed 2", "bed", 11.4, -8.6, 2.1, 1.05, 0.95,
                 color=(0.90, 0.95, 0.97), accent_color=(0.18, 0.65, 0.62)),
        Obstacle("h_icu_iv", "ICU IV Stand", "iv_stand", 9.3, -8.4, 0.45, 0.45, 1.75, shape="cylinder", radius=0.22),
        Obstacle("h_icu_tr", "ICU Monitor Trolley", "trolley", 9.3, -6.2, 0.85, 0.55, 1.05,
                 color=(0.76, 0.80, 0.84)),

        # Central Nurse Station (Central Corridor Island)
        Obstacle("h_nurse_desk", "Nurse Station Counter", "counter", 0.0, 0.0, 2.8, 1.3, 1.05,
                 color=(0.24, 0.58, 0.68), accent_color=(0.18, 0.22, 0.28)),
        Obstacle("h_wc_1", "Wheelchair 1", "wheelchair", -3.4, 1.6, 0.72, 0.68, 0.92,
                 color=(0.24, 0.42, 0.64)),
        Obstacle("h_wc_2", "Wheelchair 2", "wheelchair", 4.0, -1.7, 0.72, 0.68, 0.92,
                 color=(0.24, 0.42, 0.64)),

        # Emergency Department (South-West)
        Obstacle("h_er_str1", "Emergency Stretcher 1", "stretcher", -11.0, 7.6, 2.0, 0.85, 0.75,
                 color=(0.92, 0.36, 0.32)),
        Obstacle("h_er_str2", "Emergency Stretcher 2", "stretcher", -6.8, 8.6, 2.0, 0.85, 0.75,
                 color=(0.92, 0.36, 0.32)),
        Obstacle("h_er_tr", "ER Crash Trolley", "trolley", -8.8, 5.6, 0.90, 0.55, 1.05,
                 color=(0.86, 0.24, 0.24)),

        # Pharmacy & Patient Room B (South-Center)
        Obstacle("h_ph_rack1", "Pharmacy Shelf 1", "shelf", -2.2, 8.8, 2.4, 0.65, 2.0,
                 color=(0.78, 0.82, 0.86), accent_color=(0.35, 0.42, 0.50)),
        Obstacle("h_ph_rack2", "Pharmacy Shelf 2", "shelf", 2.2, 8.8, 2.4, 0.65, 2.0,
                 color=(0.78, 0.82, 0.86), accent_color=(0.35, 0.42, 0.50)),
        Obstacle("h_ph_cnt", "Pharmacy Counter", "counter", 0.0, 6.2, 2.4, 0.75, 1.0,
                 color=(0.28, 0.62, 0.58), accent_color=(0.22, 0.26, 0.30)),

        # Medical Storage & Patient Room B (South-East)
        Obstacle("h_st_cup1", "Medical Storage Rack 1", "rack", 11.4, 8.6, 2.2, 0.75, 2.1,
                 color=(0.68, 0.72, 0.78), accent_color=(0.28, 0.32, 0.38)),
        Obstacle("h_st_bed", "Patient Bed B1", "bed", 7.0, 8.4, 2.1, 1.05, 0.95,
                 color=(0.92, 0.94, 0.96), accent_color=(0.30, 0.62, 0.85)),

        # Dynamic Moving Medical Trolleys
        Obstacle(
            "h_dyn_trolley1", "Moving Medical Trolley 1", "trolley",
            -5.5, 1.8, 0.80, 0.52, 0.98,
            color=(0.82, 0.86, 0.90), is_dynamic=True, vx=0.65, vz=0.0,
            patrol_points=[(-11.0, 1.8), (11.0, 1.8)],
        ),
        Obstacle(
            "h_dyn_trolley2", "Moving Medical Trolley 2", "trolley",
            6.5, -1.9, 0.80, 0.52, 0.98,
            color=(0.25, 0.68, 0.78), is_dynamic=True, vx=0.55, vz=0.0,
            patrol_points=[(11.0, -1.9), (-10.0, -1.9)],
        ),
    ]

    named_destinations = {
        "Reception": (-11.2, -5.6),
        "Waiting Area": (-6.0, -5.2),
        "Patient Room A": (0.0, -6.2),
        "ICU": (9.4, -5.0),
        "Nurse Station": (-2.4, 0.0),
        "Emergency Dept": (-9.2, 7.6),
        "Pharmacy": (0.0, 4.8),
        "Patient Room B": (6.6, 6.0),
        "Medical Storage": (11.2, 5.8),
    }

    human_routes = [
        ("doctor", [(-11.0, -1.5), (-2.5, -1.5), (4.5, -1.5), (10.5, -1.5), (10.5, 1.5), (-11.0, 1.5)]),
        ("nurse", [(-2.6, -1.2), (-2.6, -5.5), (0.0, -5.5), (0.0, -1.2), (2.6, -1.2)]),
        ("patient", [(-8.0, -4.6), (-8.0, 0.8), (-4.0, 0.8), (-4.0, -4.6)]),
        ("doctor", [(9.2, -4.6), (9.2, 0.8), (5.5, 0.8), (5.5, 5.5), (9.2, 5.5)]),
        ("nurse", [(-8.2, 4.8), (-8.2, 1.5), (0.0, 1.5), (0.0, 4.8)]),
        ("patient", [(4.8, 1.4), (11.5, 1.4), (11.5, -1.4), (4.8, -1.4)]),
    ]

    return EnvironmentSpec(
        key="hospital",
        label="Level 1 - Hospital",
        bounds=bounds,
        floor_texture="hospital_tile",
        start_pose=(-11.5, 0.0, 0.0),
        obstacles=obstacles,
        named_destinations=named_destinations,
        human_routes=human_routes,
    )
