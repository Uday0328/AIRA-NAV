"""
AIRA-NAV — Game-Style Launcher & Mission Control Interface.

Uses the official 3-colour brand identity:
- Jet Black     (#0A0A0A)
- Cerulean Blue (#007BA7)
- Neon Rose     (#FF2095)

Launches the actual PyOpenGL 3D autonomous navigation simulation in its native window.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import config
from main import get_environment_builders

st.set_page_config(
    page_title="AIRA-NAV | Autonomous Navigation",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ENV_META = {
    "hospital": {
        "title": "Hospital",
        "desc": "Multi-wing medical facility with ICU, Pharmacy, Emergency Dept, and moving staff.",
    },
    "college": {
        "title": "College Campus",
        "desc": "Academic halls, Robotics Lab, Central Library, and bustling student plaza.",
    },
    "classroom": {
        "title": "Classroom",
        "desc": "Tight desk aisles, teacher podium, and dynamic student movement.",
    },
    "office": {
        "title": "Modern Office",
        "desc": "Glass-partitioned meeting rooms, workstations, and narrow corridors.",
    },
    "supermarket": {
        "title": "Supermarket",
        "desc": "Retail aisles, dairy & frozen sections, checkout lanes, and shoppers.",
    },
    "warehouse": {
        "title": "Warehouse",
        "desc": "High-bay rack aisles, freight gates, loading bay, and moving forklifts.",
    },
    "smart_home": {
        "title": "Smart Home",
        "desc": "Multi-room residence with doorways connecting Living Room, Kitchen, Bedroom, and Study.",
    },
    "extreme_maze": {
        "title": "Extreme Maze",
        "desc": "Procedural labyrinth with dynamic obstacles and narrow blind turns.",
    },
}

DIFFICULTIES = ["NORMAL", "HARD", "EXTREME", "NIGHTMARE"]
SUPPORTED_NAV_MODES = (
    "PHASE18_RECOVERY",
    "PHASE15_SPATIAL",
    "PHASE21_RISK_GATED",
    "OPTIMIZED_HYBRID",
    "HYBRID",
    "DQN",
    "ASTAR",
)


def _inject_game_css() -> None:
    st.markdown(
        """
        <style>
        /* Hide default Streamlit chrome & sidebar */
        #MainMenu, header, footer, [data-testid="stSidebar"], [data-testid="collapsedControl"] {
            display: none !important;
        }
        .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
            background-color: #0A0A0A !important;
            color: #F4F7FA !important;
            font-family: 'Segoe UI', 'Consolas', sans-serif !important;
        }
        .block-container {
            padding-top: 1.6rem !important;
            padding-bottom: 2rem !important;
            max-width: 1320px !important;
        }
        /* Hero Logo */
        .aira-hero {
            background: radial-gradient(circle at 50% 0%, rgba(0, 123, 167, 0.22), rgba(10, 10, 10, 0.98) 70%);
            border: 1px solid #007BA7;
            box-shadow: 0 0 28px rgba(0, 123, 167, 0.25), inset 0 0 24px rgba(255, 32, 149, 0.08);
            border-radius: 14px;
            padding: 3.2rem 2rem;
            text-align: center;
            margin-bottom: 1.8rem;
        }
        .aira-logo {
            font-size: 4.2rem;
            font-weight: 900;
            letter-spacing: 0.18em;
            color: #F4F7FA;
            text-shadow: 0 0 18px rgba(0, 123, 167, 0.85), 0 0 34px rgba(255, 32, 149, 0.45);
            margin: 0;
            line-height: 1.05;
        }
        .aira-sub {
            font-size: 1.05rem;
            letter-spacing: 0.16em;
            text-transform: uppercase;
            color: #007BA7;
            margin-top: 0.7rem;
            font-weight: 600;
        }
        .aira-badge {
            display: inline-block;
            margin-top: 1.3rem;
            padding: 0.4rem 1.1rem;
            border: 1px solid rgba(0, 123, 167, 0.65);
            border-radius: 999px;
            background: rgba(10, 10, 10, 0.85);
            color: #C9D6DF;
            font-size: 0.82rem;
            letter-spacing: 0.08em;
        }
        .aira-section-hdr {
            border-left: 4px solid #FF2095;
            padding-left: 0.9rem;
            margin-bottom: 1.1rem;
        }
        .aira-section-hdr h2 {
            margin: 0;
            font-size: 1.65rem;
            letter-spacing: 0.08em;
            color: #F4F7FA;
            text-transform: uppercase;
        }
        .aira-section-hdr p {
            margin: 0.2rem 0 0 0;
            color: #9FB0BC;
            font-size: 0.92rem;
        }
        .aira-card {
            background: #0A0A0A;
            border: 1px solid #007BA7;
            border-radius: 10px;
            padding: 0.85rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 0 14px rgba(0, 123, 167, 0.16);
        }
        .aira-card-active {
            background: #0A0A0A;
            border: 1px solid #FF2095;
            border-radius: 10px;
            padding: 0.85rem;
            margin-bottom: 0.75rem;
            box-shadow: 0 0 18px rgba(255, 32, 149, 0.30);
        }
        .aira-stat-box {
            background: #0A0A0A;
            border: 1px solid #007BA7;
            border-radius: 8px;
            padding: 0.85rem 1rem;
            margin-bottom: 0.7rem;
        }
        .aira-stat-lbl {
            font-size: 0.72rem;
            text-transform: uppercase;
            letter-spacing: 0.12em;
            color: #007BA7;
            font-weight: 700;
        }
        .aira-stat-val {
            font-size: 1.15rem;
            font-weight: 700;
            color: #F4F7FA;
            margin-top: 0.15rem;
        }
        .aira-stat-val-rose {
            font-size: 1.15rem;
            font-weight: 700;
            color: #FF2095;
            margin-top: 0.15rem;
        }
        /* Card Containers */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background-color: #0A0A0A !important;
            border: 1px solid #007BA7 !important;
            border-radius: 10px !important;
            box-shadow: 0 0 14px rgba(0, 123, 167, 0.18) !important;
        }
        /* Buttons */
        [data-testid="stBaseButton-secondary"], div.stButton > button {
            background-color: #0A0A0A !important;
            color: #F4F7FA !important;
            border: 1px solid #007BA7 !important;
            border-radius: 8px !important;
            font-weight: 700 !important;
            letter-spacing: 0.06em !important;
            padding: 0.55rem 1.0rem !important;
            transition: all 0.18s ease !important;
        }
        [data-testid="stBaseButton-secondary"]:hover, div.stButton > button:hover {
            border-color: #FF2095 !important;
            box-shadow: 0 0 14px rgba(255, 32, 149, 0.42) !important;
            color: #FFFFFF !important;
        }
        [data-testid="stBaseButton-primary"], div.stButton > button[kind="primary"] {
            background-color: #FF2095 !important;
            border: 1px solid #FF2095 !important;
            color: #FFFFFF !important;
            box-shadow: 0 0 18px rgba(255, 32, 149, 0.45) !important;
        }
        [data-testid="stBaseButton-primary"]:hover, div.stButton > button[kind="primary"]:hover {
            background-color: #E01682 !important;
            box-shadow: 0 0 24px rgba(255, 32, 149, 0.70) !important;
        }
        /* Selectbox & Radio */
        [data-baseweb="select"] > div {
            background-color: #0A0A0A !important;
            border-color: #007BA7 !important;
            color: #F4F7FA !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def _init_state() -> None:
    qp_screen = st.query_params.get("screen", "menu")
    qp_env = st.query_params.get("env", "hospital")
    if qp_screen not in ("menu", "env_select", "dest_select", "live_mission"):
        qp_screen = "menu"
    defaults = {
        "screen": qp_screen,
        "selected_env": qp_env,
        "selected_dest": None,
        "difficulty": "NORMAL",
        "sim_proc": None,
        "launch_error": "",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _stop_running_sim() -> None:
    proc = st.session_state.get("sim_proc")
    if proc is not None and proc.poll() is None:
        proc.terminate()
    st.session_state["sim_proc"] = None


def _resolve_checkpoint(checkpoints_dir: Path | None = None) -> Path | None:
    ckpt_dir = checkpoints_dir or config.CHECKPOINTS_DIR
    for name in ("dqn_best.pt", "dqn_latest.pt"):
        candidate = ckpt_dir / name
        if candidate.exists():
            return candidate
    return None


def _build_launch_command(
    env_key: str,
    dest_name: str,
    difficulty: str,
    checkpoint_name: str,
) -> list[str]:
    return [
        sys.executable,
        str(ROOT / "main.py"),
        "--env",
        env_key,
        "--dest",
        dest_name,
        "--mode",
        "PHASE18_RECOVERY",
        "--survival",
        difficulty,
        "--checkpoint",
        checkpoint_name,
    ]


def _launch_3d_simulation(env_key: str, dest_name: str, difficulty: str) -> str:
    ckpt = _resolve_checkpoint()
    if ckpt is None:
        raise FileNotFoundError(
            "No trained DQN checkpoint found in checkpoints/ (expected dqn_best.pt or dqn_latest.pt)."
        )
    _stop_running_sim()
    cmd = _build_launch_command(env_key, dest_name, difficulty, ckpt.name)
    proc = subprocess.Popen(cmd, cwd=str(ROOT))
    st.session_state["sim_proc"] = proc
    st.session_state["active_checkpoint"] = ckpt.name
    return ckpt.name


def _preview_image_path(env_key: str) -> Path | None:
    showcase_map = {
        "hospital": "04_hospital_gameplay.png",
        "college": "05_college_gameplay.png",
        "classroom": "06_classroom_gameplay.png",
        "office": "07_office_gameplay.png",
        "supermarket": "08_supermarket_gameplay.png",
        "warehouse": "09_warehouse_gameplay.png",
        "smart_home": "10_smart_home_gameplay.png",
        "extreme_maze": "11_extreme_maze_gameplay.png",
    }
    if env_key in showcase_map:
        sp = config.RESULTS_DIR / "game_interface_showcase" / showcase_map[env_key]
        if sp.exists():
            return sp
    for prefix in ("labeled_", "e2e_"):
        p = config.RESULTS_DIR / "screenshots" / f"{prefix}{env_key}.png"
        if p.exists():
            return p
    return None


def _render_menu() -> None:
    st.markdown(
        """
        <div class="aira-hero">
            <div class="aira-logo">AIRA-NAV</div>
            <div class="aira-sub">Adaptive Intelligence &amp; Reinforcement-Based Autonomous Navigation</div>
            <div class="aira-badge">PHASE18_RECOVERY CORE &nbsp;|&nbsp; 48-DIM DUELING DOUBLE DQN &nbsp;|&nbsp; 360&deg; LIDAR &nbsp;|&nbsp; PREDICTIVE SAFETY SHIELD</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _, col_mid, _ = st.columns([1.2, 2.0, 1.2])
    with col_mid:
        if st.button("START NEW MISSION", type="primary", use_container_width=True):
            st.session_state["screen"] = "env_select"
            st.rerun()
        st.write("")
        if st.button("SELECT ENVIRONMENT", use_container_width=True):
            st.session_state["screen"] = "env_select"
            st.rerun()
        st.write("")
        if st.session_state.get("sim_proc") is not None and st.session_state["sim_proc"].poll() is None:
            if st.button("OPEN ACTIVE MISSION CONTROLS", use_container_width=True):
                st.session_state["screen"] = "live_mission"
                st.rerun()


def _render_env_select(builders: dict) -> None:
    top_l, top_r = st.columns([5, 1])
    with top_l:
        st.markdown(
            """
            <div class="aira-section-hdr">
                <h2>Select Mission Environment</h2>
                <p>Choose one of eight autonomous 3D worlds powered by the live AI navigation stack.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with top_r:
        if st.button("RETURN", use_container_width=True):
            st.session_state["screen"] = "menu"
            st.rerun()

    env_keys = list(builders.keys())
    for row_start in range(0, len(env_keys), 4):
        cols = st.columns(4)
        for idx, env_key in enumerate(env_keys[row_start : row_start + 4]):
            meta = ENV_META.get(env_key, {"title": env_key.title(), "desc": ""})
            spec = builders[env_key]()
            is_active = st.session_state["selected_env"] == env_key
            card_cls = "aira-card-active" if is_active else "aira-card"
            with cols[idx]:
                with st.container(border=True):
                    img_path = _preview_image_path(env_key)
                    if img_path is not None:
                        st.image(str(img_path), use_container_width=True)
                    st.markdown(
                        f"<div style='font-size:1.05rem;font-weight:700;color:#F4F7FA;margin-top:0.2rem;'>{meta['title']}</div>"
                        f"<div style='font-size:0.80rem;color:#9FB0BC;min-height:2.4rem;margin:0.2rem 0 0.4rem 0;'>{meta['desc']}</div>"
                        f"<div style='font-size:0.75rem;color:#007BA7;font-weight:700;margin-bottom:0.4rem;'>{len(spec.locations)} NAMED ZONES</div>",
                        unsafe_allow_html=True,
                    )
                    if st.button(
                        f"SELECT {meta['title'].upper()}",
                        key=f"sel_env_{env_key}",
                        type="primary" if is_active else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["selected_env"] = env_key
                        loc_names = [loc.name for loc in spec.get_selectable_locations()]
                        st.session_state["selected_dest"] = loc_names[0] if loc_names else None
                        st.session_state["launch_error"] = ""
                        st.session_state["screen"] = "dest_select"
                        st.rerun()


def _render_dest_select(builders: dict) -> None:
    env_key = st.session_state["selected_env"]
    if env_key not in builders:
        st.session_state["screen"] = "env_select"
        st.rerun()

    spec = builders[env_key]()
    meta = ENV_META.get(env_key, {"title": env_key.title(), "desc": ""})
    loc_list = spec.get_selectable_locations()
    loc_names = [loc.name for loc in loc_list]
    if st.session_state["selected_dest"] not in loc_names:
        st.session_state["selected_dest"] = loc_names[0] if loc_names else None
    start_loc = spec.identify_location(spec.start_pose[0], spec.start_pose[1])
    start_name = start_loc.name if start_loc else f"({spec.start_pose[0]:.1f}, {spec.start_pose[1]:.1f})"

    hdr_l, hdr_r1, hdr_r2 = st.columns([4.2, 1.1, 0.9])
    with hdr_l:
        st.markdown(
            f"""
            <div class="aira-section-hdr">
                <h2>Mission Briefing — {meta['title']}</h2>
                <p>Select target destination and difficulty, then launch the 3D autonomous robot.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with hdr_r1:
        if st.button("ENVIRONMENTS", use_container_width=True):
            st.session_state["screen"] = "env_select"
            st.rerun()
    with hdr_r2:
        if st.button("EXIT", use_container_width=True):
            st.session_state["screen"] = "menu"
            st.rerun()

    left_col, right_col = st.columns([1.3, 1.7])
    with left_col:
        img_path = _preview_image_path(env_key)
        if img_path is not None:
            st.image(str(img_path), use_container_width=True)
        st.markdown(
            f"""
            <div class="aira-stat-box">
                <div class="aira-stat-lbl">Selected Environment</div>
                <div class="aira-stat-val">{meta['title']}</div>
            </div>
            <div class="aira-stat-box">
                <div class="aira-stat-lbl">Robot Starting Location</div>
                <div class="aira-stat-val">{start_name}</div>
            </div>
            <div class="aira-stat-box">
                <div class="aira-stat-lbl">Selected Destination</div>
                <div class="aira-stat-val-rose">{st.session_state['selected_dest'] or 'None'}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        diff = st.selectbox(
            "DIFFICULTY LEVEL",
            DIFFICULTIES,
            index=DIFFICULTIES.index(st.session_state["difficulty"]),
        )
        st.session_state["difficulty"] = diff

    with right_col:
        st.markdown(
            "<div class='aira-stat-lbl' style='margin-bottom:0.6rem;'>Available Named Destinations</div>",
            unsafe_allow_html=True,
        )
        for row_start in range(0, len(loc_names), 3):
            bcols = st.columns(3)
            for i, dname in enumerate(loc_names[row_start : row_start + 3]):
                is_sel = st.session_state["selected_dest"] == dname
                with bcols[i]:
                    if st.button(
                        dname,
                        key=f"dest_btn_{env_key}_{dname}",
                        type="primary" if is_sel else "secondary",
                        use_container_width=True,
                    ):
                        st.session_state["selected_dest"] = dname
                        st.session_state["launch_error"] = ""
                        st.rerun()

        ckpt_path = _resolve_checkpoint()
        ckpt_lbl = ckpt_path.name if ckpt_path is not None else "MISSING (dqn_best.pt / dqn_latest.pt)"
        st.markdown(
            f"""
            <div class="aira-stat-box">
                <div class="aira-stat-lbl">AI Checkpoint</div>
                <div class="aira-stat-val">{ckpt_lbl}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.write("")
        if ckpt_path is None:
            st.error("No trained DQN checkpoint found (expected checkpoints/dqn_best.pt or checkpoints/dqn_latest.pt).")
        if st.session_state.get("launch_error"):
            st.error(st.session_state["launch_error"])

        if st.button("START ROBOT", type="primary", use_container_width=True):
            sel_dest = st.session_state.get("selected_dest")
            if ckpt_path is None:
                st.session_state["launch_error"] = "Cannot start: no trained DQN checkpoint found in checkpoints/."
                st.rerun()
            elif not sel_dest or sel_dest not in spec.named_destinations:
                st.session_state["launch_error"] = "Select a valid destination before starting."
                st.rerun()
            elif not spec.is_point_reachable(spec.named_destinations[sel_dest], start=spec.start_pose[:2]):
                st.session_state["launch_error"] = f"Destination '{sel_dest}' is unreachable."
                st.rerun()
            else:
                try:
                    _launch_3d_simulation(env_key, sel_dest, st.session_state["difficulty"])
                    st.session_state["screen"] = "live_mission"
                    st.rerun()
                except FileNotFoundError as exc:
                    st.session_state["launch_error"] = str(exc)
                    st.rerun()


def _render_live_mission(builders: dict) -> None:
    env_key = st.session_state["selected_env"]
    meta = ENV_META.get(env_key, {"title": env_key.title()})
    sel_dest = st.session_state.get("selected_dest") or "Default"
    diff = st.session_state.get("difficulty", "NORMAL")
    proc = st.session_state.get("sim_proc")
    is_running = proc is not None and proc.poll() is None

    st.markdown(
        f"""
        <div class="aira-section-hdr">
            <h2>Active 3D Mission — {meta['title']}</h2>
            <p>The native PyOpenGL 3D simulation is powered by PHASE18_RECOVERY AI navigation.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    ckpt_used = st.session_state.get("active_checkpoint") or (_resolve_checkpoint().name if _resolve_checkpoint() else "NONE")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown(f"<div class='aira-stat-box'><div class='aira-stat-lbl'>Environment</div><div class='aira-stat-val'>{meta['title']}</div></div>", unsafe_allow_html=True)
    c2.markdown(f"<div class='aira-stat-box'><div class='aira-stat-lbl'>Destination</div><div class='aira-stat-val-rose'>{sel_dest}</div></div>", unsafe_allow_html=True)
    c3.markdown(f"<div class='aira-stat-box'><div class='aira-stat-lbl'>Difficulty</div><div class='aira-stat-val'>{diff}</div></div>", unsafe_allow_html=True)
    c4.markdown(f"<div class='aira-stat-box'><div class='aira-stat-lbl'>Checkpoint</div><div class='aira-stat-val'>{ckpt_used}</div></div>", unsafe_allow_html=True)
    c5.markdown(f"<div class='aira-stat-box'><div class='aira-stat-lbl'>3D Engine</div><div class='aira-stat-val'>{'ACTIVE' if is_running else 'CLOSED'}</div></div>", unsafe_allow_html=True)

    st.markdown(
        """
        <div class="aira-card">
            <div class="aira-stat-lbl">In-Game 3D Controls</div>
            <div style="color:#D8E2E9;font-size:0.95rem;margin-top:0.4rem;">
                <b>START / PAUSE / RESUME</b>: Space or HUD Button &nbsp;|&nbsp;
                <b>RESET</b>: Backspace or HUD Button &nbsp;|&nbsp;
                <b>CHANGE DESTINATION</b>: Click Destination / Right-Click Floor &nbsp;|&nbsp;
                <b>CAMERA</b>: C / Drag &nbsp;|&nbsp;
                <b>EXIT</b>: Esc or HUD EXIT
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    b1, b2, b3, b4 = st.columns(4)
    with b1:
        if st.button("RELAUNCH 3D WINDOW", type="primary", use_container_width=True):
            _launch_3d_simulation(env_key, sel_dest, diff)
            st.rerun()
    with b2:
        if st.button("CHANGE DESTINATION", use_container_width=True):
            _stop_running_sim()
            st.session_state["screen"] = "dest_select"
            st.rerun()
    with b3:
        if st.button("TERMINATE 3D WINDOW", use_container_width=True):
            _stop_running_sim()
            st.rerun()
    with b4:
        if st.button("EXIT TO MAIN MENU", use_container_width=True):
            _stop_running_sim()
            st.session_state["screen"] = "menu"
            st.rerun()


def main() -> None:
    _inject_game_css()
    _init_state()
    builders = get_environment_builders()
    screen = st.session_state["screen"]
    if screen == "menu":
        _render_menu()
    elif screen == "env_select":
        _render_env_select(builders)
    elif screen == "dest_select":
        _render_dest_select(builders)
    elif screen == "live_mission":
        _render_live_mission(builders)
    else:
        st.session_state["screen"] = "menu"
        _render_menu()


if __name__ == "__main__":
    main()
