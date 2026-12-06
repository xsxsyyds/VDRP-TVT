"""Clean, self-contained simulation engine for VDRP algorithm development.

100% portable using relative paths under this package directory. Reads bundled
benchmark maps from ``./data/maps/`` and implements the exact unified kinematic
bicycle model, periodic hallway seam, risk-pair counters, and emergent flow
organization metrics.
"""

from __future__ import annotations

import csv
import os
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

PACKAGE_ROOT = Path(__file__).resolve().parent
MAPS_ROOT = PACKAGE_ROOT / "data" / "maps"

RISK_THRESHOLDS: Tuple[float, ...] = (1.0, 0.8, 0.5, 0.2)


@dataclass(frozen=True)
class SimConfig:
    scene: str  # "circle", "hallway", or "random"
    map_size: float = 100.0
    sim_dt: float = 0.05
    sim_duration: float = 500.0

    # Unified kinematic bicycle model (shared across all planners)
    wheelbase: float = 1.0
    max_steering: float = math.pi / 4.0
    max_velocity: float = 5.0
    steering_filter: float = 0.3
    speed_new_weight: float = 0.7
    p_gain: float = 2.0
    velocity_noise_sigma: float = 0.01
    steering_noise_sigma: float = 0.0005
    goal_snap_distance: float = 1.5

    # Hallway corridor geometry
    corridor_margin: float = 35.0
    corridor_wall_buffer: float = 2.0
    hallway_cycles: int = 2
    auxiliary_offset: float = 500.0

    @property
    def is_corridor(self) -> bool:
        return self.scene == "hallway"

    @property
    def raw_lower_wall_y(self) -> float:
        return self.corridor_margin

    @property
    def raw_upper_wall_y(self) -> float:
        return self.map_size - self.corridor_margin

    @property
    def actual_lower_wall_y(self) -> float:
        return self.corridor_margin + self.corridor_wall_buffer

    @property
    def actual_upper_wall_y(self) -> float:
        return self.map_size - self.corridor_margin - self.corridor_wall_buffer

    @property
    def boundary_seeds(self) -> np.ndarray:
        off = self.auxiliary_offset
        s = self.map_size
        return np.asarray(
            [
                [-off, -off],
                [-off, s + off],
                [s + off, -off],
                [s + off, s + off],
                [-off, s / 2.0],
                [s + off, s / 2.0],
                [s / 2.0, -off],
                [s / 2.0, s + off],
            ],
            dtype=float,
        )


@dataclass
class Agent:
    uid: int
    pos: np.ndarray
    actual_goal: np.ndarray
    group: int
    ext_pos: np.ndarray
    goal: np.ndarray
    direction: int
    theta: float
    velocity: float = 0.0
    steering: float = 0.0
    finished: bool = False
    finish_time: float = 0.0
    total_distance: float = 0.0


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def angle_diff(target: float, current: float) -> float:
    return (target - current + math.pi) % (2.0 * math.pi) - math.pi


def list_available_maps(scene: str) -> Dict[int, List[int]]:
    """Return {n_agents: [map_ids]} available under ./data/maps/<scene>/."""
    scene_dir = MAPS_ROOT / scene
    out: Dict[int, List[int]] = {}
    if not scene_dir.is_dir():
        return out
    for n_dir in sorted(scene_dir.iterdir(), key=lambda p: int(p.name) if p.name.isdigit() else 10**9):
        if not n_dir.is_dir() or not n_dir.name.isdigit():
            continue
        mids = []
        for m_dir in sorted(n_dir.glob("map_*")):
            if (m_dir / "map_scenario.csv").is_file():
                try:
                    mids.append(int(m_dir.name.split("_", 1)[1]))
                except ValueError:
                    pass
        if mids:
            out[int(n_dir.name)] = sorted(mids)
    return out


def load_map_csv(scene: str, n_agents: int, map_id: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load bundled benchmark map CSV using portable relative paths."""
    if scene not in {"circle", "hallway", "random"}:
        raise ValueError(f"Unknown scene: {scene}")
    path = MAPS_ROOT / scene / str(n_agents) / f"map_{map_id}" / "map_scenario.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"Map file not found: {path}. Available for '{scene}': {list_available_maps(scene)}"
        )

    starts: List[List[float]] = []
    goals: List[List[float]] = []
    groups: List[int] = []
    with path.open("r", newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        has_dir = "Direction" in (reader.fieldnames or [])
        for idx, row in enumerate(reader):
            starts.append([float(row["StartX"]), float(row["StartY"])])
            goals.append([float(row["GoalX"]), float(row["GoalY"])])
            if scene == "hallway" and has_dir:
                d = (row.get("Direction") or "").strip().upper()
                groups.append(0 if d in {"R", "RIGHT", "0"} else 1)
            else:
                groups.append(0)
    if scene == "hallway" and not has_dir:
        half = len(starts) // 2
        groups = [0 if i < half else 1 for i in range(len(starts))]
    return (
        np.asarray(starts, dtype=float),
        np.asarray(goals, dtype=float),
        np.asarray(groups, dtype=int),
    )


def compute_effective_corridor_goal_x(
    start_x: float, goal_x: float, direction: int, hallway_cycles: int, map_size: float
) -> float:
    if direction == 1:
        nearest = goal_x if goal_x >= start_x else goal_x + map_size
        return nearest + hallway_cycles * map_size
    nearest = goal_x if goal_x <= start_x else goal_x - map_size
    return nearest - hallway_cycles * map_size


def create_agents(
    starts: np.ndarray, goals: np.ndarray, groups: np.ndarray, config: SimConfig
) -> List[Agent]:
    agents: List[Agent] = []
    for uid, (start, actual_goal, gval) in enumerate(zip(starts, goals, groups)):
        g = int(gval)
        direction = 1 if g == 0 else -1
        if config.is_corridor:
            eff_x = compute_effective_corridor_goal_x(
                float(start[0]), float(actual_goal[0]), direction, config.hallway_cycles, config.map_size
            )
            goal = np.asarray([eff_x, actual_goal[1]], dtype=float)
            gv = goal - start
        else:
            goal = np.asarray(actual_goal, dtype=float).copy()
            gv = goal - start
        agents.append(
            Agent(
                uid=uid,
                pos=np.asarray(start, dtype=float).copy(),
                actual_goal=np.asarray(actual_goal, dtype=float).copy(),
                group=g,
                ext_pos=np.asarray(start, dtype=float).copy(),
                goal=goal,
                direction=direction,
                theta=float(math.atan2(gv[1], gv[0])),
            )
        )
    return agents


def execute_bicycle_step(
    agent: Agent,
    target_heading: float,
    requested_velocity: float,
    config: SimConfig,
    vel_noise_z: float,
    steer_noise_z: float,
) -> None:
    heading_error = angle_diff(target_heading, agent.theta)
    desired_yaw_rate = config.p_gain * heading_error
    if abs(requested_velocity) > 0.01:
        target_steering = math.atan(config.wheelbase * desired_yaw_rate / requested_velocity)
    else:
        target_steering = 0.0
    target_steering = float(np.clip(target_steering, -config.max_steering, config.max_steering))
    agent.steering = (
        config.steering_filter * target_steering + (1.0 - config.steering_filter) * agent.steering
    )

    v_cmd = config.speed_new_weight * requested_velocity + (1.0 - config.speed_new_weight) * agent.velocity
    agent.velocity = float(
        np.clip(v_cmd + config.velocity_noise_sigma * vel_noise_z, 0.0, config.max_velocity)
    )
    realized_steering = float(
        np.clip(
            agent.steering + config.steering_noise_sigma * steer_noise_z,
            -config.max_steering,
            config.max_steering,
        )
    )
    if abs(agent.velocity) > 0.01:
        agent.theta = wrap_angle(
            agent.theta + (agent.velocity / config.wheelbase) * math.tan(realized_steering) * config.sim_dt
        )
    dx = agent.velocity * math.cos(agent.theta) * config.sim_dt
    dy = agent.velocity * math.sin(agent.theta) * config.sim_dt
    if config.is_corridor:
        agent.ext_pos[0] += dx
        agent.ext_pos[1] += dy
        agent.pos[0] = agent.ext_pos[0] % config.map_size
        agent.pos[1] = agent.ext_pos[1]
    else:
        agent.pos[0] += dx
        agent.pos[1] += dy
        agent.ext_pos[:] = agent.pos
    agent.total_distance += math.hypot(dx, dy)


def update_risk_pairs(
    positions: np.ndarray,
    risk_sets: Dict[float, set],
    config: SimConfig,
    wall_violators: set,
) -> None:
    n = len(positions)
    if n >= 2:
        diff = positions[:, None, :] - positions[None, :, :]
        dist_sq = np.einsum("ijk,ijk->ij", diff, diff)
        iu, ju = np.triu_indices(n, k=1)
        d2 = dist_sq[iu, ju]
        # Fast filter: only inspect pairs < 1.0 m
        close = np.flatnonzero(d2 < 1.0)
        if len(close):
            ds = np.sqrt(d2[close])
            for idx, d in zip(close, ds):
                pair = (int(iu[idx]), int(ju[idx]))
                for thr in RISK_THRESHOLDS:
                    if d < thr:
                        risk_sets[thr].add(pair)
    if config.is_corridor:
        y = positions[:, 1]
        lo = config.raw_lower_wall_y + 1.0
        hi = config.raw_upper_wall_y - 1.0
        bad = np.flatnonzero((y < lo) | (y > hi))
        for i in bad:
            wall_violators.add(int(i))


def compute_emergent_metrics(
    scene: str,
    starts: np.ndarray,
    goals: np.ndarray,
    groups: np.ndarray,
    traj_samples: List[np.ndarray],
) -> Dict[str, float]:
    """Compute passing-side coherence (circle) or lane gap / excursion (hallway)."""
    if not traj_samples:
        return {}
    # traj_samples: list of (N, 2) arrays sampled every 5 steps (0.25 s)
    arr = np.stack(traj_samples, axis=1)  # (N, T, 2)
    if scene == "circle":
        sides = []
        offsets = []
        for i in range(len(starts)):
            dvec = goals[i] - starts[i]
            L = float(np.linalg.norm(dvec))
            if L < 1e-6:
                continue
            u = dvec / L
            n_perp = np.array([-u[1], u[0]])
            rel = arr[i] - starts[i]
            lat = rel @ n_perp
            # signed lateral offset at peak excursion
            peak_idx = int(np.argmax(np.abs(lat)))
            peak_lat = float(lat[peak_idx])
            sides.append(1 if peak_lat >= 0 else -1)
            offsets.append(abs(peak_lat))
        pos_frac = sum(1 for s in sides if s > 0) / max(len(sides), 1)
        dom = max(pos_frac, 1.0 - pos_frac) * 100.0
        return {
            "coherence_pct": dom,
            "median_offset_m": float(np.median(offsets)) if offsets else 0.0,
        }
    elif scene == "hallway":
        y_all = arr[:, :, 1]  # (N, T)
        g0 = y_all[groups == 0]
        g1 = y_all[groups == 1]
        delta_lane = abs(float(np.median(g0)) - float(np.median(g1))) if len(g0) and len(g1) else 0.0
        w50 = float(np.median(np.ptp(y_all, axis=1)))
        return {
            "delta_lane_m": delta_lane,
            "w50_m": w50,
        }
    return {}


# Type signature for a fleet-step planner:
# planner_fn(agents, positions, config, state_dict) -> List[Optional[Tuple[float, float]]]
PlannerStepFn = Callable[
    [List[Agent], np.ndarray, SimConfig, Dict[str, object]],
    List[Optional[Tuple[float, float]]],
]


def run_episode(
    scene: str,
    n_agents: int,
    map_id: int,
    planner_fn: PlannerStepFn,
    seed: int = 67890,
    sim_duration: float = 500.0,
    goal_snap_distance: float = 1.5,
    record_emergent: bool = True,
    packet_loss_rate: float = 0.0,
    position_noise_std: float = 0.0,
) -> Dict[str, float]:
    config = SimConfig(
        scene=scene,
        sim_duration=sim_duration,
        goal_snap_distance=goal_snap_distance,
    )
    starts, goals, groups = load_map_csv(scene, n_agents, map_id)
    agents = create_agents(starts, goals, groups, config)
    count = len(agents)
    rng = np.random.default_rng(seed)
    steps = int(round(config.sim_duration / config.sim_dt))

    risk_sets: Dict[float, set] = {t: set() for t in RISK_THRESHOLDS}
    wall_violators: set = set()
    state_dict: Dict[str, object] = {
        "packet_loss_rate": packet_loss_rate,
        "position_noise_std": position_noise_std,
        "rng": rng,
    }

    traj_samples: List[np.ndarray] = []
    decision_time_total = 0.0
    decision_steps_counted = 0
    decision_agents_counted = 0
    first_arrived = False

    for step in range(steps):
        current_time = step * config.sim_dt
        # Check arrivals before decision
        active = 0
        for ag in agents:
            if ag.finished:
                continue
            pos_g = ag.ext_pos if config.is_corridor else ag.pos
            if float(np.linalg.norm(pos_g - ag.goal)) < config.goal_snap_distance:
                ag.finished = True
                ag.finish_time = current_time
                ag.velocity = 0.0
                first_arrived = True
            else:
                active += 1
        if active == 0:
            break

        positions = np.asarray([ag.pos for ag in agents], dtype=float)
        if record_emergent and step % 5 == 0:
            traj_samples.append(positions.copy())

        # Optional per-step V2V degradation tensors (when enabled)
        if packet_loss_rate > 0.0 or position_noise_std > 0.0:
            pkt_u = rng.random((count, count))
            np.fill_diagonal(pkt_u, 1.0)
            state_dict["packet_uniforms"] = pkt_u
            state_dict["pos_normals"] = rng.standard_normal((count, count, 2))
        else:
            state_dict["packet_uniforms"] = None
            state_dict["pos_normals"] = None
        state_dict["step"] = step

        t0 = time.perf_counter()
        commands = planner_fn(agents, positions, config, state_dict)
        dt_dec = time.perf_counter() - t0
        if not first_arrived and current_time < 60.0:
            decision_time_total += dt_dec
            decision_steps_counted += 1
            decision_agents_counted += active

        v_z = rng.standard_normal(count)
        s_z = rng.standard_normal(count)
        for ag in agents:
            if ag.finished or commands[ag.uid] is None:
                continue
            th, vd = commands[ag.uid]
            execute_bicycle_step(ag, th, vd, config, float(v_z[ag.uid]), float(s_z[ag.uid]))

        post_positions = np.asarray([ag.pos for ag in agents], dtype=float)
        update_risk_pairs(post_positions, risk_sets, config, wall_violators)

    for ag in agents:
        if not ag.finished:
            ag.finish_time = config.sim_duration

    ft = np.asarray([ag.finish_time for ag in agents], dtype=float)
    dists = np.asarray([ag.total_distance for ag in agents], dtype=float)
    unfin = sum(1 for ag in agents if not ag.finished)

    sec_per_100 = (
        100.0 * decision_time_total / decision_steps_counted if decision_steps_counted > 0 else 0.0
    )
    ms_per_veh = (
        1000.0 * decision_time_total / decision_agents_counted if decision_agents_counted > 0 else 0.0
    )
    out: Dict[str, float] = {
        "N": float(count),
        "duan1": float(len(risk_sets[1.0])),
        "duan2": float(len(risk_sets[0.8])),
        "duan3": float(len(risk_sets[0.5])),
        "duan4": float(len(risk_sets[0.2])),
        "wall1": float(len(wall_violators)),
        "Tavg": float(np.mean(ft)),
        "Tmax": float(np.max(ft)),
        "StdT": float(np.std(ft, ddof=1)) if count > 1 else 0.0,
        "Dist": float(np.mean(dists)),
        "unfin": float(unfin),
        "s_per_100": sec_per_100,
        "ms_per_veh": ms_per_veh,
    }
    if record_emergent:
        out.update(compute_emergent_metrics(scene, starts, goals, groups, traj_samples))
    return out

def default_workers() -> int:
    """Auto-detect safe parallel worker count for multi-episode benchmarks."""
    cpus = os.cpu_count() or 4
    return max(1, min(16, cpus - 2 if cpus >= 6 else cpus))
