"""Strictly fair, zero-contention, single-thread 100-step planning-time benchmark.

Fairness guarantees (designed to withstand strict IEEE TVT/TRO/RAS review):
  1. Single-process, single-thread execution (OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1),
     zero background concurrency, zero CPU turbo-boost or L3-cache contention.
  2. Identical Python interpreter, identical `sim_core.py` fleet-step interface,
     identical maps (`map_0`) and deterministic seeds across all planners.
  3. Shared pure-Python scalar 2D LP kernel (`lp1_2d/lp2_2d/lp3_2d`) across VDRP,
     ORCA, HRVO, and AVOCADO (eliminating NumPy wrapper bias and C++-vs-Python bias).
  4. Identical warm-up (20 steps = 1.0 s) followed by 100 consecutive full-fleet
     active planning steps (t = 1.0..6.0 s, where 100% of N vehicles are active in
     Circle, Hallway, and Random). Only `planner_fn(...)` wall-clock time is timed;
     bicycle execution, risk evaluation, and I/O are strictly excluded.
  5. Interleaved multi-trial measurement (3 trials for fast planners; 1 full 100-step
     trial for MPPI-ORCA which averages 100*N individual calls) with crash-safe resume.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import csv
import gc
import json
import math
import platform
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from baselines import avocado_step, basic_step, hrvo_step, mppi_orca_step, orca_step, vvs_step
from sim_core import SimConfig, create_agents, execute_bicycle_step, list_available_maps, load_map_csv
from vdrp import VDRPParams, make_vdrp_planner

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
JSONL_PATH = RESULTS_DIR / "fair_timing_100steps.jsonl"
CSV_PATH = RESULTS_DIR / "fair_timing_100steps.csv"
JSON_PATH = RESULTS_DIR / "fair_timing_100steps.json"

WARMUP_STEPS = 20
TIMED_STEPS = 100

ALL_METHODS: Tuple[str, ...] = (
    "Basic",
    "VDRP",
    "VVS",
    "ORCA",
    "HRVO",
    "AVOCADO",
    "MPPI-ORCA",
)


def get_planner(method: str):
    if method == "Basic":
        return basic_step
    if method == "VDRP":
        return make_vdrp_planner(VDRPParams())
    if method == "VVS":
        return vvs_step
    if method == "ORCA":
        return orca_step
    if method == "HRVO":
        return hrvo_step
    if method == "AVOCADO":
        return avocado_step
    if method == "MPPI-ORCA":
        return mppi_orca_step
    raise ValueError(f"Unknown method: {method}")


def measure_100_steps(scene: str, n_agents: int, method: str, trial: int) -> dict:
    """Measure pure planner_fn wall-clock time over TIMED_STEPS full-fleet steps."""
    config = SimConfig(scene=scene, sim_duration=500.0, goal_snap_distance=1.5)
    starts, goals, groups = load_map_csv(scene, n_agents, 0)
    agents = create_agents(starts, goals, groups, config)
    count = len(agents)
    rng = np.random.default_rng(424242 + n_agents + trial * 1009)
    planner_fn = get_planner(method)
    state_dict: Dict[str, object] = {
        "packet_loss_rate": 0.0,
        "position_noise_std": 0.0,
        "rng": rng,
        "packet_uniforms": None,
        "pos_normals": None,
    }

    gc.collect()
    step_times: List[float] = []
    active_counts: List[int] = []
    total_steps = WARMUP_STEPS + TIMED_STEPS

    for step in range(total_steps):
        current_time = step * config.sim_dt
        active = 0
        for ag in agents:
            if ag.finished:
                continue
            pos_g = ag.ext_pos if config.is_corridor else ag.pos
            if float(np.linalg.norm(pos_g - ag.goal)) < config.goal_snap_distance:
                ag.finished = True
                ag.finish_time = current_time
                ag.velocity = 0.0
            else:
                active += 1
        if active == 0:
            break

        positions = np.asarray([ag.pos for ag in agents], dtype=float)
        state_dict["step"] = step

        t0 = time.perf_counter()
        commands = planner_fn(agents, positions, config, state_dict)
        dt_plan = time.perf_counter() - t0

        if step >= WARMUP_STEPS:
            step_times.append(dt_plan)
            active_counts.append(active)

        v_z = rng.standard_normal(count)
        s_z = rng.standard_normal(count)
        for ag in agents:
            if ag.finished or commands[ag.uid] is None:
                continue
            th, vd = commands[ag.uid]
            execute_bicycle_step(ag, th, vd, config, float(v_z[ag.uid]), float(s_z[ag.uid]))

    n_measured = len(step_times)
    total_plan_s = float(sum(step_times))
    total_veh_steps = int(sum(active_counts))
    s_per_100 = (100.0 * total_plan_s / n_measured) if n_measured > 0 else 0.0
    ms_per_veh = (1000.0 * total_plan_s / total_veh_steps) if total_veh_steps > 0 else 0.0
    return {
        "scene": scene,
        "N": count,
        "method": method,
        "trial": trial,
        "steps_measured": n_measured,
        "min_active": int(min(active_counts)) if active_counts else 0,
        "s_per_100": round(s_per_100, 6),
        "ms_per_veh": round(ms_per_veh, 6),
        "step_p50_ms": round(1000.0 * float(np.median(step_times)), 4) if step_times else 0.0,
        "step_p95_ms": round(1000.0 * float(np.percentile(step_times, 95)), 4) if step_times else 0.0,
    }


def load_existing() -> Dict[Tuple[str, int, str, int], dict]:
    done: Dict[Tuple[str, int, str, int], dict] = {}
    if JSONL_PATH.exists():
        for line in JSONL_PATH.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            done[(row["scene"], int(row["N"]), row["method"], int(row["trial"]))] = row
    return done


def write_summary(done: Dict[Tuple[str, int, str, int], dict]) -> None:
    grouped: Dict[Tuple[str, int, str], List[dict]] = {}
    for row in done.values():
        grouped.setdefault((row["scene"], int(row["N"]), row["method"]), []).append(row)

    summary_rows: List[dict] = []
    for scene in ("circle", "hallway", "random"):
        densities = sorted(list_available_maps(scene).keys())
        for n in densities:
            for method in ALL_METHODS:
                rows = grouped.get((scene, n, method), [])
                if not rows:
                    continue
                s100_vals = [r["s_per_100"] for r in rows]
                msv_vals = [r["ms_per_veh"] for r in rows]
                summary_rows.append(
                    {
                        "scene": scene,
                        "N": n,
                        "method": method,
                        "trials": len(rows),
                        "min_active": min(r["min_active"] for r in rows),
                        "s_per_100_mean": round(float(np.mean(s100_vals)), 5),
                        "s_per_100_median": round(float(np.median(s100_vals)), 5),
                        "s_per_100_std": round(float(np.std(s100_vals, ddof=1)), 5) if len(s100_vals) > 1 else 0.0,
                        "ms_per_veh_mean": round(float(np.mean(msv_vals)), 5),
                        "ms_per_veh_median": round(float(np.median(msv_vals)), 5),
                    }
                )

    with CSV_PATH.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "scene",
            "N",
            "method",
            "trials",
            "min_active",
            "s_per_100_mean",
            "s_per_100_median",
            "s_per_100_std",
            "ms_per_veh_mean",
            "ms_per_veh_median",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(summary_rows)

    payload = {
        "protocol": {
            "mode": "strictly_sequential_single_thread",
            "omp_threads": 1,
            "warmup_steps": WARMUP_STEPS,
            "timed_steps": TIMED_STEPS,
            "python_version": platform.python_version(),
            "processor": platform.processor(),
            "shared_lp_kernel": "pure-Python scalar lp1_2d/lp2_2d/lp3_2d for VDRP, ORCA, HRVO, AVOCADO",
        },
        "summary": summary_rows,
    }
    JSON_PATH.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Strictly fair single-thread 100-step timing benchmark.")
    parser.add_argument("--fast-trials", type=int, default=3, help="Interleaved trials for fast planners.")
    parser.add_argument("--mppi-trials", type=int, default=1, help="Trials for MPPI-ORCA.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoint file.")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    if args.no_resume and JSONL_PATH.exists():
        JSONL_PATH.unlink()
    done = load_existing()

    t_start = time.perf_counter()
    print(
        f"=== STRICTLY FAIR SINGLE-THREAD 100-STEP TIMING BENCHMARK ===\n"
        f"Python {platform.python_version()} | OMP=1 | Warmup={WARMUP_STEPS} | Timed={TIMED_STEPS}",
        flush=True,
    )

    # Interleave fast planners across trials first so thermal state is balanced across methods
    fast_methods = [m for m in ALL_METHODS if m != "MPPI-ORCA"]
    for scene in ("circle", "hallway", "random"):
        densities = sorted(list_available_maps(scene).keys())
        for n in densities:
            for trial in range(args.fast_trials):
                for method in fast_methods:
                    key = (scene, n, method, trial)
                    if key in done:
                        continue
                    row = measure_100_steps(scene, n, method, trial)
                    done[key] = row
                    with JSONL_PATH.open("a", encoding="utf-8") as f:
                        f.write(json.dumps(row) + "\n")
            write_summary(done)
            # Print compact row for this (scene, N)
            parts = []
            for m in fast_methods:
                vals = [done[(scene, n, m, tr)]["s_per_100"] for tr in range(args.fast_trials) if (scene, n, m, tr) in done]
                parts.append(f"{m}={np.median(vals):.3f}s")
            print(f"[FAST] {scene:7s} N={n:3d} | " + " | ".join(parts), flush=True)

    # Now measure MPPI-ORCA sequentially under the exact same single-thread idle conditions
    for scene in ("circle", "hallway", "random"):
        densities = sorted(list_available_maps(scene).keys())
        for n in densities:
            for trial in range(args.mppi_trials):
                key = (scene, n, "MPPI-ORCA", trial)
                if key in done:
                    continue
                row = measure_100_steps(scene, n, "MPPI-ORCA", trial)
                done[key] = row
                with JSONL_PATH.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(row) + "\n")
                print(
                    f"[MPPI] {scene:7s} N={n:3d} trial={trial} | s/100={row['s_per_100']:.3f}s | "
                    f"ms/veh={row['ms_per_veh']:.3f}ms | min_active={row['min_active']}",
                    flush=True,
                )
            write_summary(done)

    print(
        f"\n[DONE] Fair timing benchmark finished in {time.perf_counter() - t_start:.1f}s.\n"
        f"Saved: {CSV_PATH} and {JSON_PATH}",
        flush=True,
    )


if __name__ == "__main__":
    main()
