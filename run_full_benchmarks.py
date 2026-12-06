"""Full 3-scenario, all-density, all-algorithm multi-baseline benchmark runner.

Runs Basic, VDRP (unified 5-parameter planner), VVS, ORCA, HRVO, AVOCADO,
and MPPI-ORCA under strictly identical conditions:
  - Identical underlying kinematic bicycle model (`sim_core.SimConfig`)
  - Identical maximum simulation duration (`sim_duration = 500.0 s`, `dt = 0.05 s`)
  - Identical bundled map CSVs (`./data/maps/{circle,hallway,random}/`)
  - Identical deterministic per-(scene, N, map_id, repeat) random seeds across all methods
  - Single-threaded BLAS per worker (`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`)
  - Crash-safe per-episode JSONL checkpointing & automatic resume
  - Merges strictly fair single-thread 100-step timing from `./results/fair_timing_100steps.json`
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import csv
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from baselines import avocado_step, basic_step, hrvo_step, mppi_orca_step, orca_step, vvs_step
from sim_core import default_workers, list_available_maps, run_episode
from vdrp import VDRPParams, make_vdrp_planner

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
RUNS_JSONL = RESULTS_DIR / "full_benchmark_runs.jsonl"
TIMING_JSON = RESULTS_DIR / "fair_timing_100steps.json"

ALL_METHODS: Tuple[str, ...] = (
    "Basic",
    "VDRP",
    "VVS",
    "ORCA",
    "HRVO",
    "AVOCADO",
    "MPPI-ORCA",
)


def episode_seed(map_id: int, repeat_id: int) -> int:
    """Exact identical deterministic seed shared by ALL methods on (map_id, repeat_id)."""
    return 67890 + int(map_id) * 100 + int(repeat_id) * 10007


def _run_episode_worker(job: Tuple[str, str, int, int, int, float]) -> dict:
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"

    method, scene, n_agents, map_id, repeat_id, sim_duration = job
    if method == "Basic":
        fn = basic_step
    elif method == "VDRP":
        fn = make_vdrp_planner(VDRPParams())
    elif method == "VVS":
        fn = vvs_step
    elif method == "ORCA":
        fn = orca_step
    elif method == "HRVO":
        fn = hrvo_step
    elif method == "AVOCADO":
        fn = avocado_step
    elif method == "MPPI-ORCA":
        fn = mppi_orca_step
    else:
        raise ValueError(f"Unknown method: {method}")

    seed = episode_seed(map_id, repeat_id)
    t0 = time.perf_counter()
    res = run_episode(
        scene=scene,
        n_agents=n_agents,
        map_id=map_id,
        planner_fn=fn,
        seed=seed,
        sim_duration=sim_duration,
        goal_snap_distance=1.5,
        record_emergent=(scene in {"circle", "hallway"}),
    )
    wall_s = time.perf_counter() - t0
    return {
        "method": method,
        "scene": scene,
        "N": int(n_agents),
        "map_id": int(map_id),
        "repeat_id": int(repeat_id),
        "seed": int(seed),
        "sim_duration": float(sim_duration),
        "wall_s": round(wall_s, 3),
        "duan1": float(res["duan1"]),
        "duan2": float(res["duan2"]),
        "duan3": float(res["duan3"]),
        "duan4": float(res["duan4"]),
        "wall1": float(res["wall1"]),
        "Tavg": float(res["Tavg"]),
        "Tmax": float(res["Tmax"]),
        "StdT": float(res["StdT"]),
        "Dist": float(res["Dist"]),
        "unfin": int(res["unfin"]),
        "coherence_pct": float(res.get("coherence_pct", 0.0)),
        "median_offset_m": float(res.get("median_offset_m", 0.0)),
        "delta_lane_m": float(res.get("delta_lane_m", 0.0)),
        "w50_m": float(res.get("w50_m", 0.0)),
    }


def load_completed() -> Dict[Tuple[str, str, int, int, int], dict]:
    done: Dict[Tuple[str, str, int, int, int], dict] = {}
    if RUNS_JSONL.exists():
        for line in RUNS_JSONL.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            done[(r["method"], r["scene"], int(r["N"]), int(r["map_id"]), int(r["repeat_id"]))] = r
    return done


def load_fair_timing() -> Dict[Tuple[str, int, str], dict]:
    out: Dict[Tuple[str, int, str], dict] = {}
    if TIMING_JSON.exists():
        data = json.loads(TIMING_JSON.read_text(encoding="utf-8"))
        for row in data.get("summary", []):
            out[(row["scene"], int(row["N"]), row["method"])] = row
    return out


def export_summary_tables(done: Dict[Tuple[str, str, int, int, int], dict]) -> None:
    timing_map = load_fair_timing()
    grouped: Dict[Tuple[str, int, str], List[dict]] = {}
    for row in done.values():
        grouped.setdefault((row["scene"], int(row["N"]), row["method"]), []).append(row)

    all_summary: Dict[str, List[dict]] = {}
    for scene in ("circle", "hallway", "random"):
        densities = sorted(list_available_maps(scene).keys())
        scene_rows: List[dict] = []
        for n in densities:
            base_rows = grouped.get((scene, n, "Basic"), [])
            base_d1 = float(np.mean([r["duan1"] for r in base_rows])) if base_rows else (n * (n - 1) / 2.0)
            base_d3 = float(np.mean([r["duan3"] for r in base_rows])) if base_rows else (n * (n - 1) / 2.0)
            for method in ALL_METHODS:
                rows = grouped.get((scene, n, method), [])
                if not rows:
                    continue
                d1 = float(np.mean([r["duan1"] for r in rows]))
                d2 = float(np.mean([r["duan2"] for r in rows]))
                d3 = float(np.mean([r["duan3"] for r in rows]))
                d4 = float(np.mean([r["duan4"] for r in rows]))
                w1 = float(np.mean([r["wall1"] for r in rows]))
                ro1 = 100.0 * d1 / max(base_d1, 1e-6)
                ro05 = 100.0 * d3 / max(base_d3, 1e-6)
                t_info = timing_map.get((scene, n, method), {})
                rec = {
                    "scene": scene,
                    "N": n,
                    "method": method,
                    "runs": len(rows),
                    "maps": len({r["map_id"] for r in rows}),
                    "RO1_pct": round(ro1, 3),
                    "RO05_pct": round(ro05, 3),
                    "D1": round(d1, 2),
                    "D2": round(d2, 2),
                    "D3": round(d3, 2),
                    "D4": round(d4, 2),
                    "W1_avg": round(w1, 2),
                    "Tavg_s": round(float(np.mean([r["Tavg"] for r in rows])), 2),
                    "Tmax_s": round(float(np.mean([r["Tmax"] for r in rows])), 2),
                    "StdT_s": round(float(np.mean([r["StdT"] for r in rows])), 2),
                    "Dist_m": round(float(np.mean([r["Dist"] for r in rows])), 2),
                    "Unf_total": int(sum(r["unfin"] for r in rows)),
                    "Unf_runs": int(sum(1 for r in rows if r["unfin"] > 0)),
                    "fair_s_per_100": t_info.get("s_per_100_median", ""),
                    "fair_ms_per_veh": t_info.get("ms_per_veh_median", ""),
                }
                if scene == "circle":
                    rec["Coh_pct"] = round(float(np.mean([r["coherence_pct"] for r in rows])), 2)
                elif scene == "hallway":
                    rec["dLane_m"] = round(float(np.mean([r["delta_lane_m"] for r in rows])), 2)
                    rec["w50_m"] = round(float(np.mean([r["w50_m"] for r in rows])), 2)
                scene_rows.append(rec)

        all_summary[scene] = scene_rows
        if scene_rows:
            out_csv = RESULTS_DIR / f"full_benchmark_{scene}.csv"
            with out_csv.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(scene_rows[0].keys()))
                writer.writeheader()
                writer.writerows(scene_rows)

    (RESULTS_DIR / "full_benchmark_summary.json").write_text(
        json.dumps(all_summary, indent=2), encoding="utf-8"
    )


def build_jobs(
    methods: List[str],
    scenes: List[str],
    circle_repeats: int,
    hallway_repeats: int,
    random_repeats: int,
    sim_duration: float,
) -> List[Tuple[str, str, int, int, int, float]]:
    jobs: List[Tuple[str, str, int, int, int, float]] = []
    rep_map = {"circle": circle_repeats, "hallway": hallway_repeats, "random": random_repeats}
    for method in methods:
        for scene in scenes:
            avail = list_available_maps(scene)
            reps = rep_map[scene]
            for n, mids in sorted(avail.items()):
                for mid in mids:
                    for rep in range(reps):
                        jobs.append((method, scene, n, mid, rep, sim_duration))
    return jobs


def main() -> None:
    parser = argparse.ArgumentParser(description="Full 3-scenario multi-baseline benchmark suite.")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--circle-repeats", type=int, default=4)
    parser.add_argument("--hallway-repeats", type=int, default=4)
    parser.add_argument("--random-repeats", type=int, default=2)
    parser.add_argument("--sim-duration", type=float, default=500.0)
    parser.add_argument("--methods", type=str, default=",".join(ALL_METHODS))
    parser.add_argument("--scenes", type=str, default="circle,hallway,random")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    w = args.workers or default_workers()
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    scenes = [s.strip() for s in args.scenes.split(",") if s.strip()]

    done = load_completed()
    all_jobs = build_jobs(
        methods, scenes, args.circle_repeats, args.hallway_repeats, args.random_repeats, args.sim_duration
    )
    pending = [j for j in all_jobs if (j[0], j[1], j[2], j[3], j[4]) not in done]

    # Schedule fast methods first, then MPPI-ORCA sorted largest-N first (LPT) for optimal multi-core balance
    fast_pending = [j for j in pending if j[0] != "MPPI-ORCA"]
    mppi_pending = sorted([j for j in pending if j[0] == "MPPI-ORCA"], key=lambda x: (-x[2], x[1], x[3], x[4]))
    ordered = fast_pending + mppi_pending

    print(
        f"=== FULL 3-SCENARIO BENCHMARK SUITE ===\n"
        f"Workers={w} | sim_duration={args.sim_duration}s | Total={len(all_jobs)} | "
        f"Already done={len(all_jobs) - len(ordered)} | Pending={len(ordered)} "
        f"(fast={len(fast_pending)}, MPPI={len(mppi_pending)})",
        flush=True,
    )

    if not ordered:
        export_summary_tables(done)
        print("All jobs already completed; summaries refreshed.", flush=True)
        return

    t0 = time.perf_counter()
    completed_now = 0
    last_print = t0
    with ProcessPoolExecutor(max_workers=w) as ex:
        futs = [ex.submit(_run_episode_worker, j) for j in ordered]
        for fut in as_completed(futs):
            rec = fut.result()
            key = (rec["method"], rec["scene"], rec["N"], rec["map_id"], rec["repeat_id"])
            done[key] = rec
            with RUNS_JSONL.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            completed_now += 1
            now = time.perf_counter()
            if completed_now % 25 == 0 or (now - last_print) >= 20.0 or completed_now == len(ordered):
                elapsed = now - t0
                print(
                    f"[{completed_now:4d}/{len(ordered):4d}] elapsed={elapsed:6.1f}s | last={rec['method']:9s} "
                    f"{rec['scene']:7s} N={rec['N']:3d} m={rec['map_id']} r={rec['repeat_id']} "
                    f"D1={rec['duan1']:5.0f} D3={rec['duan3']:4.0f} W1={rec['wall1']:2.0f} "
                    f"Tavg={rec['Tavg']:5.1f} Unf={rec['unfin']} ({rec['wall_s']:.1f}s)",
                    flush=True,
                )
                export_summary_tables(done)
                last_print = now

    export_summary_tables(done)
    print(f"\n[DONE] Full benchmark suite completed ({completed_now} new runs in {time.perf_counter() - t0:.1f}s).", flush=True)


if __name__ == "__main__":
    main()
