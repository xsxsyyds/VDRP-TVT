"""Full 3-scenario V2V position-message degradation experiment for VDRP vs VVS.

Experimental grid:
  - Packet loss rates:  l in {0.0, 0.1, 0.2, 0.3, 0.5}
  - Position noise std: sigma in {0.0, 0.05, 0.10, 0.20, 0.40} m
  - Complete-loss anchor: (l = 1.0, sigma = 0.0)
  - Total 26 degradation conditions per (scene, N)
  - Scenarios & densities:
      * Circle:  N in {100, 120, 140}, 1 map x 4 repeats, sim_duration = 100 s
      * Hallway: N in {100, 120, 140}, 2 maps x 4 repeats, sim_duration = 200 s
      * Random:  N in {100, 150, 200}, 2 maps x 4 repeats, sim_duration = 100 s
  - Evaluates VDRP across the full 26-condition grid (all 3 scenes x 3 densities)
    PLUS VVS across key anchor conditions (loss in {0.0, 0.2, 0.5} x noise in {0.0, 0.2, 0.4} + 1.0)
    with identical seeds for direct side-by-side comparison.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from baselines import vvs_step
from sim_core import default_workers, run_episode
from vdrp import VDRPParams, make_vdrp_planner

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
V2V_JSONL = RESULTS_DIR / "v2v_degradation_runs.jsonl"
V2V_CSV = RESULTS_DIR / "v2v_degradation_summary.csv"
V2V_JSON = RESULTS_DIR / "v2v_degradation_summary.json"

LOSS_RATES = (0.0, 0.10, 0.20, 0.30, 0.50)
NOISE_STDS = (0.0, 0.05, 0.10, 0.20, 0.40)

VVS_LOSS_ANCHORS = (0.0, 0.20, 0.50)
VVS_NOISE_ANCHORS = (0.0, 0.20, 0.40)

BASE_SEED = 20260812


def _v2v_seed(scene: str, n: int, mid: int, loss: float, noise: float, rep: int) -> int:
    sc_id = {"circle": 1, "hallway": 2, "random": 3}[scene]
    return BASE_SEED + sc_id * 1000000 + n * 1000 + mid * 100 + int(round(loss * 100)) * 10 + int(round(noise * 100)) + rep * 7919


def _worker(job):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    method, scene, n, mid, loss, noise, rep, dur = job
    fn = vvs_step if method == "VVS" else make_vdrp_planner(VDRPParams())
    seed = _v2v_seed(scene, n, mid, loss, noise, rep)
    res = run_episode(
        scene=scene,
        n_agents=n,
        map_id=mid,
        planner_fn=fn,
        seed=seed,
        sim_duration=dur,
        goal_snap_distance=1.5,
        record_emergent=False,
        packet_loss_rate=loss,
        position_noise_std=noise,
    )
    return {
        "method": method,
        "scene": scene,
        "N": int(n),
        "map_id": int(mid),
        "loss": float(loss),
        "noise": float(noise),
        "repeat_id": int(rep),
        "seed": int(seed),
        "sim_duration": float(dur),
        "duan1": float(res["duan1"]),
        "duan3": float(res["duan3"]),
        "wall1": float(res["wall1"]),
        "Tavg": float(res["Tavg"]),
        "Tmax": float(res["Tmax"]),
        "Dist": float(res["Dist"]),
        "unfin": int(res["unfin"]),
    }


def load_done() -> Dict[Tuple[str, str, int, int, float, float, int], dict]:
    done = {}
    if V2V_JSONL.exists():
        for line in V2V_JSONL.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            key = (r["method"], r["scene"], int(r["N"]), int(r["map_id"]), float(r["loss"]), float(r["noise"]), int(r["repeat_id"]))
            done[key] = r
    return done


def summarize(done: Dict[Tuple[str, str, int, int, float, float, int], dict]) -> None:
    grp: Dict[Tuple[str, str, int, float, float], List[dict]] = {}
    for r in done.values():
        grp.setdefault((r["method"], r["scene"], int(r["N"]), float(r["loss"]), float(r["noise"])), []).append(r)

    rows_out: List[dict] = []
    for method in ("VDRP", "VVS"):
        for scene in ("circle", "hallway", "random"):
            keys = sorted({(k[2], k[3], k[4]) for k in grp if k[0] == method and k[1] == scene})
            for n, loss, noise in keys:
                rows = grp[(method, scene, n, loss, noise)]
                pairs = n * (n - 1) / 2.0
                d1 = float(np.mean([r["duan1"] for r in rows]))
                d3 = float(np.mean([r["duan3"] for r in rows]))
                rows_out.append(
                    {
                        "method": method,
                        "scene": scene,
                        "N": n,
                        "loss": loss,
                        "noise": noise,
                        "runs": len(rows),
                        "R1_pair_pct": round(100.0 * d1 / pairs, 4),
                        "R05_pair_pct": round(100.0 * d3 / pairs, 4),
                        "D1": round(d1, 2),
                        "D3": round(d3, 2),
                        "W1_avg": round(float(np.mean([r["wall1"] for r in rows])), 2),
                        "Tavg_s": round(float(np.mean([r["Tavg"] for r in rows])), 2),
                        "Tmax_s": round(float(np.mean([r["Tmax"] for r in rows])), 2),
                        "Unf_total": int(sum(r["unfin"] for r in rows)),
                    }
                )

    if rows_out:
        with V2V_CSV.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
            w.writeheader()
            w.writerows(rows_out)
    V2V_JSON.write_text(json.dumps(rows_out, indent=2), encoding="utf-8")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    w = default_workers()
    done = load_done()

    scene_specs = [
        ("circle", [100, 120, 140], [0], 4, 100.0),
        ("hallway", [100, 120, 140], [0, 1], 4, 200.0),
        ("random", [100, 150, 200], [0, 1], 4, 100.0),
    ]

    full_conds = [(l, s) for l in LOSS_RATES for s in NOISE_STDS] + [(1.0, 0.0)]
    vvs_conds = [(l, s) for l in VVS_LOSS_ANCHORS for s in VVS_NOISE_ANCHORS] + [(1.0, 0.0)]

    jobs = []
    # Full 26-condition V2V grid for VDRP across ALL 3 scenarios & 3 densities (1,560 runs)
    for scene, ns, mids, reps, dur in scene_specs:
        for n in ns:
            for mid in mids:
                for rep in range(reps):
                    for loss, noise in full_conds:
                        if ("VDRP", scene, n, mid, loss, noise, rep) not in done:
                            jobs.append(("VDRP", scene, n, mid, loss, noise, rep, dur))
    # Focused VVS direct anchor comparison at N=100 across all 3 scenes (map_0, 2 repeats)
    for scene, dur in (("circle", 100.0), ("hallway", 200.0), ("random", 100.0)):
        for rep in range(2):
            for loss, noise in vvs_conds:
                if ("VVS", scene, 100, 0, loss, noise, rep) not in done:
                    jobs.append(("VVS", scene, 100, 0, loss, noise, rep, dur))

    print(f"=== FULL 3-SCENARIO V2V DEGRADATION SUITE ===\nWorkers={w} | Pending={len(jobs)} | Done={len(done)}", flush=True)
    t0 = time.perf_counter()
    if jobs:
        cnt = 0
        with ProcessPoolExecutor(max_workers=w) as ex:
            futs = [ex.submit(_worker, j) for j in jobs]
            for fut in as_completed(futs):
                rec = fut.result()
                key = (rec["method"], rec["scene"], rec["N"], rec["map_id"], rec["loss"], rec["noise"], rec["repeat_id"])
                done[key] = rec
                with V2V_JSONL.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                cnt += 1
                if cnt % 100 == 0 or cnt == len(jobs):
                    print(f"  [{cnt:4d}/{len(jobs):4d}] elapsed={time.perf_counter()-t0:6.1f}s", flush=True)
                    summarize(done)
    summarize(done)
    print(f"[DONE] V2V degradation suite completed in {time.perf_counter()-t0:.1f}s. Saved: {V2V_CSV}", flush=True)


if __name__ == "__main__":
    main()
