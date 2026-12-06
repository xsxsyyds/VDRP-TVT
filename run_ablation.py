"""Comprehensive ablation & +/-15% parameter sensitivity study for VDRP.

Covers ALL 3 scenarios (Circle, Hallway, Random) under identical physics (sim_duration=500s,
same maps & deterministic seeds) with crash-safe JSONL checkpointing.
"""

from __future__ import annotations

import os
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import csv
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np

from sim_core import default_workers, list_available_maps, run_episode
from vdrp import VDRPParams, make_vdrp_planner

ROOT = Path(__file__).resolve().parent
RESULTS_DIR = ROOT / "results"
ABL_JSONL = RESULTS_DIR / "ablation_runs.jsonl"
ABL_CSV = RESULTS_DIR / "ablation_table.csv"
SENS_CSV = RESULTS_DIR / "sensitivity_table.csv"
OUT_JSON = RESULTS_DIR / "ablation_summary.json"

P_NOM = VDRPParams()

ABLATION_VARIANTS: List[Tuple[str, dict, dict]] = [
    ("Full_VDRP", P_NOM.__dict__, {}),
    ("wo_Stage1_BVC", P_NOM.__dict__, {"enable_bvc_guidance": False}),
    ("wo_Stage2_PPRSF", {**P_NOM.__dict__, "pred_horizon": 0.0}, {}),
    ("wo_RightBias", {**P_NOM.__dict__, "right_bias_angle": 0.0}, {}),
    ("wo_AdaptiveStatR", P_NOM.__dict__, {"enable_speed_adaptive_radius": False}),
    ("wo_TurnArcWallCBF", P_NOM.__dict__, {"enable_turning_arc_wall_cbf": False}),
    ("wo_LongitudinalCBF", P_NOM.__dict__, {"enable_longitudinal_cbf": False}),
]


def build_sensitivity_variants() -> List[Tuple[str, dict, dict]]:
    out: List[Tuple[str, dict, dict]] = [("nominal", P_NOM.__dict__, {})]
    for pname in ("buffer_radius", "lookahead", "right_bias_angle", "pred_horizon", "time_headway"):
        base = getattr(P_NOM, pname)
        for tag, fac in (("-15%", 0.85), ("+15%", 1.15)):
            pd = dict(P_NOM.__dict__)
            pd[pname] = base * fac
            out.append((f"{pname}{tag}", pd, {}))
    return out


def _seed(map_id: int, rep: int) -> int:
    return 67890 + int(map_id) * 100 + int(rep) * 10007


def _worker(job):
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["NUMEXPR_NUM_THREADS"] = "1"
    study, variant, scene, n, mid, rep, pdict, kw = job
    fn = make_vdrp_planner(VDRPParams(**pdict), **kw)
    seed = _seed(mid, rep)
    res = run_episode(
        scene=scene,
        n_agents=n,
        map_id=mid,
        planner_fn=fn,
        seed=seed,
        sim_duration=500.0,
        goal_snap_distance=1.5,
        record_emergent=(scene in {"circle", "hallway"}),
    )
    return {
        "study": study,
        "variant": variant,
        "scene": scene,
        "N": int(n),
        "map_id": int(mid),
        "repeat_id": int(rep),
        "seed": int(seed),
        "duan1": float(res["duan1"]),
        "duan3": float(res["duan3"]),
        "wall1": float(res["wall1"]),
        "Tavg": float(res["Tavg"]),
        "Tmax": float(res["Tmax"]),
        "StdT": float(res["StdT"]),
        "Dist": float(res["Dist"]),
        "unfin": int(res["unfin"]),
        "coherence_pct": float(res.get("coherence_pct", 0.0)),
        "delta_lane_m": float(res.get("delta_lane_m", 0.0)),
    }


def load_done() -> Dict[Tuple[str, str, str, int, int, int], dict]:
    done = {}
    if ABL_JSONL.exists():
        for line in ABL_JSONL.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            done[(r["study"], r["variant"], r["scene"], int(r["N"]), int(r["map_id"]), int(r["repeat_id"]))] = r
    return done


def summarize(done: Dict[Tuple[str, str, str, int, int, int], dict]) -> None:
    # Load Basic denominators if full_benchmark_summary.json exists
    basic_d1: Dict[Tuple[str, int], float] = {}
    basic_d3: Dict[Tuple[str, int], float] = {}
    fb_path = RESULTS_DIR / "full_benchmark_summary.json"
    if fb_path.exists():
        fb = json.loads(fb_path.read_text(encoding="utf-8"))
        for sc, rows in fb.items():
            for r in rows:
                if r["method"] == "Basic":
                    basic_d1[(sc, int(r["N"]))] = float(r["D1"])
                    basic_d3[(sc, int(r["N"]))] = float(r["D3"])

    def agg_study(study_name: str, order: List[str]) -> List[dict]:
        grp: Dict[Tuple[str, str, int], List[dict]] = {}
        for r in done.values():
            if r["study"] == study_name:
                grp.setdefault((r["variant"], r["scene"], int(r["N"])), []).append(r)
        out_rows = []
        for sc in ("circle", "hallway", "random"):
            ns = sorted({k[2] for k in grp if k[1] == sc})
            for n in ns:
                b1 = basic_d1.get((sc, n), n * (n - 1) / 2.0)
                b3 = basic_d3.get((sc, n), n * (n - 1) / 2.0)
                for v in order:
                    rows = grp.get((v, sc, n), [])
                    if not rows:
                        continue
                    d1 = float(np.mean([r["duan1"] for r in rows]))
                    d3 = float(np.mean([r["duan3"] for r in rows]))
                    out_rows.append(
                        {
                            "scene": sc,
                            "N": n,
                            "variant": v,
                            "runs": len(rows),
                            "RO1_pct": round(100.0 * d1 / max(b1, 1e-6), 3),
                            "RO05_pct": round(100.0 * d3 / max(b3, 1e-6), 3),
                            "D1": round(d1, 2),
                            "D3": round(d3, 2),
                            "W1_avg": round(float(np.mean([r["wall1"] for r in rows])), 2),
                            "Tavg_s": round(float(np.mean([r["Tavg"] for r in rows])), 2),
                            "Tmax_s": round(float(np.mean([r["Tmax"] for r in rows])), 2),
                            "Dist_m": round(float(np.mean([r["Dist"] for r in rows])), 2),
                            "Unf_total": int(sum(r["unfin"] for r in rows)),
                            "Coh_pct": round(float(np.mean([r["coherence_pct"] for r in rows])), 2) if sc == "circle" else "",
                            "dLane_m": round(float(np.mean([r["delta_lane_m"] for r in rows])), 2) if sc == "hallway" else "",
                        }
                    )
        return out_rows

    abl_rows = agg_study("ablation", [v[0] for v in ABLATION_VARIANTS])
    sens_rows = agg_study("sensitivity", [v[0] for v in build_sensitivity_variants()])

    for path, rows in ((ABL_CSV, abl_rows), (SENS_CSV, sens_rows)):
        if rows:
            with path.open("w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
                w.writeheader()
                w.writerows(rows)

    OUT_JSON.write_text(json.dumps({"ablation": abl_rows, "sensitivity": sens_rows}, indent=2), encoding="utf-8")


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    w = default_workers()
    done = load_done()

    # Ablation design across all 3 scenarios
    abl_cases = [
        ("circle", [60, 80, 100, 120, 140], 1, 4),
        ("hallway", [60, 80, 100, 120, 140], 5, 2),
        ("random", [100, 150, 200, 250, 300], 5, 2),
    ]
    # Sensitivity design (+/-15% on all 5 parameters across representative high densities)
    sens_cases = [
        ("circle", [100, 140], 1, 4),
        ("hallway", [100, 140], 5, 2),
        ("random", [150, 200], 5, 2),
    ]

    jobs = []
    for vname, pdict, kw in ABLATION_VARIANTS:
        for sc, ns, max_m, reps in abl_cases:
            avail = list_available_maps(sc)
            for n in ns:
                for mid in avail[n][:max_m]:
                    for rep in range(reps):
                        key = ("ablation", vname, sc, n, mid, rep)
                        if key not in done:
                            jobs.append(("ablation", vname, sc, n, mid, rep, pdict, kw))

    for vname, pdict, kw in build_sensitivity_variants():
        for sc, ns, max_m, reps in sens_cases:
            avail = list_available_maps(sc)
            for n in ns:
                for mid in avail[n][:max_m]:
                    for rep in range(reps):
                        key = ("sensitivity", vname, sc, n, mid, rep)
                        if key not in done:
                            jobs.append(("sensitivity", vname, sc, n, mid, rep, pdict, kw))

    print(f"=== VDRP ABLATION & SENSITIVITY SUITE ===\nWorkers={w} | Pending={len(jobs)} | Done={len(done)}", flush=True)
    t0 = time.perf_counter()
    if jobs:
        cnt = 0
        with ProcessPoolExecutor(max_workers=w) as ex:
            futs = [ex.submit(_worker, j) for j in jobs]
            for fut in as_completed(futs):
                rec = fut.result()
                key = (rec["study"], rec["variant"], rec["scene"], rec["N"], rec["map_id"], rec["repeat_id"])
                done[key] = rec
                with ABL_JSONL.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec) + "\n")
                cnt += 1
                if cnt % 50 == 0 or cnt == len(jobs):
                    print(f"  [{cnt:4d}/{len(jobs):4d}] elapsed={time.perf_counter()-t0:6.1f}s", flush=True)
                    summarize(done)
    summarize(done)
    print(f"[DONE] Ablation & sensitivity completed in {time.perf_counter()-t0:.1f}s. Saved: {ABL_CSV}, {SENS_CSV}", flush=True)


if __name__ == "__main__":
    main()
