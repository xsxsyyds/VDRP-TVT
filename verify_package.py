"""Self-contained integrity, portability, and smoke-test verifier for VDRP_TVT_Release."""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main() -> int:
    print(f"=== VDRP_TVT_Release Verification ===\nRoot: {ROOT}")

    # 1. Check required files
    required = [
        "README.md",
        "requirements.txt",
        ".gitignore",
        "sim_core.py",
        "vdrp.py",
        "baselines.py",
        "benchmark_timing_fair.py",
        "run_full_benchmarks.py",
        "run_ablation.py",
        "run_v2v_degradation.py",
        "verify_package.py",
        "docs/Supplementary_Material_VVS_Parameters.pdf",
        "results/fair_timing_100steps.csv",
        "results/fair_timing_100steps.json",
        "results/fair_timing_100steps.jsonl",
        "results/full_benchmark_circle.csv",
        "results/full_benchmark_hallway.csv",
        "results/full_benchmark_random.csv",
        "results/full_benchmark_summary.json",
        "results/full_benchmark_runs.jsonl",
        "results/ablation_table.csv",
        "results/sensitivity_table.csv",
        "results/ablation_summary.json",
        "results/ablation_runs.jsonl",
        "results/v2v_degradation_summary.csv",
        "results/v2v_degradation_summary.json",
        "results/v2v_degradation_runs.jsonl",
    ]
    missing = [rel for rel in required if not (ROOT / rel).exists()]
    if missing:
        print(f"[FAIL] Missing {len(missing)} required files: {missing}")
        return 1
    print(f"[OK] All {len(required)} required files exist.")

    # 2. Check archived JSONL record counts (5,644 total runs)
    expected_counts = {
        "results/fair_timing_100steps.jsonl": 437,
        "results/full_benchmark_runs.jsonl": 2198,
        "results/ablation_runs.jsonl": 1368,
        "results/v2v_degradation_runs.jsonl": 1641,
    }
    total_records = 0
    for rel, exp in expected_counts.items():
        n_lines = sum(1 for ln in (ROOT / rel).read_text(encoding="utf-8").splitlines() if ln.strip())
        if n_lines != exp:
            print(f"[FAIL] {rel}: expected {exp} records, found {n_lines}")
            return 1
        total_records += n_lines
    print(f"[OK] All {total_records} archived JSONL experiment records verified.")

    # 3. Check zero hardcoded absolute drive paths in Python scripts
    drive_pat = re.compile(r"[A-Za-z]:\\")
    bad_paths = []
    for py in sorted(ROOT.glob("*.py")):
        if py.name == "verify_package.py":
            continue
        text = py.read_text(encoding="utf-8", errors="ignore")
        if drive_pat.search(text):
            bad_paths.append(py.name)
    if bad_paths:
        print(f"[FAIL] Hardcoded drive paths found in: {bad_paths}")
        return 1
    print("[OK] Zero hardcoded drive paths in Python scripts.")

    # 4. Check bundled map inventory
    sys.path.insert(0, str(ROOT))
    from baselines import avocado_step, hrvo_step, orca_step, vvs_step
    from sim_core import list_available_maps, run_episode
    from vdrp import VDRPParams, make_vdrp_planner

    for scene in ("circle", "hallway", "random"):
        maps = list_available_maps(scene)
        total_m = sum(len(v) for v in maps.values())
        print(f"[OK] Maps ({scene:7s}): {len(maps)} densities, {total_m} CSV files -> {sorted(maps.keys())}")

    # 5. Short 3-scene smoke test (sim_duration=10 s) for VDRP, VVS, ORCA, HRVO, AVOCADO
    vdrp_fn = make_vdrp_planner(VDRPParams())
    for scene, n in (("circle", 20), ("hallway", 20), ("random", 25)):
        r_vdrp = run_episode(scene, n, 0, vdrp_fn, seed=67890, sim_duration=10.0)
        r_vvs = run_episode(scene, n, 0, vvs_step, seed=67890, sim_duration=10.0)
        r_orca = run_episode(scene, n, 0, orca_step, seed=67890, sim_duration=10.0)
        r_hrvo = run_episode(scene, n, 0, hrvo_step, seed=67890, sim_duration=10.0)
        r_avo = run_episode(scene, n, 0, avocado_step, seed=67890, sim_duration=10.0)
        print(
            f"[OK] Smoke ({scene:7s} N={n:2d}): "
            f"VDRP(D1={r_vdrp['duan1']:.0f},dist={r_vdrp['Dist']:.1f}) | "
            f"VVS(D1={r_vvs['duan1']:.0f},dist={r_vvs['Dist']:.1f}) | "
            f"ORCA(D1={r_orca['duan1']:.0f},dist={r_orca['Dist']:.1f}) | "
            f"HRVO(D1={r_hrvo['duan1']:.0f},dist={r_hrvo['Dist']:.1f}) | "
            f"AVOCADO(D1={r_avo['duan1']:.0f},dist={r_avo['Dist']:.1f})"
        )

    print("=== ALL CHECKS PASSED — PACKAGE IS READY FOR PUBLIC RELEASE ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
