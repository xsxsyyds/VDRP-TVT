# Voronoi-Guided Decentralized Reciprocal Planning (VDRP)

Official open-source implementation and 5,644-run benchmark archive for the paper:

> **Voronoi-Guided Decentralized Reciprocal Planning for Dense Connected Low-Speed Vehicle Fleets Under Imperfect V2V Communication**  
> Yao Xiao, Jiaming Fu, Yi Luo, Yuhuan Lu, and Chen Xiong  
> *Submitted to IEEE Transactions on Vehicular Technology (TVT)*

## Overview

**VDRP** is a two-stage decentralized motion planner for dense connected low-speed vehicle fleets operating in unchannelized spaces under kinematic bicycle constraints and imperfect, **position-only V2V communication**. The entire planner is governed by **five scenario-invariant physical parameters** without per-scenario tuning:

| Parameter | Symbol | Value | Physical Role |
| :--- | :---: | :---: | :--- |
| Cruising buffer radius | `buffer_radius` ($r_b$) | `0.95 m` | Moving-traffic half-clearance |
| BVC lookahead horizon | `lookahead` ($L$) | `7.0 m` | Stage 1 projection reach |
| Right-hand bias angle | `right_bias_angle` ($\beta_{\max}$) | `24°` (`0.4189 rad`) | Stage 1 clockwise symmetry prior |
| Cone prediction horizon | `pred_horizon` ($\tau_p$) | `3.0 s` | Stage 2 reciprocal collision lookahead |
| Unified time headway | `time_headway` ($\tau_s$) | `0.45 s` | BVC velocity shift, turning-arc wall CBF & 1-D heading CBF |

### Architecture
1. **Module 0 (`vdrp.py`)**: Position-only irregular-interval critically damped $\alpha$--$\beta$ tracker with damped inertial hold across V2V packet dropouts.
2. **Stage 1 (`vdrp.py`)**: Local Sutherland--Hodgman Buffered Voronoi Cell (BVC) construction and clockwise-biased lookahead projection (with symmetric V-wedge escape).
3. **Stage 2 (`vdrp.py`)**: Position-Predicted Reciprocal Safety Filter (PP-RSF) coupling exact nonholonomic turning-arc corridor wall CBF constraints, speed-adaptive reciprocal collision cones in a 2-D LP, and a 1-D longitudinal heading-aligned CBF.
4. **Baselines (`baselines.py`)**: Identical kinematic bicycle execution (`sim_core.py`) and shared scalar 2-D LP kernel across **Basic**, **VVS** (Voronoi Vertex-Scoring baseline; full 28-parameter specification documented in [`docs/Supplementary_Material_VVS_Parameters.pdf`](docs/Supplementary_Material_VVS_Parameters.pdf)), **ORCA**, **HRVO**, **AVOCADO**, and **MPPI-ORCA**.

## Repository Structure

```text
VDRP_TVT_Release/
├── sim_core.py                              # Kinematic bicycle simulator, map loader, V2V degradation & metrics
├── vdrp.py                                  # Unified 5-parameter VDRP planner (Module 0 + Stage 1 + Stage 2)
├── baselines.py                             # Shared scalar 2-D LP kernel + Basic, VVS, ORCA, HRVO, AVOCADO, MPPI-ORCA
├── benchmark_timing_fair.py                 # Single-thread 100-step planning latency benchmark (437 runs)
├── run_full_benchmarks.py                   # Full 3-scenario, all-density, 7-method benchmark suite (2,198 runs)
├── run_ablation.py                          # 6-component ablation & +/-15% sensitivity suite (1,368 runs)
├── run_v2v_degradation.py                   # 26-condition V2V packet-loss & noise sweep: VDRP vs VVS (1,641 runs)
├── verify_package.py                        # Self-contained integrity, portability & 3-scene smoke verifier
├── requirements.txt                         # Minimal Python dependencies (numpy, scipy)
├── docs/
│   └── Supplementary_Material_VVS_Parameters.pdf
├── data/
│   └── maps/
│       ├── circle/                          # Antipodal convergence maps (N = 20..140)
│       ├── hallway/                         # Bidirectional corridor counter-flow maps (N = 20..140)
│       └── random/                          # Open-space random crossing maps (N = 25..300, 73 maps)
└── results/                                 # Complete archived CSV, JSON, and per-episode JSONL outputs (5,644 runs)
    ├── fair_timing_100steps.{csv,json,jsonl}
    ├── full_benchmark_{circle,hallway,random}.csv
    ├── full_benchmark_summary.json
    ├── full_benchmark_runs.jsonl
    ├── ablation_table.csv
    ├── sensitivity_table.csv
    ├── ablation_summary.json
    ├── ablation_runs.jsonl
    └── v2v_degradation_{summary.csv,summary.json,runs.jsonl}
```

## Quick Start

### 1. Environment Setup
Tested with Python 3.10+ (`numpy`, `scipy` only):
```bash
pip install -r requirements.txt
```

### 2. Verify Installation & Archived Results
Checks all required files, all 5,644 archived JSONL records, bundled map inventory, and runs a 3-scene smoke test for `VDRP`, `VVS`, `ORCA`, `HRVO`, and `AVOCADO`:
```bash
python verify_package.py
```

### 3. Reproduce Experiments
All experiment runners use strictly relative paths, single-threaded BLAS (`OMP_NUM_THREADS=1`), deterministic seeds, and crash-safe JSONL resume (if existing `results/*.jsonl` files are present, completed episodes are skipped automatically; move or rename `results/` to run from scratch):

```bash
# Single-thread 100-step planning-time benchmark (437 runs)
python benchmark_timing_fair.py

# Full 3-scenario multi-baseline benchmark suite (2,198 runs)
python run_full_benchmarks.py

# Component ablation & +/-15% parameter sensitivity study (1,368 runs)
python run_ablation.py

# V2V packet-loss & Gaussian noise degradation suite: VDRP vs VVS (1,641 runs)
python run_v2v_degradation.py
```

## Archived Results Summary (5,644 Runs)

- **Main multi-baseline suite (`results/full_benchmark_*.csv`)**: 2,198 episodes across Circle ($N=20\text{--}140$), Hallway ($N=20\text{--}140$), and Random ($N=25\text{--}300$, 73 maps).
- **Single-thread fair timing (`results/fair_timing_100steps.csv`)**: 437 interleaved 100-step timing trials (`0.042--0.071 ms/vehicle/step` for VDRP).
- **Ablation & sensitivity (`results/ablation_table.csv`, `results/sensitivity_table.csv`)**: 1,368 episodes isolating each of the 6 modules and verifying flat $\pm 15\%$ parameter sensitivity.
- **Imperfect V2V links (`results/v2v_degradation_summary.csv`)**: 1,641 episodes spanning packet loss $\ell \in \{0, 0.1, 0.2, 0.3, 0.5, 1.0\}$ and Gaussian positioning noise $\sigma \in \{0, 0.05, 0.10, 0.20, 0.40\}$ m.

## License

This repository is released under the [MIT License](LICENSE).
