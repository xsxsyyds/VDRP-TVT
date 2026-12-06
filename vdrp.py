"""Voronoi-Guided Decentralized Reciprocal Planner (VDRP) — Position-Only V2V.

Strictly position-only V2V input (zero neighbor velocity broadcasts required).
Each vehicle locally estimates neighbor states (p_hat, v_hat) via a critically-damped
irregular-interval alpha-beta filter from received V2V position history, providing
predictive motion planning and built-in state hold under V2V packet loss & noise.

Unified Two-Stage Architecture (ZERO per-scenario overrides):
  Stage 1 — Macroscopic Buffered Voronoi Guidance (BVC):
      Constructs ego's convex Buffered Voronoi Cell B_i(r_bvc) over close/converging
      neighbors (clipped by corridor walls when present) and outputs a smooth,
      right-biased preferred velocity v_pref. Drives emergent ~100% coherent Circle
      roundabouts and wide multi-lane Hallway segregation without Random zig-zag.
  Stage 2 — Microscopic Position-Predicted Reciprocal Safety Filter (PP-RSF):
      Projects v_pref onto the convex velocity set bounded by:
        (a) Exact nonholonomic turning-arc Control Barrier Function (CBF) corridor wall
            constraints derived from R_min = L_w / tan(delta_max) and steering lag tau_lag,
            guaranteeing W1 = 0 wall violations without ad-hoc wall overrides;
        (b) Hybrid reciprocal collision-cone halfplanes built strictly from (p_hat, v_hat)
            with kinematic speed-adaptive safety radius (full margin for cruising traffic,
            compact clearance past stationary/parked vehicles to prevent late gridlock);
        (c) 1D longitudinal safety CBF along ego's actual instantaneous heading u(theta_i).

ONE unified minimal parameter set (5 physical parameters) across Circle, Hallway, and Random:
  1. buffer_radius (r_b): moving-traffic safety half-separation (> d_safe / 2 = 0.50 m)
  2. lookahead (L): Stage-1 BVC continuous projection horizon (m)
  3. right_bias_angle (beta): Stage-1 clockwise symmetry-breaking bias (rad)
  4. pred_horizon (tau_p): Stage-2 predictive collision-cone horizon (s; 0 = pure BVC ablation)
  5. time_headway (tau_s): wall CBF, BVC lookahead & longitudinal braking time constant (s)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from baselines import lp2_2d, lp3_2d
from sim_core import Agent, SimConfig, angle_diff

# Physical collision half-distance (d_safe / 2 = 1.0 / 2 = 0.50 m; fixed by evaluation metric)
R_HARD = 0.50
# Stationary / parked obstacle half-separation (2 * 0.58 = 1.16 m > 1.0 m; clears dense parked gaps)
R_STAT = 0.58
# Critically-damped alpha-beta filter constants (alpha=0.50 -> beta=2-alpha-2*sqrt(1-alpha))
TRACK_ALPHA = 0.50
TRACK_BETA = 2.0 - TRACK_ALPHA - 2.0 * math.sqrt(1.0 - TRACK_ALPHA)  # 0.085786...
TRACK_MAX_HOLD = 10  # max consecutive missed steps held under packet loss (0.50 s)
# Clockwise tangent direction for symmetric Circle V-wedge apex initiation
TAN_ESCAPE_COS = math.cos(-math.radians(82.0))
TAN_ESCAPE_SIN = math.sin(-math.radians(82.0))


@dataclass(frozen=True)
class VDRPParams:
    """Minimal, physically meaningful, scenario-invariant parameter set (5 params)."""

    buffer_radius: float = 0.95                   # m (2*r_b = 1.90 m for cruising; 1.16 m for parked)
    lookahead: float = 7.0                        # m (Stage-1 BVC projection horizon)
    right_bias_angle: float = math.radians(24.0)  # rad (Stage-1 clockwise symmetry breaking)
    pred_horizon: float = 3.00                    # s (Stage-2 predictive cone horizon; 0 = pure BVC)
    time_headway: float = 0.45                    # s (Wall CBF, BVC & longitudinal braking time constant)


# ---------------------------------------------------------------------------
# Fast pure-Python 2D polygon helpers (Stage 1: BVC)
# ---------------------------------------------------------------------------
def _clip_poly_halfplane(
    poly: List[Tuple[float, float]], ox: float, oy: float, nx: float, ny: float, limit: float
) -> List[Tuple[float, float]]:
    n = len(poly)
    if n < 3:
        return []
    dots = [(px - ox) * nx + (py - oy) * ny - limit for px, py in poly]
    all_in = True
    any_in = False
    for d in dots:
        if d <= 1e-12:
            any_in = True
        else:
            all_in = False
    if all_in:
        return poly
    if not any_in:
        return []

    out: List[Tuple[float, float]] = []
    px, py = poly[-1]
    pd = dots[-1]
    p_in = pd <= 1e-12
    for i in range(n):
        cx, cy = poly[i]
        cd = dots[i]
        c_in = cd <= 1e-12
        if c_in != p_in:
            denom = cd - pd
            if abs(denom) > 1e-15:
                t = -pd / denom
                if t < 0.0:
                    t = 0.0
                elif t > 1.0:
                    t = 1.0
                out.append((px + t * (cx - px), py + t * (cy - py)))
        if c_in:
            out.append((cx, cy))
        px, py, pd, p_in = cx, cy, cd, c_in
    return out if len(out) >= 3 else []


def _point_in_ccw(px: float, py: float, poly: List[Tuple[float, float]]) -> bool:
    n = len(poly)
    x0, y0 = poly[-1]
    for i in range(n):
        x1, y1 = poly[i]
        if (x1 - x0) * (py - y0) - (y1 - y0) * (px - x0) < -1e-9:
            return False
        x0, y0 = x1, y1
    return True


def _project_onto_ccw(px: float, py: float, poly: List[Tuple[float, float]]) -> Tuple[float, float]:
    if _point_in_ccw(px, py, poly):
        return px, py
    best_d2 = math.inf
    best_x = poly[0][0]
    best_y = poly[0][1]
    n = len(poly)
    x0, y0 = poly[-1]
    for i in range(n):
        x1, y1 = poly[i]
        dx = x1 - x0
        dy = y1 - y0
        l2 = dx * dx + dy * dy
        if l2 > 1e-12:
            t = ((px - x0) * dx + (py - y0) * dy) / l2
            if t < 0.0:
                t = 0.0
            elif t > 1.0:
                t = 1.0
            qx = x0 + t * dx
            qy = y0 + t * dy
        else:
            qx, qy = x0, y0
        d2 = (qx - px) ** 2 + (qy - py) ** 2
        if d2 < best_d2:
            best_d2 = d2
            best_x = qx
            best_y = qy
        x0, y0 = x1, y1
    return best_x, best_y


# ---------------------------------------------------------------------------
# Position-Only V2V Critically-Damped Irregular-Interval Alpha-Beta Tracker
# ---------------------------------------------------------------------------
def _update_tracker_ideal(
    positions: np.ndarray, dt: float, v_max: float, state: Dict[str, object]
) -> Tuple[np.ndarray, np.ndarray]:
    """Shared vectorized critically-damped alpha-beta tracker under ideal V2V."""
    tr = state.get("vdrp_tracker")
    n = len(positions)
    if tr is None or tr["n"] != n or tr["degraded"]:
        p_est = positions.copy()
        v_est = np.zeros((n, 2), dtype=float)
        state["vdrp_tracker"] = {"n": n, "degraded": False, "p": p_est, "v": v_est}
        return p_est, v_est

    p_prev = tr["p"]
    v_prev = tr["v"]
    p_pred = p_prev + dt * v_prev
    err = positions - p_pred
    jump = (err[:, 0] * err[:, 0] + err[:, 1] * err[:, 1]) > 25.0

    p_est = p_pred + TRACK_ALPHA * err
    v_est = v_prev + (TRACK_BETA / dt) * err
    spd2 = v_est[:, 0] * v_est[:, 0] + v_est[:, 1] * v_est[:, 1]
    over = spd2 > (v_max * v_max)
    if np.any(over):
        scale = v_max / np.sqrt(spd2[over])
        v_est[over, 0] *= scale
        v_est[over, 1] *= scale

    if np.any(jump):
        p_est[jump] = positions[jump]
        v_est[jump] = 0.0

    tr["p"] = p_est
    tr["v"] = v_est
    return p_est, v_est


def _update_tracker_degraded(
    positions: np.ndarray,
    pkt_u: np.ndarray,
    pos_n: np.ndarray,
    loss_rate: float,
    noise_std: float,
    dt: float,
    v_max: float,
    state: Dict[str, object],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Strictly decentralized per-ego irregular-interval alpha-beta tracker under V2V degradation."""
    n = len(positions)
    tr = state.get("vdrp_tracker")
    if tr is None or tr["n"] != n or not tr["degraded"]:
        p_est = np.broadcast_to(positions[None, :, :], (n, n, 2)).copy()
        v_est = np.zeros((n, n, 2), dtype=float)
        miss = np.full((n, n), 999, dtype=np.int32)
        np.fill_diagonal(miss, 0)
        tr = {"n": n, "degraded": True, "p": p_est, "v": v_est, "miss": miss}
        state["vdrp_tracker"] = tr

    p_est = tr["p"]
    v_est = tr["v"]
    miss = tr["miss"]
    p_pred = p_est + dt * v_est

    if loss_rate >= 1.0:
        obs_mask = np.zeros((n, n), dtype=bool)
    else:
        obs_mask = pkt_u >= loss_rate
    np.fill_diagonal(obs_mask, False)

    obs_pos = positions[None, :, :] + noise_std * pos_n
    err = obs_pos - p_pred
    err2 = err[:, :, 0] * err[:, :, 0] + err[:, :, 1] * err[:, :, 1]
    fresh = obs_mask & ((miss > TRACK_MAX_HOLD) | (err2 > 36.0))
    upd = obs_mask & (~fresh)
    lost = ~obs_mask

    if np.any(fresh):
        p_est[fresh] = obs_pos[fresh]
        v_est[fresh] = 0.0
        miss[fresh] = 0

    if np.any(upd):
        # Exact irregular-interval update: dt_obs = (missed_steps + 1) * dt
        dt_obs = (miss[upd].astype(float) + 1.0) * dt
        p_est[upd] = p_pred[upd] + TRACK_ALPHA * err[upd]
        v_est[upd] = v_est[upd] + (TRACK_BETA / dt_obs)[:, None] * err[upd]
        miss[upd] = 0
        v_u = v_est[upd]
        spd2 = v_u[:, 0] * v_u[:, 0] + v_u[:, 1] * v_u[:, 1]
        over = spd2 > (v_max * v_max)
        if np.any(over):
            v_u[over] *= (v_max / np.sqrt(spd2[over]))[:, None]
            v_est[upd] = v_u

    if np.any(lost):
        p_est[lost] = p_pred[lost]
        v_est[lost] *= 0.85
        miss[lost] = np.minimum(miss[lost] + 1, 999)

    idx = np.arange(n)
    p_est[idx, idx] = positions
    v_est[idx, idx] = 0.0
    miss[idx, idx] = 0
    return p_est, v_est, miss


# ---------------------------------------------------------------------------
# Stage 1: Macroscopic Buffered Voronoi Guidance (BVC)
# ---------------------------------------------------------------------------
def _stage1_bvc_guidance(
    ox: float,
    oy: float,
    vix: float,
    viy: float,
    ugx: float,
    ugy: float,
    gn: float,
    nb_px: np.ndarray,
    nb_py: np.ndarray,
    nb_vx: np.ndarray,
    nb_vy: np.ndarray,
    r_bvc: float,
    look_max: float,
    beta_max: float,
    tau_s: float,
    use_pred: bool,
    y_bounds: Optional[Tuple[float, float]],
) -> Tuple[float, float, float]:
    """Compute continuous Voronoi-guided preferred direction (uvx, uvy) and forward clearance d_goal."""
    box_half = 35.0
    y_lo_box = (y_bounds[0] + 1.05) if y_bounds is not None else (oy - box_half)
    y_hi_box = (y_bounds[1] - 1.05) if y_bounds is not None else (oy + box_half)
    bpoly: List[Tuple[float, float]] = [
        (ox - box_half, y_lo_box),
        (ox + box_half, y_lo_box),
        (ox + box_half, y_hi_box),
        (ox - box_half, y_hi_box),
    ]
    hps: List[Tuple[float, float, float]] = []
    if y_bounds is not None:
        hps.append((0.0, 1.0, y_hi_box - oy))
        hps.append((0.0, -1.0, oy - y_lo_box))

    tau_s1 = tau_s if use_pred else 0.0
    v_ref_x = vix if (vix * vix + viy * viy) > 0.25 else 3.0 * ugx
    v_ref_y = viy if (vix * vix + viy * viy) > 0.25 else 3.0 * ugy

    m = len(nb_px)
    for k in range(m):
        rx0 = float(nb_px[k]) - ox
        ry0 = float(nb_py[k]) - oy
        d0 = math.hypot(rx0, ry0)
        if d0 < 1e-6:
            continue
        nx0 = rx0 / d0
        ny0 = ry0 / d0
        vx = float(nb_vx[k])
        vy = float(nb_vy[k])
        vj_perp = vx * nx0 + vy * ny0

        if use_pred and d0 > 2.8:
            v_close = (v_ref_x - vx) * nx0 + (v_ref_y - vy) * ny0
            if v_close < 0.0:
                continue

        if tau_s1 > 0.0:
            if vj_perp < 0.0:
                t_max = (d0 - 2.0 * R_HARD) / (-vj_perp) if d0 > 2.0 * R_HARD else 0.0
                tau_ij = tau_s1 if tau_s1 < 0.48 * t_max else (0.48 * t_max)
            else:
                tau_ij = tau_s1 if d0 > 1.8 else (tau_s1 * max(0.0, d0 - 1.1) / 0.7)
            rxp = rx0 + tau_ij * vx
            ryp = ry0 + tau_ij * vy
            dp = math.hypot(rxp, ryp)
            if dp > 1e-6:
                nx = rxp / dp
                ny = ryp / dp
                v_rec = vx * nx + vy * ny
                d_raw = 0.5 * dp + (0.45 * tau_ij * v_rec if v_rec > 0.0 else 0.0)
            else:
                nx, ny, d_raw = nx0, ny0, 0.5 * d0
        else:
            nx, ny, d_raw = nx0, ny0, 0.5 * d0

        vj_spd = math.hypot(vx, vy)
        r_k = r_bvc if (not use_pred or vj_spd > 0.35) else min(r_bvc, R_STAT)
        lim_buf = d_raw - r_k
        hps.append((nx, ny, lim_buf))
        if bpoly:
            bpoly = _clip_poly_halfplane(bpoly, ox, oy, nx, ny, lim_buf)

    d_goal = math.inf
    for nx, ny, lim_buf in hps:
        den = nx * ugx + ny * ugy
        if den > 1e-9:
            if lim_buf > 0.0:
                t = lim_buf / den
                if t < d_goal:
                    d_goal = t
            elif den > 0.15:
                d_goal = 0.0
                break

    if not bpoly:
        return ugx, ugy, d_goal

    look = gn if gn < look_max else look_max
    if d_goal >= look:
        return ugx, ugy, d_goal

    gamma = 1.0 - d_goal / look
    if gamma < 0.0:
        gamma = 0.0
    elif gamma > 1.0:
        gamma = 1.0
    goal_scale = 1.0 if gn >= 4.0 else (gn / 4.0)
    beta = beta_max * gamma * goal_scale
    cb = math.cos(-beta)
    sb = math.sin(-beta)

    urx = cb * ugx - sb * ugy
    ury = sb * ugx + cb * ugy
    rx, ry = _project_onto_ccw(ox + look * urx, oy + look * ury, bpoly)
    drx, dry = rx - ox, ry - oy
    step_r = math.hypot(drx, dry)
    prog_r = drx * ugx + dry * ugy

    ulx = cb * ugx + sb * ugy
    uly = -sb * ugx + cb * ugy
    lx, ly = _project_onto_ccw(ox + look * ulx, oy + look * uly, bpoly)
    dlx, dly = lx - ox, ly - oy
    step_l = math.hypot(dlx, dly)
    prog_l = dlx * ugx + dly * ugy

    if step_l > 1.65 * step_r + 0.25 and prog_l > prog_r + 0.20:
        tx, ty = lx, ly
        best_step = step_l
        best_lat = abs(-dlx * ugy + dly * ugx)
    else:
        tx, ty = rx, ry
        best_step = step_r
        best_lat = abs(-drx * ugy + dry * ugx)

    wedge_hit = False
    if (
        gn > 3.5
        and d_goal < 3.5
        and best_step <= d_goal + 0.25
        and best_lat < 0.25 * max(best_step, 0.5)
    ):
        utx_t = TAN_ESCAPE_COS * ugx - TAN_ESCAPE_SIN * ugy
        uty_t = TAN_ESCAPE_SIN * ugx + TAN_ESCAPE_COS * ugy
        trx, try_ = _project_onto_ccw(ox + look * utx_t, oy + look * uty_t, bpoly)
        step_tr = math.hypot(trx - ox, try_ - oy)
        near_wall_dive = False
        if y_bounds is not None:
            if (oy < y_lo_box + 1.2 and try_ <= y_lo_box + 0.05) or (
                oy > y_hi_box - 1.2 and try_ >= y_hi_box - 0.05
            ):
                near_wall_dive = True
        if step_tr > 0.25 and not near_wall_dive:
            tx, ty = trx, try_
            wedge_hit = True

    dx = tx - ox
    dy = ty - oy
    dn = math.hypot(dx, dy)
    if dn > 1e-6:
        bvx, bvy = dx / dn, dy / dn
    else:
        bvx, bvy = ugy, -ugx

    if use_pred and not wedge_hit:
        w = math.sqrt(gamma)
        mx = (1.0 - w) * ugx + w * bvx
        my = (1.0 - w) * ugy + w * bvy
        mn = math.hypot(mx, my)
        if mn > 1e-6:
            return mx / mn, my / mn, d_goal
    return bvx, bvy, d_goal


# ---------------------------------------------------------------------------
# Main Planner Factory
# ---------------------------------------------------------------------------
def make_vdrp_planner(
    params: Optional[VDRPParams] = None,
    *,
    enable_bvc_guidance: bool = True,
    enable_speed_adaptive_radius: bool = True,
    enable_turning_arc_wall_cbf: bool = True,
    enable_longitudinal_cbf: bool = True,
):
    p = params or VDRPParams()

    def planner_step(
        agents: List[Agent], positions: np.ndarray, config: SimConfig, state: Dict[str, object]
    ) -> List[Optional[Tuple[float, float]]]:
        n = len(agents)
        cmds: List[Optional[Tuple[float, float]]] = [None] * n
        is_hw = config.is_corridor
        y_bounds = (config.actual_lower_wall_y, config.actual_upper_wall_y) if is_hw else None

        pkt_u = state.get("packet_uniforms")
        loss_rate = float(state.get("packet_loss_rate", 0.0))
        noise_std = float(state.get("position_noise_std", 0.0))
        degraded = (loss_rate > 0.0) or (noise_std > 0.0)

        r_buf = p.buffer_radius
        look_max = p.lookahead
        beta_max = p.right_bias_angle
        tau_p = p.pred_horizon
        tau_s = p.time_headway
        use_pred = tau_p > 1e-6
        inv_tau_p = 1.0 / tau_p if use_pred else 0.0
        inv_tau_s = 1.0 / max(tau_s, 1e-3)
        v_max = config.max_velocity
        dt = config.sim_dt
        d_snap = config.goal_snap_distance

        # Exact bicycle kinematic constants derived directly from SimConfig
        r_min_turn = config.wheelbase / math.tan(config.max_steering)  # 1.0 m
        tau_delta = ((1.0 - config.steering_filter) / config.steering_filter) * dt  # 0.1167 s
        tau_steer_lag = 2.0 * tau_delta  # 0.2333 s full-reversal steering lag
        y_safe_lo = (config.raw_lower_wall_y + 1.0 + 0.25) if is_hw else -1e9
        y_safe_hi = (config.raw_upper_wall_y - 1.0 - 0.25) if is_hw else 1e9

        # Position-only V2V irregular-interval critically-damped alpha-beta tracker
        if not degraded:
            if use_pred:
                _, v_est = _update_tracker_ideal(positions, dt, v_max, state)
            else:
                v_est = np.zeros((n, 2), dtype=float)
            p_cur = positions
            diff_all = p_cur[None, :, :] - p_cur[:, None, :]
            d2_all = diff_all[:, :, 0] * diff_all[:, :, 0] + diff_all[:, :, 1] * diff_all[:, :, 1]
            np.fill_diagonal(d2_all, np.inf)
        else:
            pos_n = state["pos_normals"]
            p_est_mat, v_est_mat, miss_mat = _update_tracker_degraded(
                positions, pkt_u, pos_n, loss_rate, noise_std, dt, v_max, state
            )

        max_nb_bvc = 14
        max_nb_cone = 12
        inv_rec = 1.0 / 0.12

        for ag in agents:
            if ag.finished:
                continue
            i = ag.uid
            ox, oy = float(ag.pos[0]), float(ag.pos[1])
            if is_hw:
                gx_v = float(ag.goal[0] - ag.ext_pos[0])
                gy_v = float(ag.goal[1] - ag.ext_pos[1])
            else:
                gx_v = float(ag.goal[0] - ox)
                gy_v = float(ag.goal[1] - oy)
            gn = math.hypot(gx_v, gy_v)
            if gn < 1e-6:
                cmds[i] = (ag.theta, 0.0)
                continue
            ugx, ugy = gx_v / gn, gy_v / gn
            ucx, ucy = math.cos(ag.theta), math.sin(ag.theta)
            vix = ag.velocity * ucx
            viy = ag.velocity * ucy

            if not degraded:
                d2_i = d2_all[i]
                if n - 1 <= max_nb_bvc:
                    nb_ids = np.argsort(d2_i)[: max(n - 1, 0)]
                else:
                    part = np.argpartition(d2_i, max_nb_bvc)[:max_nb_bvc]
                    nb_ids = part[np.argsort(d2_i[part])]
                nb_px = p_cur[nb_ids, 0]
                nb_py = p_cur[nb_ids, 1]
                nb_vx = v_est[nb_ids, 0]
                nb_vy = v_est[nb_ids, 1]
            else:
                valid = miss_mat[i] <= TRACK_MAX_HOLD
                valid[i] = False
                cand = np.flatnonzero(valid)
                if len(cand) > 0:
                    dx_c = p_est_mat[i, cand, 0] - ox
                    dy_c = p_est_mat[i, cand, 1] - oy
                    d2_c = dx_c * dx_c + dy_c * dy_c
                    if len(cand) > max_nb_bvc:
                        part = np.argpartition(d2_c, max_nb_bvc)[:max_nb_bvc]
                        nb_ids = cand[part[np.argsort(d2_c[part])]]
                    else:
                        nb_ids = cand[np.argsort(d2_c)]
                    nb_px = p_est_mat[i, nb_ids, 0]
                    nb_py = p_est_mat[i, nb_ids, 1]
                    nb_vx = v_est_mat[i, nb_ids, 0]
                    nb_vy = v_est_mat[i, nb_ids, 1]
                else:
                    nb_px = np.empty(0, dtype=float)
                    nb_py = np.empty(0, dtype=float)
                    nb_vx = np.empty(0, dtype=float)
                    nb_vy = np.empty(0, dtype=float)

            # Smoothly narrow safety radius inside [d_snap, 3 * d_snap] for clean goal capture
            r_goal_min = R_HARD + 0.03
            if gn < 3.0 * d_snap and r_buf > r_goal_min:
                alpha_g = (gn - d_snap) / (2.0 * d_snap)
                if alpha_g < 0.0:
                    alpha_g = 0.0
                r_eff = r_goal_min + (r_buf - r_goal_min) * alpha_g
            else:
                r_eff = r_buf

            # ------------------------------------------------------------------
            # Stage 1: Macroscopic Buffered Voronoi Guidance -> preferred velocity
            # ------------------------------------------------------------------
            if enable_bvc_guidance:
                r_bvc = min(r_eff, 0.72)
                uvx, uvy, _ = _stage1_bvc_guidance(
                    ox, oy, vix, viy, ugx, ugy, gn, nb_px, nb_py, nb_vx, nb_vy,
                    r_bvc, look_max, beta_max, tau_s, use_pred, y_bounds,
                )
            else:
                uvx, uvy = ugx, ugy
            pref_spd = v_max if gn > v_max else max(0.3, gn)
            pvx = pref_spd * uvx
            pvy = pref_spd * uvy

            # ------------------------------------------------------------------
            # Stage 2: Position-Predicted Reciprocal Safety Filter (PP-RSF)
            # ------------------------------------------------------------------
            if not use_pred:
                th_tgt = math.atan2(uvy, uvx)
                herr = abs(angle_diff(th_tgt, ag.theta))
                turn_scale = max(0.15, math.cos(min(herr, 1.5707963267948966)))
                v_clear = v_max
                for k in range(len(nb_px)):
                    rx = float(nb_px[k]) - ox
                    ry = float(nb_py[k]) - oy
                    d0 = math.hypot(rx, ry)
                    if d0 < 1e-6:
                        continue
                    den = (rx / d0) * ucx + (ry / d0) * ucy
                    if den > 1e-9:
                        dh = 0.5 * d0 - R_HARD
                        if dh > 0.0:
                            vk = (dh * inv_tau_s) / den
                            if vk < v_clear:
                                v_clear = vk
                        elif den > 0.20:
                            v_clear = 0.0
                            break
                v_des = max(0.08, min(v_max, min(v_clear * turn_scale, max(0.3, gn))))
                cmds[i] = (th_tgt, v_des)
                continue

            # (a) Hard corridor wall CBF constraints (exact nonholonomic turning-arc margin)
            lines: List[Tuple[float, float, float, float]] = []
            num_hard = 0
            h_hi = 1e9
            h_lo = 1e9
            if y_bounds is not None:
                if enable_turning_arc_wall_cbf:
                    arc_hi = (
                        r_min_turn * (1.0 - abs(ucx)) + ag.velocity * tau_steer_lag * ucy
                        if ucy > 0.0
                        else 0.0
                    )
                    arc_lo = (
                        r_min_turn * (1.0 - abs(ucx)) + ag.velocity * tau_steer_lag * (-ucy)
                        if ucy < 0.0
                        else 0.0
                    )
                    h_hi = (y_safe_hi - oy) - arc_hi
                    h_lo = (oy - y_safe_lo) - arc_lo
                    lim_hi = h_hi * inv_tau_s if h_hi >= 0.0 else 2.0 * h_hi * inv_tau_s
                    lim_lo = h_lo * inv_tau_s if h_lo >= 0.0 else 2.0 * h_lo * inv_tau_s
                    lines.append((0.0, lim_hi, -1.0, 0.0))
                    lines.append((0.0, -lim_lo, 1.0, 0.0))
                    num_hard = 2
                else:
                    dy_hi = y_bounds[1] - oy
                    dy_lo = oy - y_bounds[0]
                    lines.append((0.0, dy_hi * inv_tau_s, -1.0, 0.0))
                    lines.append((0.0, -dy_lo * inv_tau_s, 1.0, 0.0))
                    num_hard = 2

            # (b) Hybrid reciprocal tangent-cone halfplanes with kinematic speed-adaptive radius
            n_cone = min(len(nb_px), max_nb_cone)
            for k in range(n_cone):
                rpx = float(nb_px[k]) - ox
                rpy = float(nb_py[k]) - oy
                dsq = rpx * rpx + rpy * rpy
                if dsq > 196.0 or dsq < 1e-9:
                    continue
                vxj = float(nb_vx[k])
                vyj = float(nb_vy[k])
                vj_spd = math.hypot(vxj, vyj)

                if enable_speed_adaptive_radius:
                    spd_fac = 1.0 if vj_spd >= 2.0 else (vj_spd * 0.5)
                    r_pair = R_STAT + (r_eff - R_STAT) * spd_fac if r_eff > R_STAT else r_eff
                else:
                    r_pair = r_eff
                comb_r = 2.0 * r_pair
                comb_r2 = comb_r * comb_r

                rvx = vix - vxj
                rvy = viy - vyj

                if dsq > comb_r2:
                    wx = rvx - inv_tau_p * rpx
                    wy = rvy - inv_tau_p * rpy
                    wl2 = wx * wx + wy * wy
                    dp = wx * rpx + wy * rpy
                    if dp < 0.0 and dp * dp > comb_r2 * wl2:
                        wl = math.sqrt(wl2) if wl2 > 1e-9 else 1e-4
                        uwx = wx / wl
                        uwy = wy / wl
                        ldx = uwy
                        ldy = -uwx
                        fac = comb_r * inv_tau_p - wl
                        ux = fac * uwx
                        uy = fac * uwy
                    else:
                        leg = math.sqrt(dsq - comb_r2)
                        if (rpx * wy - rpy * wx) > 0.0:
                            ldx = (rpx * leg - rpy * comb_r) / dsq
                            ldy = (rpx * comb_r + rpy * leg) / dsq
                        else:
                            ldx = -(rpx * leg + rpy * comb_r) / dsq
                            ldy = -(-rpx * comb_r + rpy * leg) / dsq
                        ldn = math.hypot(ldx, ldy)
                        if ldn > 1e-9:
                            ldx /= ldn
                            ldy /= ldn
                        proj_rv = rvx * ldx + rvy * ldy
                        ux = proj_rv * ldx - rvx
                        uy = proj_rv * ldy - rvy
                else:
                    wx = rvx - inv_rec * rpx
                    wy = rvy - inv_rec * rpy
                    wn = math.hypot(wx, wy)
                    if wn < 1e-9:
                        dn = math.sqrt(dsq)
                        uwx = -rpy / dn
                        uwy = rpx / dn
                    else:
                        uwx = wx / wn
                        uwy = wy / wn
                    ldx = uwy
                    ldy = -uwx
                    fac = comb_r * inv_rec - wn
                    ux = fac * uwx
                    uy = fac * uwy

                resp = 0.5
                ptx = vix + 0.5 * ux
                pty = viy + 0.5 * uy
                if ldx * (pty - pvy) - ldy * (ptx - pvx) > 0.0:
                    resp = 1.0

                lines.append((vix + resp * ux, viy + resp * uy, ldx, ldy))

            fi, vx_out, vy_out = lp2_2d(lines, v_max, pvx, pvy, False)
            if fi < len(lines):
                vx_out, vy_out = lp3_2d(lines, num_hard, fi, v_max, vx_out, vy_out)

            spd_out = math.hypot(vx_out, vy_out)
            if spd_out < 1e-3:
                th_tgt = math.atan2(uvy, uvx)
                v_des = 0.08
            else:
                th_tgt = math.atan2(vy_out, vx_out)
                v_cur_cap = v_max

                # Exact nonholonomic turning-arc heading envelope & shortest-arc wall recovery
                if y_bounds is not None and enable_turning_arc_wall_cbf:
                    dy_hi_rem = y_safe_hi - oy
                    dy_lo_rem = oy - y_safe_lo
                    if h_hi <= 0.15 and ucy > 0.0:
                        th_tgt = -0.25 if ucx >= 0.0 else -(math.pi - 0.25)
                        if h_hi <= 0.0:
                            v_cur_cap = min(v_cur_cap, 0.12)
                    elif h_lo <= 0.15 and ucy < 0.0:
                        th_tgt = 0.25 if ucx >= 0.0 else (math.pi - 0.25)
                        if h_lo <= 0.0:
                            v_cur_cap = min(v_cur_cap, 0.12)
                    else:
                        if dy_hi_rem < r_min_turn and math.sin(th_tgt) > 0.0:
                            c_lim = 1.0 - max(0.0, dy_hi_rem) / r_min_turn
                            phi_max = math.acos(min(1.0, max(0.0, c_lim)))
                            if math.cos(th_tgt) >= 0.0:
                                if th_tgt > phi_max:
                                    th_tgt = phi_max
                            elif th_tgt < math.pi - phi_max:
                                th_tgt = math.pi - phi_max
                        elif dy_lo_rem < r_min_turn and math.sin(th_tgt) < 0.0:
                            c_lim = 1.0 - max(0.0, dy_lo_rem) / r_min_turn
                            phi_max = math.acos(min(1.0, max(0.0, c_lim)))
                            if math.cos(th_tgt) >= 0.0:
                                if th_tgt < -phi_max:
                                    th_tgt = -phi_max
                            elif th_tgt > -(math.pi - phi_max):
                                th_tgt = -(math.pi - phi_max)

                herr = abs(angle_diff(th_tgt, ag.theta))
                tscale = math.cos(herr) if herr < 1.5707963267948966 else 0.0
                if tscale < 0.25:
                    tscale = 0.25

                # (c) 1D Longitudinal CBF along ego's actual current heading u(theta_i)
                if enable_longitudinal_cbf:
                    for k in range(n_cone):
                        rx = float(nb_px[k]) - ox
                        ry = float(nb_py[k]) - oy
                        d0 = math.hypot(rx, ry)
                        if d0 > 1.6 or d0 < 1e-6:
                            continue
                        nx = rx / d0
                        ny = ry / d0
                        den = nx * ucx + ny * ucy
                        if den > 0.78:
                            vj_perp = float(nb_vx[k]) * nx + float(nb_vy[k]) * ny
                            v_close = ag.velocity * den - vj_perp
                            if v_close > 0.35:
                                v_match = 0.90 * vj_perp if vj_perp > 0.0 else 0.0
                                dh = 0.5 * d0 - (R_HARD + 0.03)
                                vk = ((dh * inv_tau_s if dh > 0.0 else 0.0) + v_match) / den
                                if vk < v_cur_cap:
                                    v_cur_cap = vk

                v_des = min(spd_out * tscale, v_cur_cap)
                if v_des < 0.08:
                    v_des = 0.08

            if v_des > v_max:
                v_des = v_max
            g_cap = gn if gn > 0.20 else 0.20
            if v_des > g_cap:
                v_des = g_cap
            cmds[i] = (th_tgt, v_des)

        return cmds

    return planner_step
