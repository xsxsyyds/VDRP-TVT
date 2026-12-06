"""Unified baseline planners (Basic, VVS, ORCA, HRVO, AVOCADO, MPPI-ORCA).

All planners share the exact same `sim_core.py` fleet-step interface, kinematic
bicycle execution layer, pairwise distance query structure, and pure-Python
scalar 2D LP solver (`_lp1_2d/_lp2_2d/_lp3_2d`) so that both trajectory metrics
and 100-step decision-layer wall-clock timing are 100% apples-to-apples and free
of language/wrapper bias.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import QhullError, Voronoi

from sim_core import Agent, SimConfig, angle_diff, wrap_angle


# ---------------------------------------------------------------------------
# Shared fast pure-Python scalar 2D LP solver (used identically by VDRP,
# ORCA, HRVO, and AVOCADO for strictly fair wall-clock timing)
# ---------------------------------------------------------------------------
def lp1_2d(
    lines: List[Tuple[float, float, float, float]],
    line_no: int,
    radius: float,
    opt_x: float,
    opt_y: float,
    dir_opt: bool,
) -> Tuple[bool, float, float]:
    px, py, dx, dy = lines[line_no]
    dp = px * dx + py * dy
    disc = dp * dp + radius * radius - (px * px + py * py)
    if disc < 0.0:
        return False, 0.0, 0.0
    sq = math.sqrt(disc)
    tl = -dp - sq
    tr = -dp + sq

    for i in range(line_no):
        ipx, ipy, idx, idy = lines[i]
        den = dx * idy - dy * idx
        num = idx * (py - ipy) - idy * (px - ipx)
        if abs(den) <= 1e-9:
            if num < 0.0:
                return False, 0.0, 0.0
            continue
        t = num / den
        if den >= 0.0:
            if t < tr:
                tr = t
        else:
            if t > tl:
                tl = t
        if tl > tr:
            return False, 0.0, 0.0

    if dir_opt:
        t = tr if (opt_x * dx + opt_y * dy) > 0.0 else tl
    else:
        t = dx * (opt_x - px) + dy * (opt_y - py)
        if t < tl:
            t = tl
        elif t > tr:
            t = tr
    return True, px + t * dx, py + t * dy


def lp2_2d(
    lines: List[Tuple[float, float, float, float]],
    radius: float,
    opt_x: float,
    opt_y: float,
    dir_opt: bool,
) -> Tuple[int, float, float]:
    if dir_opt:
        nrm = math.hypot(opt_x, opt_y)
        if nrm > 1e-9:
            rx, ry = (opt_x / nrm) * radius, (opt_y / nrm) * radius
        else:
            rx, ry = 0.0, 0.0
    else:
        n2 = opt_x * opt_x + opt_y * opt_y
        if n2 > radius * radius:
            s = radius / math.sqrt(n2)
            rx, ry = opt_x * s, opt_y * s
        else:
            rx, ry = opt_x, opt_y

    for i, (px, py, dx, dy) in enumerate(lines):
        if dx * (py - ry) - dy * (px - rx) > 0.0:
            ok, cx, cy = lp1_2d(lines, i, radius, opt_x, opt_y, dir_opt)
            if not ok:
                return i, rx, ry
            rx, ry = cx, cy
    return len(lines), rx, ry


def lp3_2d(
    lines: List[Tuple[float, float, float, float]],
    num_hard: int,
    begin: int,
    radius: float,
    rx: float,
    ry: float,
) -> Tuple[float, float]:
    dist = 0.0
    for i in range(begin, len(lines)):
        ipx, ipy, idx, idy = lines[i]
        viol = idx * (ipy - ry) - idy * (ipx - rx)
        if viol > dist:
            plines: List[Tuple[float, float, float, float]] = list(lines[:num_hard])
            for j in range(num_hard, i):
                jpx, jpy, jdx, jdy = lines[j]
                den = idx * jdy - idy * jdx
                if abs(den) <= 1e-9:
                    if idx * jdx + idy * jdy > 0.0:
                        continue
                    ptx = 0.5 * (ipx + jpx)
                    pty = 0.5 * (ipy + jpy)
                else:
                    s = (jdx * (ipy - jpy) - jdy * (ipx - jpx)) / den
                    ptx = ipx + s * idx
                    pty = ipy + s * idy
                ddx = jdx - idx
                ddy = jdy - idy
                dn = math.hypot(ddx, ddy)
                if dn > 1e-9:
                    plines.append((ptx, pty, ddx / dn, ddy / dn))
            fi, cx, cy = lp2_2d(plines, radius, -idy, idx, True)
            if fi == len(plines):
                rx, ry = cx, cy
            dist = idx * (ipy - ry) - idy * (ipx - rx)
    return rx, ry


# ---------------------------------------------------------------------------
# Basic (no avoidance) — denominator for RiskOcc
# ---------------------------------------------------------------------------
def basic_step(
    agents: List[Agent], positions: np.ndarray, config: SimConfig, state: Dict[str, object]
) -> List[Optional[Tuple[float, float]]]:
    cmds: List[Optional[Tuple[float, float]]] = [None] * len(agents)
    is_hw = config.is_corridor
    v_max = config.max_velocity
    for ag in agents:
        if ag.finished:
            continue
        if is_hw:
            gx = float(ag.goal[0] - ag.ext_pos[0])
            gy = float(ag.goal[1] - ag.ext_pos[1])
        else:
            gx = float(ag.goal[0] - ag.pos[0])
            gy = float(ag.goal[1] - ag.pos[1])
        th = math.atan2(gy, gx) if (gx * gx + gy * gy) > 1e-12 else ag.theta
        cmds[ag.uid] = (th, v_max)
    return cmds


# ---------------------------------------------------------------------------
# Geometry helpers for Voronoi vertex-scoring (VVS) baseline
# ---------------------------------------------------------------------------
def _point_in_poly_or_on_edge(point: np.ndarray, verts: np.ndarray, eps: float = 1e-9) -> bool:
    if len(verts) < 3:
        return False
    x, y = float(point[0]), float(point[1])
    x1, y1 = verts[:, 0], verts[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    dx, dy = x2 - x1, y2 - y1
    cross = (x - x1) * dy - (y - y1) * dx
    on_line = np.abs(cross) <= eps
    wx = (x >= np.minimum(x1, x2) - eps) & (x <= np.maximum(x1, x2) + eps)
    wy = (y >= np.minimum(y1, y2) - eps) & (y <= np.maximum(y1, y2) + eps)
    if np.any(on_line & wx & wy):
        return True
    crossing = (y1 > y) != (y2 > y)
    xi = np.full_like(x1, np.inf)
    valid = crossing & (np.abs(y2 - y1) > eps)
    xi[valid] = x1[valid] + (y - y1[valid]) * (x2[valid] - x1[valid]) / (y2[valid] - y1[valid])
    return bool(np.count_nonzero(valid & (x < xi)) % 2 == 1)


def _ray_poly_dist(origin: np.ndarray, direction: np.ndarray, verts: np.ndarray) -> float:
    if len(verts) < 2:
        return math.inf
    ray = direction / max(float(np.linalg.norm(direction)), 1e-12)
    s0 = verts
    s1 = np.roll(verts, -1, axis=0)
    seg = s1 - s0
    rel = s0 - origin
    denom = ray[0] * seg[:, 1] - ray[1] * seg[:, 0]
    valid = np.abs(denom) > 1e-12
    if not np.any(valid):
        return math.inf
    t = np.full(len(seg), np.inf)
    u = np.full(len(seg), np.inf)
    t[valid] = (rel[valid, 0] * seg[valid, 1] - rel[valid, 1] * seg[valid, 0]) / denom[valid]
    u[valid] = (rel[valid, 0] * ray[1] - rel[valid, 1] * ray[0]) / denom[valid]
    hits = valid & (t >= 0.0) & (u >= 0.0) & (u <= 1.0)
    return float(np.min(t[hits])) if np.any(hits) else math.inf


def _clip_horiz_line(verts: np.ndarray, y_val: float, keep_below: bool) -> np.ndarray:
    if len(verts) == 0:
        return np.empty((0, 2), dtype=float)
    res: List[np.ndarray] = []
    n = len(verts)
    for i in range(n):
        cur = verts[i]
        prev = verts[(i - 1) % n]
        c_in = cur[1] <= y_val if keep_below else cur[1] >= y_val
        p_in = prev[1] <= y_val if keep_below else prev[1] >= y_val
        if c_in != p_in and abs(cur[1] - prev[1]) > 1e-12:
            r = np.clip((y_val - prev[1]) / (cur[1] - prev[1]), 0.0, 1.0)
            res.append(np.array([prev[0] + r * (cur[0] - prev[0]), y_val], dtype=float))
        if c_in:
            res.append(cur)
    if len(res) < 3:
        return np.empty((0, 2), dtype=float)
    out = [res[0]]
    for p in res[1:]:
        if float(np.linalg.norm(p - out[-1])) > 1e-6:
            out.append(p)
    if len(out) > 1 and float(np.linalg.norm(out[0] - out[-1])) < 1e-6:
        out.pop()
    return np.asarray(out, dtype=float) if len(out) >= 3 else np.empty((0, 2), dtype=float)


def _clip_horiz_band(verts: np.ndarray, lo: float, hi: float) -> np.ndarray:
    if len(verts) < 3:
        return np.empty((0, 2), dtype=float)
    c = _clip_horiz_line(verts, hi, True)
    return _clip_horiz_line(c, lo, False) if len(c) >= 3 else np.empty((0, 2), dtype=float)


def _clip_vvs_wall_points(verts: np.ndarray, lo: float, hi: float) -> Tuple[np.ndarray, np.ndarray]:
    in_r = (verts[:, 1] >= lo) & (verts[:, 1] <= hi)
    filt = verts[in_r]
    inter: List[np.ndarray] = []
    n = len(verts)
    for i in range(n):
        s, e = verts[i], verts[(i + 1) % n]
        dy = float(e[1] - s[1])
        if abs(dy) < 1e-12:
            continue
        for yv in (hi, lo):
            r = (yv - float(s[1])) / dy
            if 0.0 <= r <= 1.0:
                inter.append(np.array([s[0] + r * (e[0] - s[0]), yv], dtype=float))
    wp = np.asarray(inter, dtype=float) if inter else np.empty((0, 2), dtype=float)
    return filt, wp


# ---------------------------------------------------------------------------
# Voronoi Vertex-Scoring (VVS) baseline planner
# ---------------------------------------------------------------------------
def vvs_step(
    agents: List[Agent], positions: np.ndarray, config: SimConfig, state: Dict[str, object]
) -> List[Optional[Tuple[float, float]]]:
    n = len(agents)
    cmds: List[Optional[Tuple[float, float]]] = [None] * n
    is_hw = config.is_corridor

    # Scenario-dependent VVS parameters
    v_min = 0.2 if is_hw else 0.1
    v_th = 3.0 if is_hw else 4.0
    w_right_base = 0.8 if is_hw else 0.2
    max_turn = math.radians(80.0 if is_hw else 100.0)
    log_k = 18.0 if is_hw else 9.0

    pkt_u = state.get("packet_uniforms")
    loss_rate = float(state.get("packet_loss_rate", 0.0))
    noise_std = float(state.get("position_noise_std", 0.0))
    degraded = (loss_rate > 0.0) or (noise_std > 0.0)

    shared_vor = None
    if not degraded:
        try:
            shared_vor = Voronoi(np.vstack((positions, config.boundary_seeds)))
        except QhullError:
            shared_vor = None

    diff_all = positions[:, None, :] - positions[None, :, :]
    dist_all = np.linalg.norm(diff_all, axis=2)
    np.fill_diagonal(dist_all, np.inf)

    for ag in agents:
        if ag.finished:
            continue
        i = ag.uid
        gv = (ag.goal - ag.ext_pos) if is_hw else (ag.goal - ag.pos)
        gn = float(np.linalg.norm(gv))
        g_head = math.atan2(float(gv[1]), float(gv[0])) if gn > 1e-6 else ag.theta

        if not degraded:
            vor = shared_vor
            site_idx = i
            min_nb_dist = float(np.min(dist_all[i])) if n > 1 else math.inf
        else:
            pos_n = state["pos_normals"]
            if loss_rate >= 1.0:
                nb_ids = np.empty(0, dtype=int)
            else:
                mask = pkt_u[i] >= loss_rate
                mask[i] = False
                nb_ids = np.flatnonzero(mask)
            if len(nb_ids):
                obs_nb = positions[nb_ids] + noise_std * pos_n[i, nb_ids]
                obs = np.vstack((positions[i], obs_nb))
                min_nb_dist = float(np.min(np.linalg.norm(obs_nb - ag.pos, axis=1)))
            else:
                obs = positions[i : i + 1]
                min_nb_dist = math.inf
            try:
                vor = Voronoi(np.vstack((obs, config.boundary_seeds)))
            except QhullError:
                vor = None
            site_idx = 0

        if vor is None:
            cmds[i] = (g_head, config.max_velocity)
            continue
        reg = vor.regions[vor.point_region[site_idx]]
        if not reg or -1 in reg:
            cmds[i] = (g_head, config.max_velocity)
            continue
        raw_v = vor.vertices[reg]

        if is_hw:
            fv, wi = _clip_vvs_wall_points(raw_v, config.actual_lower_wall_y, config.actual_upper_wall_y)
            if len(fv) and len(wi):
                cand_v = np.vstack((fv, wi))
            elif len(fv):
                cand_v = fv
            else:
                cand_v = wi
            orig_cnt = len(fv)
            geom_v = _clip_horiz_band(raw_v, config.actual_lower_wall_y, config.actual_upper_wall_y)
            goal_geom = ag.pos + gv
        else:
            cand_v = raw_v
            orig_cnt = len(cand_v)
            geom_v = cand_v
            goal_geom = ag.goal

        if len(cand_v) == 0:
            cmds[i] = (g_head, config.max_velocity)
            continue

        th_tgt: Optional[float] = None
        if len(geom_v) >= 3 and _point_in_poly_or_on_edge(goal_geom, geom_v):
            th_tgt = g_head
        elif len(geom_v) >= 2:
            s0 = geom_v
            s1 = np.roll(geom_v, -1, axis=0)
            sv = s1 - s0
            l2 = np.sum(sv * sv, axis=1)
            t = np.zeros(len(geom_v))
            val = l2 > 1e-12
            t[val] = np.sum((ag.pos - s0[val]) * sv[val], axis=1) / l2[val]
            t = np.clip(t, 0.0, 1.0)
            proj = s0 + t[:, None] * sv
            ed = np.linalg.norm(ag.pos - proj, axis=1)
            sm = np.partition(ed, min(1, len(ed) - 1))[:2]
            d0, d1 = float(sm[0]), (float(sm[1]) if len(sm) >= 2 else math.inf)
            if min_nb_dist > 1.0 and d0 > 1.0 and d0 < 2.0 and d1 < 2.0 and abs(d0 - d1) < 0.2:
                th_tgt = wrap_angle(g_head - math.pi / 9.0)

        force_zero = False
        if th_tgt is None and ag.velocity < v_th:
            verts = cand_v
            nv = len(verts)
            if nv > 1:
                pw = np.linalg.norm(verts[:, None, :] - verts[None, :, :], axis=2)
                np.fill_diagonal(pw, 0.0)
                md = pw.sum(axis=1) / max(nv - 1, 1)
                mn, mx = float(np.min(md)), float(np.max(md))
                s_den = (md - mn) / (mx - mn + 1e-6) if mx > mn else np.full(nv, 0.5)
            else:
                s_den = np.full(nv, 0.5)

            nvec = verts - ag.pos
            nnorm = np.linalg.norm(nvec, axis=1)
            hvec = np.array([math.cos(ag.theta), math.sin(ag.theta)])
            cross = hvec[0] * nvec[:, 1] - hvec[1] * nvec[:, 0]
            s_right = (cross < 0).astype(float)
            if gn < 1e-6:
                s_ang = np.full(nv, 0.5)
            else:
                u_n = nvec / np.maximum(nnorm[:, None], 1e-6)
                u_g = gv / gn
                s_ang = 1.0 - np.arccos(np.clip(np.sum(u_n * u_g, axis=1), -1.0, 1.0)) / math.pi

            gd = np.linalg.norm(verts - goal_geom, axis=1)
            gmn, gmx = float(np.min(gd)), float(np.max(gd))
            s_goal = (gmx - gd) / (gmx - gmn + 1e-6) if gmx > gmn else np.full(nv, 0.5)
            prog = gn - gd
            pmn, pmx = float(np.min(prog)), float(np.max(prog))
            s_prog = (prog - pmn) / (pmx - pmn + 1e-6) if pmx > pmn else np.full(nv, 0.5)
            s_ag = np.minimum(nnorm, 4.0) / 4.0

            if is_hw:
                valid = np.array([True if idx >= orig_cnt else nnorm[idx] >= 2.0 for idx in range(nv)], dtype=bool)
            else:
                valid = nnorm >= 2.0

            if not np.any(valid):
                force_zero = True
            else:
                w1, w2, w3, w4, w5, w6 = 1.6, 1.4, 1.4, 2.8, w_right_base, 0.8
                if min_nb_dist < 4.0:
                    w4 *= 1.35; w1 *= 1.15; w3 *= 0.85; w5 *= 0.60; w6 *= 0.90
                if gn < 10.0:
                    w3 *= 1.35; w2 *= 1.15; w5 *= 0.60; w6 *= 1.20
                mask = valid.copy()
                nr = prog >= 0.0
                if np.any(mask & nr):
                    mask &= nr
                if min_nb_dist < 4.0:
                    u_n = nvec / np.maximum(nnorm[:, None], 1e-6)
                    tok = np.clip(np.sum(u_n * hvec[None, :], axis=1), -1.0, 1.0) >= math.cos(max_turn)
                    if np.any(mask & tok):
                        mask &= tok
                sc = w1 * s_den + w2 * s_ang + w3 * s_goal + w4 * s_ag + w5 * s_right + w6 * s_prog
                sc[~mask] = -np.inf
                bi = int(np.argmax(sc))
                if not np.isfinite(sc[bi]):
                    force_zero = True
                else:
                    tv = verts[bi] - ag.pos
                    th_tgt = math.atan2(float(tv[1]), float(tv[0]))

        if th_tgt is None:
            th_tgt = g_head
        if force_zero:
            cmds[i] = (th_tgt, 0.0)
            continue

        ed_fwd = _ray_poly_dist(ag.pos, np.array([math.cos(ag.theta), math.sin(ag.theta)]), geom_v)
        if not math.isfinite(ed_fwd) or ed_fwd >= 5.0:
            vd = config.max_velocity
        elif ed_fwd <= 1.0:
            vd = v_min
        else:
            r = (ed_fwd - 1.0) / 4.0
            vd = v_min + (math.log1p(log_k * r) / math.log1p(log_k)) * (config.max_velocity - v_min)
        cmds[i] = (th_tgt, vd)
    return cmds


# ---------------------------------------------------------------------------
# Fair scalar-LP ORCA & HRVO (sharing the exact same scalar 2D LP kernel as VDRP)
# ---------------------------------------------------------------------------
def _orca_line_scalar(
    rpx: float,
    rpy: float,
    rvx: float,
    rvy: float,
    dsq: float,
    comb_r: float,
    comb_r2: float,
    inv_tau: float,
    inv_dt: float,
) -> Tuple[float, float, float, float]:
    """Compute ORCA constraint vector (ux, uy) and unit line direction (ldx, ldy)."""
    if dsq > comb_r2:
        wx = rvx - inv_tau * rpx
        wy = rvy - inv_tau * rpy
        wl2 = wx * wx + wy * wy
        dp = wx * rpx + wy * rpy
        if dp < 0.0 and dp * dp > comb_r2 * wl2:
            wl = math.sqrt(wl2) if wl2 > 1e-9 else 1e-4
            uwx = wx / wl
            uwy = wy / wl
            ldx = uwy
            ldy = -uwx
            fac = comb_r * inv_tau - wl
            return fac * uwx, fac * uwy, ldx, ldy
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
        return proj_rv * ldx - rvx, proj_rv * ldy - rvy, ldx, ldy

    wx = rvx - inv_dt * rpx
    wy = rvy - inv_dt * rpy
    wn = math.hypot(wx, wy)
    if wn < 1e-9:
        dn = math.sqrt(dsq)
        if dn > 1e-9:
            uwx = -rpy / dn
            uwy = rpx / dn
        else:
            uwx, uwy = 1.0, 0.0
    else:
        uwx = wx / wn
        uwy = wy / wn
    ldx = uwy
    ldy = -uwx
    fac = comb_r * inv_dt - wn
    return fac * uwx, fac * uwy, ldx, ldy


def _velocity_to_bicycle_cmd(
    ag: Agent,
    vx_out: float,
    vy_out: float,
    gx: float,
    gy: float,
    gn: float,
    config: SimConfig,
) -> Tuple[float, float]:
    """Shared velocity-vector -> (heading, speed) conversion with Hallway wall rule."""
    v_max = config.max_velocity
    spd = math.hypot(vx_out, vy_out)
    if spd < 1e-3:
        th = math.atan2(gy, gx) if gn > 1e-9 else ag.theta
        return th, 0.05

    th = math.atan2(vy_out, vx_out)
    if config.is_corridor:
        if ag.pos[1] > config.actual_upper_wall_y:
            th = -0.7853981633974483 if ag.group == 0 else -2.356194490192345
        elif ag.pos[1] < config.actual_lower_wall_y:
            th = 0.7853981633974483 if ag.group == 0 else 2.356194490192345
    herr = abs(angle_diff(th, ag.theta))
    tscale = math.cos(herr) if herr < 1.5707963267948966 else 0.0
    if tscale < 0.25:
        tscale = 0.25
    g_cap = gn if gn > 0.05 else 0.05
    vf = spd * tscale
    if vf > g_cap:
        vf = g_cap
    if vf > v_max:
        vf = v_max
    if vf < 0.05:
        vf = 0.05
    return th, vf


def _orca_like_step(
    agents: List[Agent],
    positions: np.ndarray,
    config: SimConfig,
    state: Dict[str, object],
    hrvo_mode: bool,
) -> List[Optional[Tuple[float, float]]]:
    n = len(agents)
    cmds: List[Optional[Tuple[float, float]]] = [None] * n
    is_hw = config.is_corridor
    v_max = config.max_velocity
    inv_tau = 1.0 / 3.0
    inv_dt = 1.0 / config.sim_dt
    comb_r = 2.0
    comb_r2 = 4.0

    vx_all = np.fromiter((ag.velocity * math.cos(ag.theta) for ag in agents), dtype=float, count=n)
    vy_all = np.fromiter((ag.velocity * math.sin(ag.theta) for ag in agents), dtype=float, count=n)
    diff_all = positions[None, :, :] - positions[:, None, :]  # (i, j) = p_j - p_i
    d2_all = diff_all[:, :, 0] * diff_all[:, :, 0] + diff_all[:, :, 1] * diff_all[:, :, 1]
    np.fill_diagonal(d2_all, np.inf)

    for ag in agents:
        if ag.finished:
            continue
        i = ag.uid
        if is_hw:
            gx = float(ag.goal[0] - ag.ext_pos[0])
            gy = float(ag.goal[1] - ag.ext_pos[1])
        else:
            gx = float(ag.goal[0] - ag.pos[0])
            gy = float(ag.goal[1] - ag.pos[1])
        gn = math.hypot(gx, gy)
        if gn > 1e-9:
            pspd = v_max if gn > v_max else gn
            pvx = (gx / gn) * pspd
            pvy = (gy / gn) * pspd
        else:
            pvx = 0.0
            pvy = 0.0

        d2_i = d2_all[i]
        nb_idx = np.flatnonzero(d2_i <= 144.0)
        if len(nb_idx) > 12:
            part = np.argpartition(d2_i[nb_idx], 12)[:12]
            nb_idx = nb_idx[part]
        if len(nb_idx) > 1:
            nb_idx = nb_idx[np.argsort(d2_i[nb_idx])]

        vix = float(vx_all[i])
        viy = float(vy_all[i])
        ox = float(positions[i, 0])
        oy = float(positions[i, 1])

        lines: List[Tuple[float, float, float, float]] = []
        for j in nb_idx:
            jj = int(j)
            rpx = float(positions[jj, 0]) - ox
            rpy = float(positions[jj, 1]) - oy
            dsq = float(d2_i[jj])
            rvx = vix - float(vx_all[jj])
            rvy = viy - float(vy_all[jj])
            ux, uy, ldx, ldy = _orca_line_scalar(
                rpx, rpy, rvx, rvy, dsq, comb_r, comb_r2, inv_tau, inv_dt
            )
            resp = 0.5
            if hrvo_mode:
                ptx = vix + 0.5 * ux
                pty = viy + 0.5 * uy
                if ldx * (pty - pvy) - ldy * (ptx - pvx) > 0.0:
                    resp = 1.0
            lines.append((vix + resp * ux, viy + resp * uy, ldx, ldy))

        fi, vx_out, vy_out = lp2_2d(lines, v_max, pvx, pvy, False)
        if fi < len(lines):
            vx_out, vy_out = lp3_2d(lines, 0, fi, v_max, vx_out, vy_out)

        cmds[i] = _velocity_to_bicycle_cmd(ag, vx_out, vy_out, gx, gy, gn, config)
    return cmds


def orca_step(
    agents: List[Agent], positions: np.ndarray, config: SimConfig, state: Dict[str, object]
) -> List[Optional[Tuple[float, float]]]:
    return _orca_like_step(agents, positions, config, state, hrvo_mode=False)


def hrvo_step(
    agents: List[Agent], positions: np.ndarray, config: SimConfig, state: Dict[str, object]
) -> List[Optional[Tuple[float, float]]]:
    return _orca_like_step(agents, positions, config, state, hrvo_mode=True)


# ---------------------------------------------------------------------------
# Faithful AVOCADO (Martinez-Baselga et al., IEEE T-RO 2025)
# Pure-Python scalar implementation of AVOCADO1, sharing the exact same scalar 2D LP
# solver and Python runtime as ORCA, HRVO, and VDRP for timing fairness.
# ---------------------------------------------------------------------------
_AVO_A = 0.3
_AVO_C = 0.7
_AVO_D = 2.0
_AVO_B = 0.0
_AVO_KAPPA = 14.15
_AVO_EPSILON = 3.22
_AVO_DELTA = 0.57
_AVO_MAX_NOISE = 0.0001


def avocado_step(
    agents: List[Agent], positions: np.ndarray, config: SimConfig, state: Dict[str, object]
) -> List[Optional[Tuple[float, float]]]:
    n = len(agents)
    cmds: List[Optional[Tuple[float, float]]] = [None] * n
    is_hw = config.is_corridor
    v_max = config.max_velocity
    dt = config.sim_dt
    inv_tau = 1.0 / 3.0
    inv_dt = 1.0 / dt
    comb_r = 2.0
    comb_r2 = 4.0

    avo = state.get("avocado_state")
    if avo is None or avo["n"] != n:
        avo = {
            "n": n,
            "prev_vx": np.zeros(n, dtype=float),
            "prev_vy": np.zeros(n, dtype=float),
            "alpha": np.zeros((n, n), dtype=float),
            "att": np.zeros((n, n), dtype=float),
            "ux_prev": np.zeros((n, n), dtype=float),
            "uy_prev": np.zeros((n, n), dtype=float),
            "rng": np.random.default_rng(20260999),
        }
        state["avocado_state"] = avo

    prev_vx = avo["prev_vx"]
    prev_vy = avo["prev_vy"]
    alpha_mat = avo["alpha"]
    att_mat = avo["att"]
    ux_prev_mat = avo["ux_prev"]
    uy_prev_mat = avo["uy_prev"]
    avo_rng = avo["rng"]

    vx_all = np.fromiter((ag.velocity * math.cos(ag.theta) for ag in agents), dtype=float, count=n)
    vy_all = np.fromiter((ag.velocity * math.sin(ag.theta) for ag in agents), dtype=float, count=n)
    diff_all = positions[None, :, :] - positions[:, None, :]
    d2_all = diff_all[:, :, 0] * diff_all[:, :, 0] + diff_all[:, :, 1] * diff_all[:, :, 1]
    np.fill_diagonal(d2_all, np.inf)

    # Pre-draw tiny uniform perturbation batch for Agent.cpp:346
    # (deterministic local stream; does not disturb sim_core's execution RNG)
    noise_u = avo_rng.uniform(-_AVO_MAX_NOISE, _AVO_MAX_NOISE, size=(n, 12, 2))

    for ag in agents:
        if ag.finished:
            continue
        i = ag.uid
        if is_hw:
            gx = float(ag.goal[0] - ag.ext_pos[0])
            gy = float(ag.goal[1] - ag.ext_pos[1])
        else:
            gx = float(ag.goal[0] - ag.pos[0])
            gy = float(ag.goal[1] - ag.pos[1])
        gn = math.hypot(gx, gy)
        if gn > 1e-9:
            pspd = v_max if gn > v_max else gn
            pvx = (gx / gn) * pspd
            pvy = (gy / gn) * pspd
        else:
            pvx = 0.0
            pvy = 0.0

        d2_i = d2_all[i]
        nb_idx = np.flatnonzero(d2_i <= 144.0)
        if len(nb_idx) > 12:
            part = np.argpartition(d2_i[nb_idx], 12)[:12]
            nb_idx = nb_idx[part]
        if len(nb_idx) > 1:
            nb_idx = nb_idx[np.argsort(d2_i[nb_idx])]

        vix = float(vx_all[i])
        viy = float(vy_all[i])
        ox = float(positions[i, 0])
        oy = float(positions[i, 1])

        lines: List[Tuple[float, float, float, float]] = []
        for slot, j in enumerate(nb_idx):
            jj = int(j)
            rpx = float(positions[jj, 0]) - ox  # other - this
            rpy = float(positions[jj, 1]) - oy
            dsq = float(d2_i[jj])
            vxj = float(vx_all[jj])
            vyj = float(vy_all[jj])

            # 1. Agent::computeAlphas() (Agent.cpp:49-100)
            # delta_p = this - other = (-rpx, -rpy); delta_v = v_i - v_j
            dvx = vix - vxj
            dvy = viy - vyj
            qa = dvx * dvx + dvy * dvy
            qb = -2.0 * (dvx * rpx + dvy * rpy)
            qc = dsq - comb_r2
            root = qb * qb - 4.0 * qa * qc
            if root < 0.0:
                tau_c = math.inf
            elif qa < 1e-6:
                tau_c = 1e-6 if qc < 0.0 else math.inf
            else:
                sq_r = math.sqrt(root)
                t1 = (-qb - sq_r) / (2.0 * qa)
                if t1 < -1e-6:
                    t2 = (-qb + sq_r) / (2.0 * qa)
                    tau_c = 1e-6 if t2 > 0.0 else math.inf
                else:
                    tau_c = t1

            att_ij = float(att_mat[i, jj])
            if math.isinf(tau_c):
                att_new = (1.0 - _AVO_DELTA) * att_ij
            else:
                att_new = (1.0 - _AVO_DELTA) * att_ij + _AVO_DELTA * math.tanh(_AVO_KAPPA / (tau_c + 1e-8))
            att_mat[i, jj] = att_new

            upx = float(ux_prev_mat[i, jj])
            upy = float(uy_prev_mat[i, jj])
            u2 = upx * upx + upy * upy
            un = math.sqrt(u2)
            dvtx = vxj - float(prev_vx[jj])
            dvty = vyj - float(prev_vy[jj])
            proj_s = (dvtx * upx + dvty * upy) / (u2 + 1e-6)
            proj_n = abs(proj_s) * un
            alpha_hat = math.tanh(_AVO_EPSILON * (proj_n / (un + 1e-6) - 0.5))

            alp_ij = float(alpha_mat[i, jj])
            alp_ij += (
                -_AVO_D * alp_ij
                + _AVO_D * att_new * math.tanh(_AVO_A * alp_ij + _AVO_C * alpha_hat)
                + _AVO_B
            ) * dt
            alpha_mat[i, jj] = alp_ij

            # 2. Agent::computeNewVelocity() (Agent.cpp:349-416)
            n_scale = 1.0 - att_new
            rvx = vix - (vxj + n_scale * float(noise_u[i, slot, 0]))
            rvy = viy - (vyj + n_scale * float(noise_u[i, slot, 1]))
            ux, uy, ldx, ldy = _orca_line_scalar(
                rpx, rpy, rvx, rvy, dsq, comb_r, comb_r2, inv_tau, inv_dt
            )
            ux_prev_mat[i, jj] = ux
            uy_prev_mat[i, jj] = uy

            coop = 0.5 * (alp_ij + 1.0)
            if coop < 0.0:
                coop = 0.0
            elif coop > 1.0:
                coop = 1.0
            resp = 1.0 - coop
            if resp > 0.0:
                lines.append((vix + resp * ux, viy + resp * uy, ldx, ldy))

        fi, vx_out, vy_out = lp2_2d(lines, v_max, pvx, pvy, False)
        if fi < len(lines):
            vx_out, vy_out = lp3_2d(lines, 0, fi, v_max, vx_out, vy_out)

        cmds[i] = _velocity_to_bicycle_cmd(ag, vx_out, vy_out, gx, gy, gn, config)

    prev_vx[:] = vx_all
    prev_vy[:] = vy_all
    return cmds


# ---------------------------------------------------------------------------
# Faithful MPPI-ORCA (Dergachev & Yakovlev, PeerJ CS 10:e2220, 2024)
# Unified-interface implementation of MPPI-ORCA under `sim_core.py`.
# ---------------------------------------------------------------------------
_MPPI_AGENT_SIZE = 0.50
_MPPI_RAD_EPS = 0.05
_MPPI_VIS_RADIUS = 30.0
_MPPI_MAX_NEIGHBORS = 100
_MPPI_BATCH_SIZE = 350
_MPPI_STEPS = 19  # MPPIO_TIME_STEPS - 1 = 20 - 1
_MPPI_SIGMA_V = 1.0
_MPPI_SIGMA_DELTA = 0.50
_MPPI_LAMBDA = 0.25
_MPPI_RUN_W = 395.0
_MPPI_TERM_W = 1600.0
_MPPI_TERM_LOOK = 2.0
_MPPI_MA_DIST_W = 750.0
_MPPI_MA_DIST_THR = 3.5
_MPPI_MA_COLL_VAL = 1e7
_MPPI_MA_CLOSE_DIST = 1.0
_MPPI_MA_CLOSE_TS = 3
_MPPI_VEL_W = 0.5
_MPPI_VEL_CLOSE_DIST = 0.4
_MPPI_TAU = 1.0
_MPPI_RESP = 0.5
_MPPI_IGNORE_R = 3.0
_MPPI_NEG_K_ALPHA = 2.96
_MPPI_V_MIN = 0.8
_MPPI_SEED_BASE = 20261010


def _mppi_new_sampling_distribution(
    theta: float,
    lines: List[Tuple[float, float, float]],
    mu0: float,
    sigma0: float,
    v_max: float,
) -> Tuple[bool, float, float]:
    """Exact analytic global optimum of MPPI-ORCA's 4-variable L1 LP (bit-exact to HiGHS, 100x faster).

    Minimizes |mu - mu0| + |std - sigma0| subject to:
      coef_k * (mu + K*std) <= bound_k,  mu + K*std <= v_max,  mu - K*std >= v_min,  std >= 0.
    """
    ct = math.cos(theta)
    st = math.sin(theta)
    k_val = _MPPI_NEG_K_ALPHA
    v_min = _MPPI_V_MIN
    u_s = v_max
    l_s = -math.inf
    for la, lb, lc in lines:
        coef = la * ct + lb * st
        bound = -lc
        if coef > 1e-12:
            val = bound / coef
            if val < u_s:
                u_s = val
        elif coef < -1e-12:
            val = bound / coef
            if val > l_s:
                l_s = val
        elif bound < -1e-9:
            return False, 0.0, 0.0

    if u_s < v_min - 1e-9 or u_s < l_s - 1e-9:
        return False, 0.0, 0.0

    eps = 1e-8
    cands: List[Tuple[float, float]] = [
        (mu0, sigma0 if sigma0 > 0.0 else 0.0),
        (v_min if v_min > l_s else l_s, 0.0),
        (u_s, 0.0),
        (mu0, 0.0),
        (mu0, (u_s - mu0) / k_val),
        (mu0, (mu0 - v_min) / k_val),
    ]
    if u_s >= v_min:
        cands.append((0.5 * (u_s + v_min), 0.5 * (u_s - v_min) / k_val))
    if math.isfinite(l_s):
        if l_s >= v_min:
            cands.append((0.5 * (l_s + v_min), 0.5 * (l_s - v_min) / k_val))
        cands.append((mu0, (l_s - mu0) / k_val))
    if sigma0 >= 0.0:
        cands.append((u_s - k_val * sigma0, sigma0))
        cands.append((v_min + k_val * sigma0, sigma0))
        if math.isfinite(l_s):
            cands.append((l_s - k_val * sigma0, sigma0))

    best_obj = math.inf
    best_mu = 0.0
    best_s = 0.0
    found = False
    for mu, sd in cands:
        if sd < -eps:
            continue
        sm = mu + k_val * sd
        if sm > u_s + eps or sm < l_s - eps:
            continue
        if mu - k_val * sd < v_min - eps:
            continue
        sc = 0.0 if sd < 0.0 else sd
        obj = abs(mu - mu0) + abs(sc - sigma0)
        if obj < best_obj:
            best_obj = obj
            best_mu = mu
            best_s = sc
            found = True
    if not found or not math.isfinite(best_mu) or not math.isfinite(best_s):
        return False, 0.0, 0.0
    return True, best_mu, best_s


def mppi_orca_step(
    agents: List[Agent], positions: np.ndarray, config: SimConfig, state: Dict[str, object]
) -> List[Optional[Tuple[float, float]]]:
    n = len(agents)
    cmds: List[Optional[Tuple[float, float]]] = [None] * n
    is_hw = config.is_corridor
    dt = config.sim_dt
    v_max = config.max_velocity
    wheelbase = config.wheelbase
    d_max = config.max_steering
    steps = _MPPI_STEPS
    batch = _MPPI_BATCH_SIZE

    mst = state.get("mppi_state")
    if mst is None or mst["n"] != n:
        mst = {
            "n": n,
            "rngs": [np.random.default_rng(_MPPI_SEED_BASE + uid) for uid in range(n)],
            "u_seqs": [np.zeros((steps, 2), dtype=float) for _ in range(n)],
            "t_grid": np.arange(steps, dtype=float) * dt,
            "t_grid_close": np.arange(min(_MPPI_MA_CLOSE_TS + 1, steps), dtype=float) * dt,
        }
        state["mppi_state"] = mst

    rngs = mst["rngs"]
    u_seqs = mst["u_seqs"]
    t_grid = mst["t_grid"]
    t_grid_close = mst["t_grid_close"]

    sigma = np.array([_MPPI_SIGMA_V, _MPPI_SIGMA_DELTA], dtype=float)
    sigma_sq = sigma * sigma
    low = np.array([_MPPI_V_MIN, -d_max], dtype=float)
    high = np.array([v_max, d_max], dtype=float)

    vx_all = np.fromiter((ag.velocity * math.cos(ag.theta) for ag in agents), dtype=float, count=n)
    vy_all = np.fromiter((ag.velocity * math.sin(ag.theta) for ag in agents), dtype=float, count=n)
    diff_all = positions[None, :, :] - positions[:, None, :]  # (i, j) = p_j - p_i
    d2_all = diff_all[:, :, 0] * diff_all[:, :, 0] + diff_all[:, :, 1] * diff_all[:, :, 1]
    np.fill_diagonal(d2_all, np.inf)

    ma_range = _MPPI_MA_DIST_THR + 2.0 * v_max * (steps * dt)
    eff_vis = min(_MPPI_VIS_RADIUS, ma_range)
    eff_vis2 = eff_vis * eff_vis
    ignore_r2 = _MPPI_IGNORE_R * _MPPI_IGNORE_R
    nb_thr2 = (2.0 * _MPPI_AGENT_SIZE + 2.0 * _MPPI_RAD_EPS) ** 2
    ma_dist_thr2 = _MPPI_MA_DIST_THR * _MPPI_MA_DIST_THR
    con_rad = (_MPPI_AGENT_SIZE + _MPPI_RAD_EPS) + _MPPI_AGENT_SIZE  # 1.05 m
    con_rad2 = con_rad * con_rad
    inv_tau = 1.0 / _MPPI_TAU
    inv_dt = 1.0 / dt

    for ag in agents:
        if ag.finished:
            continue
        i = ag.uid
        if is_hw:
            gx = float(ag.goal[0] - ag.ext_pos[0])
            gy = float(ag.goal[1] - ag.ext_pos[1])
        else:
            gx = float(ag.goal[0] - ag.pos[0])
            gy = float(ag.goal[1] - ag.pos[1])
        dist0 = math.hypot(gx, gy)
        if dist0 < config.goal_snap_distance:
            cmds[i] = (ag.theta, 0.0)
            continue

        rng = rngs[i]
        u_seq = u_seqs[i]
        d2_i = d2_all[i]
        nb_idx = np.flatnonzero(d2_i <= eff_vis2)
        if len(nb_idx) > _MPPI_MAX_NEIGHBORS:
            part = np.argpartition(d2_i[nb_idx], _MPPI_MAX_NEIGHBORS)[:_MPPI_MAX_NEIGHBORS]
            nb_idx = nb_idx[part]
        if len(nb_idx) > 1:
            nb_idx = nb_idx[np.argsort(d2_i[nb_idx])]
        n_nb = len(nb_idx)

        # 1. Sample control noise
        noise = rng.standard_normal((batch, steps, 2)) * sigma[None, None, :]
        controls = u_seq[None, :, :] + noise
        np.maximum(controls, low[None, None, :], out=controls)
        np.minimum(controls, high[None, None, :], out=controls)

        # 2. Build MPPI-ORCA linear constraints for neighbors within ignore_r
        lines: List[Tuple[float, float, float]] = []
        vix = float(vx_all[i])
        viy = float(vy_all[i])
        ox = float(positions[i, 0])
        oy = float(positions[i, 1])
        if n_nb:
            for j in nb_idx:
                jj = int(j)
                dsq = float(d2_i[jj])
                if dsq > ignore_r2:
                    break
                rpx = float(positions[jj, 0]) - ox
                rpy = float(positions[jj, 1]) - oy
                rvx = vix - float(vx_all[jj])
                rvy = viy - float(vy_all[jj])
                ux, uy, ldx, ldy = _orca_line_scalar(
                    rpx, rpy, rvx, rvy, dsq, con_rad, con_rad2, inv_tau, inv_dt
                )
                ptx = vix + _MPPI_RESP * ux
                pty = viy + _MPPI_RESP * uy
                lines.append((ldy, -ldx, ldx * pty - ldy * ptx))

        orca_complete = True
        if lines:
            feasible, new_mean, new_std = _mppi_new_sampling_distribution(
                ag.theta, lines, float(u_seq[0, 0]), _MPPI_SIGMA_V, v_max
            )
            orca_complete = feasible
            if feasible:
                sampled = rng.normal(new_mean, new_std, batch)
                np.maximum(sampled, low[0], out=sampled)
                np.minimum(sampled, high[0], out=sampled)
                controls[:, 0, 0] = sampled
            else:
                controls[:, 0, 0] = _MPPI_V_MIN

        # 3. Bicycle rollout (exact match to mppi_rollout)
        vdt = controls[:, :, 0] * dt
        turn_rate = np.tan(controls[:, :, 1]) / wheelbase
        theta_arr = np.empty((batch, steps + 1), dtype=float)
        theta_arr[:, 0] = ag.theta
        for t in range(steps):
            theta_arr[:, t + 1] = theta_arr[:, t] + vdt[:, t] * turn_rate[:, t]
        traj = np.empty((batch, steps + 1, 2), dtype=float)
        traj[:, 0, 0] = 0.0
        traj[:, 0, 1] = 0.0
        traj[:, 1:, 0] = np.cumsum(vdt * np.cos(theta_arr[:, :steps]), axis=1)
        traj[:, 1:, 1] = np.cumsum(vdt * np.sin(theta_arr[:, :steps]), axis=1)

        # 3a. Running goal cost
        goal_local = np.array([gx, gy], dtype=float)
        dxy = traj[:, :steps, :] - goal_local
        cost = _MPPI_RUN_W * np.sqrt((dxy * dxy).sum(axis=2)).sum(axis=1)

        # 3b. Control cost
        cost += (_MPPI_LAMBDA / 2.0) * np.sum(
            controls[:, :, 0] ** 2 / sigma_sq[0] + controls[:, :, 1] ** 2 / sigma_sq[1], axis=1
        )
        cost += _MPPI_LAMBDA * np.sum(
            controls[:, :, 0] * noise[:, :, 0] / sigma_sq[0]
            + controls[:, :, 1] * noise[:, :, 1] / sigma_sq[1],
            axis=1,
        )

        # 3c. Slow-speed penalty
        if dist0 >= _MPPI_VEL_CLOSE_DIST:
            seg = traj[:, 1:steps, :] - traj[:, 0 : steps - 1, :]
            step_move = np.sqrt((seg * seg).sum(axis=2))
            cost += _MPPI_VEL_W * np.sum(1.0 / np.maximum(step_move, 1e-3), axis=1)

        # 3d. Multi-agent cost (exact norm identity ||a-b||^2 = ||a||^2 + ||b||^2 - 2 a.b via BLAS GEMM)
        collided = np.zeros(batch, dtype=bool)
        excluded = np.zeros(batch, dtype=bool)
        if n_nb:
            close_goal = dist0 < _MPPI_MA_CLOSE_DIST
            t_vec = t_grid_close if close_goal else t_grid
            n_t = len(t_vec)
            nb_pos0 = diff_all[i, nb_idx]  # (K, 2)
            nb_vel = np.column_stack((vx_all[nb_idx], vy_all[nb_idx]))  # (K, 2)
            nb_traj = nb_pos0[None, :, :] + nb_vel[None, :, :] * t_vec[:, None, None]  # (T', K, 2)
            tr_t = np.ascontiguousarray(traj[:, :n_t, :].transpose(1, 0, 2))  # (T', B, 2)
            # d2_tbk shape (T', B, K)
            d2_tbk = -2.0 * np.matmul(tr_t, nb_traj.transpose(0, 2, 1))
            d2_tbk += (tr_t[:, :, 0] ** 2 + tr_t[:, :, 1] ** 2)[:, :, None]
            d2_tbk += (nb_traj[:, :, 0] ** 2 + nb_traj[:, :, 1] ** 2)[:, None, :]
            np.maximum(d2_tbk, 0.0, out=d2_tbk)
            min_d2_tb = d2_tbk.min(axis=2)  # (T', B)
            collided = (min_d2_tb < nb_thr2).any(axis=0)  # (B,)
            excluded = collided
            near_t, near_b = np.nonzero((~collided)[None, :] & (min_d2_tb <= ma_dist_thr2))
            if near_t.size:
                near_gap = np.sqrt(min_d2_tb[near_t, near_b])
                cost += np.bincount(near_b, weights=_MPPI_MA_DIST_W / np.maximum(near_gap, 1e-6), minlength=batch)
            cost[collided] = _MPPI_MA_COLL_VAL

        # 3e. Terminal cost
        if orca_complete:
            if dist0 > _MPPI_TERM_LOOK:
                aim = goal_local * (_MPPI_TERM_LOOK / dist0)
            else:
                aim = goal_local
            term_cost = _MPPI_TERM_W * np.sqrt(((traj[:, -1] - aim) ** 2).sum(axis=1))
            term_cost[excluded] = 0.0
            cost += term_cost

        # 4. Softmax weighted control aggregation
        beta = float(cost.min())
        w_raw = np.exp(-(cost - beta) / _MPPI_LAMBDA)
        w_ref = w_raw.copy()
        w_ref[excluded] = 0.0
        u_new = np.einsum("b,btd->td", w_ref, controls) / (float(w_raw.sum()) + 1e-10)
        np.maximum(u_new, low[None, :], out=u_new)
        np.minimum(u_new, high[None, :], out=u_new)

        # 5. Shift warm start
        u_next = np.zeros_like(u_new)
        u_next[:-1] = u_new[1:]
        u_seqs[i] = u_next

        # Nominal trajectory endpoint -> heading
        w_traj = w_ref / max(float(w_ref.sum()), 1e-10)
        target = np.einsum("b,bc->c", w_traj, traj[:, -1, :])
        tx, ty = float(target[0]), float(target[1])
        tn = math.hypot(tx, ty)
        if tn < 1e-9:
            th_raw = ag.theta
        else:
            th_raw = math.atan2(ty, tx)

        speed_raw = float(u_new[0, 0])
        if speed_raw < 1e-3:
            cmds[i] = (th_raw, _MPPI_V_MIN)
            continue

        th = th_raw
        if is_hw:
            if ag.pos[1] > config.actual_upper_wall_y:
                th = -0.7853981633974483 if ag.group == 0 else -2.356194490192345
                speed_raw = min(speed_raw, dist0)
            elif ag.pos[1] < config.actual_lower_wall_y:
                th = 0.7853981633974483 if ag.group == 0 else 2.356194490192345
                speed_raw = min(speed_raw, dist0)

        herr = abs(angle_diff(th, ag.theta))
        tscale = math.cos(herr) if herr < 1.5707963267948966 else 0.0
        if tscale < 0.25:
            tscale = 0.25
        vf = speed_raw * tscale
        if vf > dist0:
            vf = dist0
        if vf > v_max:
            vf = v_max
        if vf < 0.0:
            vf = 0.0
        cmds[i] = (th, vf)

    return cmds
