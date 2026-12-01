// SPDX-License-Identifier: Apache-2.0
//! Zero-unsafe, zero-heap 5-variable Goldfarb-Idnani Dual Active-Set QP solver and
//! exact `CbvfSafetyFilter::step_100hz` parity port of `core/rta_companion/src/cbvf_safety_filter.cpp`.

use std::f64::consts::PI;

use crate::finite::Vec3Ned;

pub const K_MASS_KG: f64 = 240.0;
pub const K_GRAVITY: f64 = 9.80665;
const K_COS_PI_OVER_8: f64 = 0.9238795325112867;
const K_CD_R: f64 = 0.001225;
const K_CD_Z: f64 = 0.00245;
const K_DVR_MAX: f64 = 0.50;
const K_DVZ_MAX: f64 = 0.35;
const K_CLUTTER_INFLATE_M: f64 = 1.50;
const K_BRT_FALLBACK_THRESH_M: f64 = -0.25;
const MAX_ACTIVE_HAZARDS: usize = 15;
const MAX_GENERAL_ROWS: usize = 27;
const MAX_HALFSPACES: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlightRegime {
    Nominal = 0,
    SingleLoss = 1,
    CrossDual = 2,
    SameArmActiveSpin = 3,
    CriticalDescent = 4,
}

#[derive(Debug, Clone, Copy)]
pub struct CapabilityEnvelope {
    pub regime: FlightRegime,
    pub t_max_n: f32,
    pub a_xy_max: f32,
    pub tilt_max_rad: f32,
    pub v_term_v: f32,
    pub soc: f32,
    pub spin_rate_ref: f32,
    pub spin_rate_meas: f32,
}

impl Default for CapabilityEnvelope {
    fn default() -> Self {
        Self {
            regime: FlightRegime::Nominal,
            t_max_n: 5886.0,
            a_xy_max: 6.87,
            tilt_max_rad: 0.45,
            v_term_v: 403.2,
            soc: 0.80,
            spin_rate_ref: 0.0,
            spin_rate_meas: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct HazardPoint {
    pub pos_ned: [f64; 3],
    pub vel_ned: [f64; 3],
    pub accel_ned: [f64; 3],
    pub radius_h_m: f64,
    pub radius_z_m: f64,
    pub gamma: f64,
    pub kind: u8,
}

impl Default for HazardPoint {
    fn default() -> Self {
        Self {
            pos_ned: [0.0; 3],
            vel_ned: [0.0; 3],
            accel_ned: [0.0; 3],
            radius_h_m: 0.0,
            radius_z_m: 0.0,
            gamma: 1.2,
            kind: 0,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct SafetyFilterOutput {
    pub a_safe_ned: [f64; 3],
    pub yaw_rate_safe: f64,
    pub slack: f64,
    pub min_cbvf_v: f64,
    pub grad_min: [f64; 4],
    pub last_mapped_r_min: f64,
    pub last_mapped_vz_min: f64,
    pub qp_exit_flag: i32,
    pub qp_iters: i32,
    pub active_hazards: u16,
    pub used_hj_fallback: bool,
    pub cel_latched: bool,
    pub clutter_inflated: bool,
}

impl Default for SafetyFilterOutput {
    fn default() -> Self {
        Self {
            a_safe_ned: [0.0; 3],
            yaw_rate_safe: 0.0,
            slack: 0.0,
            min_cbvf_v: 1e6,
            grad_min: [0.0; 4],
            last_mapped_r_min: 1e6,
            last_mapped_vz_min: 0.0,
            qp_exit_flag: 1,
            qp_iters: 0,
            active_hazards: 0,
            used_hj_fallback: false,
            cel_latched: false,
            clutter_inflated: false,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct QpRow {
    pub a: [f64; 5],
    pub b_lo: f64,
    pub b_hi: f64,
}

#[derive(Debug, Clone, Copy)]
pub struct QpSolution {
    pub x: [f64; 5],
    pub exit_flag: i32,
    pub iterations: i32,
    pub used_fallback: bool,
}

#[inline]
fn safe_clamp(v: f64, lo: f64, hi: f64, fallback: f64) -> f64 {
    if !v.is_finite() {
        return fallback;
    }
    v.clamp(lo, hi)
}

#[inline]
fn is_finite_arr3(v: [f64; 3]) -> bool {
    v[0].is_finite() && v[1].is_finite() && v[2].is_finite()
}

#[inline]
fn dot5(a: &[f64; 5], b: &[f64; 5]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] + a[4] * b[4]
}

/// Exact small Cholesky solve `M * r = c` for symmetric positive definite `q x q` (`q <= 5`).
fn cholesky_solve_small(q: usize, m: &[[f64; 5]; 5], c: &[f64; 5]) -> Option<[f64; 5]> {
    let mut l = [[0.0f64; 5]; 5];
    for i in 0..q {
        for j in 0..=i {
            let mut sum = m[i][j];
            for k in 0..j {
                sum -= l[i][k] * l[j][k];
            }
            if i == j {
                if !sum.is_finite() || sum <= 1e-13 {
                    return None;
                }
                l[i][j] = sum.sqrt();
            } else {
                l[i][j] = sum / l[j][j];
            }
        }
    }
    // Forward substitution: L * y = c
    let mut y = [0.0f64; 5];
    for i in 0..q {
        let mut sum = c[i];
        for k in 0..i {
            sum -= l[i][k] * y[k];
        }
        y[i] = sum / l[i][i];
    }
    // Backward substitution: L^T * r = y
    let mut r = [0.0f64; 5];
    for i in (0..q).rev() {
        let mut sum = y[i];
        for k in (i + 1)..q {
            sum -= l[k][i] * r[k];
        }
        r[i] = sum / l[i][i];
        if !r[i].is_finite() {
            return None;
        }
    }
    Some(r)
}

/// Zero-heap exact Goldfarb-Idnani (1983) Dual Active-Set solver for strictly convex
/// 5-variable diagonal QP:
/// `min 0.5 * x^T diag(h_diag) x + f^T x`
/// subject to `x_lo <= x <= x_hi` and `b_lo <= a_i^T x <= b_hi`.
pub fn solve_diag_qp_5(
    h_diag: [f64; 5],
    f: [f64; 5],
    x_lo: [f64; 5],
    x_hi: [f64; 5],
    rows: &[QpRow],
) -> QpSolution {
    let mut s = [0.0f64; 5];
    let mut x0 = [0.0f64; 5];
    for i in 0..5 {
        if !h_diag[i].is_finite() || h_diag[i] <= 0.0 || !f[i].is_finite() {
            return QpSolution {
                x: [0.0; 5],
                exit_flag: -2,
                iterations: 0,
                used_fallback: true,
            };
        }
        s[i] = 1.0 / h_diag[i].sqrt();
        x0[i] = -f[i] / h_diag[i];
    }

    // Build normalized halfspaces g_k^T y <= d_k in whitened space x = x0 + S * y.
    let mut g_norm = [[0.0f64; 5]; MAX_HALFSPACES];
    let mut d_norm = [0.0f64; MAX_HALFSPACES];
    let mut n_hs: usize = 0;

    let mut push_hs = |raw_g: [f64; 5], raw_d: f64| -> bool {
        if !raw_d.is_finite() {
            return true;
        }
        let mut g_tilde = [0.0f64; 5];
        let mut gx0 = 0.0f64;
        for i in 0..5 {
            if !raw_g[i].is_finite() {
                return true;
            }
            g_tilde[i] = raw_g[i] * s[i];
            gx0 += raw_g[i] * x0[i];
        }
        let d_tilde = raw_d - gx0;
        let norm2 = dot5(&g_tilde, &g_tilde);
        if norm2 <= 1e-24 {
            return d_tilde >= -1e-8;
        }
        if n_hs >= MAX_HALFSPACES {
            return false;
        }
        let inv_n = 1.0 / norm2.sqrt();
        for i in 0..5 {
            g_norm[n_hs][i] = g_tilde[i] * inv_n;
        }
        d_norm[n_hs] = d_tilde * inv_n;
        n_hs += 1;
        true
    };

    // Box bounds
    for i in 0..5 {
        if x_lo[i] > x_hi[i] + 1e-12 {
            return QpSolution {
                x: [0.0; 5],
                exit_flag: -1,
                iterations: 0,
                used_fallback: true,
            };
        }
        let mut e_pos = [0.0f64; 5];
        e_pos[i] = 1.0;
        if x_hi[i] < 1e19 && !push_hs(e_pos, x_hi[i]) {
            return QpSolution {
                x: [0.0; 5],
                exit_flag: -1,
                iterations: 0,
                used_fallback: true,
            };
        }
        let mut e_neg = [0.0f64; 5];
        e_neg[i] = -1.0;
        if x_lo[i] > -1e19 && !push_hs(e_neg, -x_lo[i]) {
            return QpSolution {
                x: [0.0; 5],
                exit_flag: -1,
                iterations: 0,
                used_fallback: true,
            };
        }
    }

    // General inequality rows
    for row in rows {
        if row.b_hi < 1e19 && !push_hs(row.a, row.b_hi) {
            return QpSolution {
                x: [0.0; 5],
                exit_flag: -1,
                iterations: 0,
                used_fallback: true,
            };
        }
        if row.b_lo > -1e19 {
            let neg_a = [-row.a[0], -row.a[1], -row.a[2], -row.a[3], -row.a[4]];
            if !push_hs(neg_a, -row.b_lo) {
                return QpSolution {
                    x: [0.0; 5],
                    exit_flag: -1,
                    iterations: 0,
                    used_fallback: true,
                };
            }
        }
    }

    let mut active_idx = [0usize; 5];
    let mut lambda = [0.0f64; 5];
    let mut q: usize = 0;
    let mut y = [0.0f64; 5];
    let mut total_iters: i32 = 0;

    const MAX_OUTER_ITERS: i32 = 64;
    const VIOL_TOL: f64 = 1e-10;

    for _outer in 0..MAX_OUTER_ITERS {
        // 1. Choose most violated constraint not already in active set.
        let mut best_p: Option<usize> = None;
        let mut max_viol = VIOL_TOL;
        for k in 0..n_hs {
            if active_idx[..q].contains(&k) {
                continue;
            }
            let viol = dot5(&g_norm[k], &y) - d_norm[k];
            if viol > max_viol {
                max_viol = viol;
                best_p = Some(k);
            }
        }

        let Some(p) = best_p else {
            // Verify primal feasibility across all constraints (including numerical drift)
            let mut worst_viol = 0.0f64;
            for k in 0..n_hs {
                let v = dot5(&g_norm[k], &y) - d_norm[k];
                if v > worst_viol {
                    worst_viol = v;
                }
            }
            if worst_viol > 1e-5 {
                return QpSolution {
                    x: [0.0; 5],
                    exit_flag: -3,
                    iterations: total_iters,
                    used_fallback: true,
                };
            }
            let mut x = [0.0f64; 5];
            for i in 0..5 {
                x[i] = x0[i] + s[i] * y[i];
                if !x[i].is_finite() {
                    return QpSolution {
                        x: [0.0; 5],
                        exit_flag: -3,
                        iterations: total_iters,
                        used_fallback: true,
                    };
                }
            }
            return QpSolution {
                x,
                exit_flag: 1,
                iterations: total_iters,
                used_fallback: false,
            };
        };

        let mut u_plus = 0.0f64;
        let mut added = false;

        // 2. Inner Goldfarb-Idnani dual step loop.
        for _inner in 0..16 {
            total_iters += 1;
            let mut r = [0.0f64; 5];
            if q > 0 {
                let mut m = [[0.0f64; 5]; 5];
                let mut c = [0.0f64; 5];
                for a in 0..q {
                    c[a] = dot5(&g_norm[active_idx[a]], &g_norm[p]);
                    for b in 0..=a {
                        let v = dot5(&g_norm[active_idx[a]], &g_norm[active_idx[b]]);
                        m[a][b] = v;
                        m[b][a] = v;
                    }
                }
                match cholesky_solve_small(q, &m, &c) {
                    Some(sol) => r = sol,
                    None => {
                        return QpSolution {
                            x: [0.0; 5],
                            exit_flag: -4,
                            iterations: total_iters,
                            used_fallback: true,
                        };
                    }
                }
            }

            // z = g_p - G_W^T * r (primal step direction orthogonal to active set)
            let mut z = g_norm[p];
            for j in 0..q {
                let rj = r[j];
                let gj = &g_norm[active_idx[j]];
                for i in 0..5 {
                    z[i] -= rj * gj[i];
                }
            }
            let z_norm2 = dot5(&z, &z);

            // t1: maximum step preserving dual feasibility lambda - t * r >= 0
            let mut t1 = f64::INFINITY;
            let mut block_j: Option<usize> = None;
            for j in 0..q {
                if r[j] > 1e-12 {
                    let ratio = lambda[j] / r[j];
                    let better = match block_j {
                        None => true,
                        Some(bj) => {
                            ratio < t1 - 1e-14
                                || ((ratio - t1).abs() <= 1e-14 && active_idx[j] < active_idx[bj])
                        }
                    };
                    if better {
                        t1 = ratio;
                        block_j = Some(j);
                    }
                }
            }

            // t2: full step to make incoming constraint p tight
            let viol_p = dot5(&g_norm[p], &y) - d_norm[p];
            let t2 = if z_norm2 > 1e-16 {
                (viol_p / z_norm2).max(0.0)
            } else {
                f64::INFINITY
            };

            let t = t1.min(t2);
            if !t.is_finite() {
                // Primal infeasible
                return QpSolution {
                    x: [0.0; 5],
                    exit_flag: -1,
                    iterations: total_iters,
                    used_fallback: true,
                };
            }

            if t2.is_finite() {
                for i in 0..5 {
                    y[i] -= t * z[i];
                }
            }
            for j in 0..q {
                lambda[j] = (lambda[j] - t * r[j]).max(0.0);
            }
            u_plus += t;

            if t2 <= t1 {
                // Full step: add p to active set
                if q >= 5 {
                    return QpSolution {
                        x: [0.0; 5],
                        exit_flag: -5,
                        iterations: total_iters,
                        used_fallback: true,
                    };
                }
                active_idx[q] = p;
                lambda[q] = u_plus.max(0.0);
                q += 1;

                // Refresh exact primal y from active multipliers to prevent drift
                y = [0.0; 5];
                for j in 0..q {
                    let lj = lambda[j];
                    let gj = &g_norm[active_idx[j]];
                    for i in 0..5 {
                        y[i] -= lj * gj[i];
                    }
                }
                added = true;
                break;
            } else {
                // Partial step: drop blocking constraint block_j
                let drop = match block_j {
                    Some(j) => j,
                    None => {
                        return QpSolution {
                            x: [0.0; 5],
                            exit_flag: -1,
                            iterations: total_iters,
                            used_fallback: true,
                        };
                    }
                };
                for j in drop..(q - 1) {
                    active_idx[j] = active_idx[j + 1];
                    lambda[j] = lambda[j + 1];
                }
                q -= 1;
            }
        }

        if !added {
            return QpSolution {
                x: [0.0; 5],
                exit_flag: -6,
                iterations: total_iters,
                used_fallback: true,
            };
        }
    }

    QpSolution {
        x: [0.0; 5],
        exit_flag: -7,
        iterations: total_iters,
        used_fallback: true,
    }
}

#[derive(Debug, Clone, Copy)]
struct CbvfQueryResult {
    value_m: f64,
    grad: [f64; 4],
}

#[derive(Debug, Clone, Copy, Default)]
struct EvaluatedHazard {
    v_eff: f64,
    v_raw: f64,
    grad: [f64; 4],
    er_n: f64,
    er_e: f64,
    s_z: f64,
    r_clamped: f64,
    v_r: f64,
    v_perp2: f64,
    vz_rel: f64,
    a_obs_r: f64,
    a_obs_z_up: f64,
    gamma: f64,
}

fn analytic_cbvf_fallback(
    r: f64,
    vr: f64,
    z: f64,
    vz: f64,
    a_r_eff: f64,
    a_z_eff: f64,
) -> CbvfQueryResult {
    let v_close_r = (K_DVR_MAX - vr).max(0.0);
    let t_br = (v_close_r / a_r_eff.max(0.5)).min(6.0);
    let sr = (r - 4.5) - (v_close_r * t_br - 0.5 * a_r_eff * t_br * t_br);

    let v_close_z = (K_DVZ_MAX - vz).max(0.0);
    let t_bz = (v_close_z / a_z_eff.max(0.5)).min(6.0);
    let sz = (z - 3.0) - (v_close_z * t_bz - 0.5 * a_z_eff * t_bz * t_bz);

    if sr >= sz {
        CbvfQueryResult {
            value_m: sr - 0.1733,
            grad: [1.0, if v_close_r > 0.0 { t_br } else { 0.0 }, 0.0, 0.0],
        }
    } else {
        CbvfQueryResult {
            value_m: sz - 0.1733,
            grad: [0.0, 0.0, 1.0, if v_close_z > 0.0 { t_bz } else { 0.0 }],
        }
    }
}

pub fn project_to_actuator_cone(
    w_dir: [f64; 3],
    a_xy_max: f64,
    a_d_min: f64,
    a_d_max: f64,
    tilt_max_rad: f64,
) -> [f64; 3] {
    if !is_finite_arr3(w_dir)
        || !a_xy_max.is_finite()
        || !a_d_min.is_finite()
        || !a_d_max.is_finite()
        || !tilt_max_rad.is_finite()
    {
        return [0.0; 3];
    }
    let safe_xy = safe_clamp(a_xy_max, 0.5, 14.0, 0.5);
    let safe_d_min = a_d_min.min(a_d_max);
    let safe_d_max = a_d_min.max(a_d_max);
    let tan_t = safe_clamp(tilt_max_rad, 0.05, 0.85, 0.08).tan();
    let w_xy = w_dir[0].hypot(w_dir[1]);
    let (ux, uy) = if w_xy.is_finite() && w_xy > 1e-9 {
        (w_dir[0] / w_xy, w_dir[1] / w_xy)
    } else {
        (0.0, 0.0)
    };

    let r_disk = safe_xy * K_COS_PI_OVER_8;
    let a_d_kink = safe_clamp(K_GRAVITY - r_disk / tan_t, safe_d_min, safe_d_max, 0.0);
    let cand_ad = [safe_d_min, a_d_kink, safe_d_max];

    let mut best_val = -1e30f64;
    let mut best = [0.0f64; 3];
    for ad in cand_ad {
        let r_cone = ((-ad + K_GRAVITY) * tan_t).max(0.0);
        let r_max = r_disk.min(r_cone);
        let val = w_xy * r_max + w_dir[2] * ad;
        if val.is_finite() && val > best_val {
            best_val = val;
            best = [ux * r_max, uy * r_max, ad];
        }
    }
    if is_finite_arr3(best) {
        best
    } else {
        [0.0; 3]
    }
}

/// Pure-Rust zero-unsafe 100 Hz CBVF-QP Safety Filter matching C++20 `CbvfSafetyFilter`.
#[derive(Debug, Default)]
pub struct CbvfSafetyFilter {
    cel_latched: bool,
}

impl CbvfSafetyFilter {
    pub fn new() -> Self {
        Self { cel_latched: false }
    }

    pub fn reset(&mut self) {
        self.cel_latched = false;
    }

    pub fn is_cel_latched(&self) -> bool {
        self.cel_latched
    }

    pub fn step_100hz(
        &mut self,
        pos_ned: Vec3Ned,
        vel_ned: Vec3Ned,
        a_nom_ned: [f64; 3],
        yaw_rate_nom: f64,
        env: &CapabilityEnvelope,
        hazards: &[HazardPoint],
    ) -> SafetyFilterOutput {
        let mut out = SafetyFilterOutput::default();

        // 1. Irreversible CEL latch on SAME_ARM_ACTIVE_SPIN or CRITICAL_DESCENT.
        if matches!(
            env.regime,
            FlightRegime::SameArmActiveSpin | FlightRegime::CriticalDescent
        ) {
            self.cel_latched = true;
        }
        out.cel_latched = self.cel_latched;

        let a_nom_safe = [
            safe_clamp(a_nom_ned[0], -1e4, 1e4, 0.0),
            safe_clamp(a_nom_ned[1], -1e4, 1e4, 0.0),
            safe_clamp(a_nom_ned[2], -1e4, 1e4, 0.0),
        ];
        let yaw_nom_safe = safe_clamp(yaw_rate_nom, -100.0, 100.0, 0.0);

        let a_xy_max = safe_clamp(f64::from(env.a_xy_max), 0.5, 14.0, 0.5);
        let tilt_max = safe_clamp(f64::from(env.tilt_max_rad), 0.08, 0.70, 0.08);
        let a_up_raw = if env.t_max_n.is_finite() {
            f64::from(env.t_max_n) / K_MASS_KG - K_GRAVITY
        } else {
            0.8
        };
        let a_up_max = safe_clamp(a_up_raw, 0.8, 30.0, 0.8);
        let a_d_min = -a_up_max;
        let a_d_max = 4.0;

        let spin_meas_valid = env.spin_rate_meas.is_finite();
        let spin_rate_meas = if spin_meas_valid {
            f64::from(env.spin_rate_meas)
        } else {
            0.0
        };
        let spin_rate_ref = safe_clamp(f64::from(env.spin_rate_ref), -10.0, 10.0, 0.0);

        // 2. Latched CEL mode
        if self.cel_latched {
            let z_agl = (-pos_ned.d.get()).max(0.0);
            let vz_up = -vel_ned.d.get();
            let mut a_up_cmd = -a_nom_safe[2];
            let vz_sink_lim = if z_agl > 10.0 {
                2.5
            } else if z_agl > 5.0 {
                1.5
            } else if z_agl > 1.0 {
                0.9
            } else {
                0.6
            };
            if -vz_up > vz_sink_lim {
                a_up_cmd = a_up_cmd.max(2.5 * (-vz_up - vz_sink_lim));
            } else if spin_meas_valid && spin_rate_meas.abs() < 1.5 && z_agl > 12.0 && -vz_up < 2.2
            {
                a_up_cmd = a_up_cmd.min(-0.6);
            }
            let a_up_safe = safe_clamp(a_up_cmd, -a_d_max, a_up_max, 0.0);
            let spin_locked = spin_meas_valid && spin_rate_meas.abs() >= 1.5;
            let a_n = if spin_locked {
                safe_clamp(-0.25 * vel_ned.n.get(), -0.5, 0.5, 0.0)
            } else {
                0.0
            };
            let a_e = if spin_locked {
                safe_clamp(-0.25 * vel_ned.e.get(), -0.5, 0.5, 0.0)
            } else {
                0.0
            };
            out.a_safe_ned = [a_n, a_e, -a_up_safe];
            out.yaw_rate_safe = spin_rate_ref;
            out.qp_exit_flag = 1;
            out.qp_iters = 0;
            return out;
        }

        // 3. CSFL mode: evaluate up to 15 most-critical hazards against analytic CBVF.
        let d_ar = 1.75;
        let d_az = 0.75;
        let v_cap = 16.0;

        let mut evals = [EvaluatedHazard::default(); MAX_ACTIVE_HAZARDS];
        let mut n_eval: usize = 0;

        let p_up = -pos_ned.d.get();
        let v_up = -vel_ned.d.get();

        for h in hazards {
            if !is_finite_arr3(h.pos_ned) {
                continue;
            }
            let d_n = pos_ned.n.get() - h.pos_ned[0];
            let d_e = pos_ned.e.get() - h.pos_ned[1];
            let r_raw = d_n.hypot(d_e);
            if !r_raw.is_finite() {
                continue;
            }
            let r_clamped = r_raw.max(0.5);
            let (er_n, er_e) = if r_raw > 1e-6 {
                (d_n / r_raw, d_e / r_raw)
            } else {
                (1.0, 0.0)
            };

            let h_vx = safe_clamp(h.vel_ned[0], -1e4, 1e4, 0.0);
            let h_vy = safe_clamp(h.vel_ned[1], -1e4, 1e4, 0.0);
            let h_vz = safe_clamp(h.vel_ned[2], -1e4, 1e4, 0.0);
            let h_ax = safe_clamp(h.accel_ned[0], -1e3, 1e3, 0.0);
            let h_ay = safe_clamp(h.accel_ned[1], -1e3, 1e3, 0.0);
            let h_az = safe_clamp(h.accel_ned[2], -1e3, 1e3, 0.0);
            let h_rad_h = safe_clamp(h.radius_h_m, 0.0, 1e5, 0.0);
            let h_rad_z = safe_clamp(h.radius_z_m, 0.0, 1e5, 0.0);
            let h_gamma = safe_clamp(h.gamma, 0.2, 5.0, 1.2);

            let v_rel_n = vel_ned.n.get() - h_vx;
            let v_rel_e = vel_ned.e.get() - h_vy;
            let v_r = er_n * v_rel_n + er_e * v_rel_e;
            let v_perp2_raw = v_rel_n * v_rel_n + v_rel_e * v_rel_e - v_r * v_r;
            let v_perp2 = if v_perp2_raw.is_finite() {
                v_perp2_raw.max(0.0)
            } else {
                0.0
            };

            let p_obs_up = -h.pos_ned[2];
            let v_obs_up = -h_vz;
            let dz_signed = p_up - p_obs_up;
            if !dz_signed.is_finite() || !v_r.is_finite() {
                continue;
            }
            let s_z = if dz_signed >= 0.0 { 1.0 } else { -1.0 };
            let z_eff = dz_signed.abs() - h_rad_z;
            let vz_rel = s_z * (v_up - v_obs_up);
            let r_eff = r_clamped - h_rad_h;
            if !z_eff.is_finite() || !vz_rel.is_finite() || !r_eff.is_finite() {
                continue;
            }

            let q = if h.kind == 4 {
                // Infinite horizontal terrain floor: pure vertical braking CBVF (never push sideways).
                let a_z_eff = (a_up_max - d_az).max(0.5);
                let v_close_z = (K_DVZ_MAX - vz_rel).max(0.0);
                let t_bz = (v_close_z / a_z_eff).min(6.0);
                CbvfQueryResult {
                    value_m: (z_eff - 3.0)
                        - (v_close_z * t_bz - 0.5 * a_z_eff * t_bz * t_bz)
                        - 0.15,
                    grad: [0.0, 0.0, 1.0, if v_close_z > 0.0 { t_bz } else { 0.0 }],
                }
            } else if z_eff < -5.0 {
                // Tall vertical barrier / CTR wall: horizontal radial braking CBVF.
                let a_r_eff = (a_xy_max - d_ar).max(0.5);
                let v_close_r = (K_DVR_MAX - v_r).max(0.0);
                let t_br = (v_close_r / a_r_eff).min(6.0);
                CbvfQueryResult {
                    value_m: (r_eff - 4.5)
                        - (v_close_r * t_br - 0.5 * a_r_eff * t_br * t_br)
                        - 0.15,
                    grad: [1.0, if v_close_r > 0.0 { t_br } else { 0.0 }, 0.0, 0.0],
                }
            } else {
                analytic_cbvf_fallback(
                    r_eff,
                    v_r,
                    z_eff,
                    vz_rel,
                    (a_xy_max - d_ar).max(0.5),
                    (a_up_max - d_az).max(0.5),
                )
            };

            if !q.value_m.is_finite() || !q.grad.iter().all(|g| g.is_finite()) {
                continue;
            }

            let eh = EvaluatedHazard {
                v_raw: q.value_m,
                v_eff: q.value_m,
                grad: q.grad,
                er_n,
                er_e,
                s_z,
                r_clamped,
                v_r,
                v_perp2,
                vz_rel,
                a_obs_r: er_n * h_ax + er_e * h_ay,
                a_obs_z_up: -h_az,
                gamma: h_gamma,
            };

            if n_eval < MAX_ACTIVE_HAZARDS {
                evals[n_eval] = eh;
                n_eval += 1;
            } else {
                let mut max_idx = 0usize;
                for j in 1..MAX_ACTIVE_HAZARDS {
                    if evals[j].v_raw > evals[max_idx].v_raw {
                        max_idx = j;
                    }
                }
                if eh.v_raw < evals[max_idx].v_raw {
                    evals[max_idx] = eh;
                }
            }
        }

        // 4. Opposing-gradient clutter inflation (+1.5 m when e_r,i . e_r,j < -0.5)
        let mut inflated_mask = [false; MAX_ACTIVE_HAZARDS];
        for i in 0..n_eval {
            if evals[i].v_raw > 12.0 {
                continue;
            }
            for j in (i + 1)..n_eval {
                if evals[j].v_raw > 12.0 {
                    continue;
                }
                let dot_er = evals[i].er_n * evals[j].er_n + evals[i].er_e * evals[j].er_e;
                if dot_er < -0.5 {
                    inflated_mask[i] = true;
                    inflated_mask[j] = true;
                    out.clutter_inflated = true;
                }
            }
        }
        for i in 0..n_eval {
            if inflated_mask[i] {
                evals[i].v_eff -= K_CLUTTER_INFLATE_M;
            }
        }

        // Identify most-critical hazard k*
        let mut k_star = 0usize;
        let mut min_v = 1e6f64;
        for (i, eh) in evals.iter().enumerate().take(n_eval) {
            if eh.v_eff < min_v {
                min_v = eh.v_eff;
                k_star = i;
            }
        }
        out.active_hazards = n_eval as u16;
        out.min_cbvf_v = min_v;
        if n_eval > 0 {
            out.grad_min = evals[k_star].grad;
            out.last_mapped_r_min = evals[k_star].r_clamped;
            out.last_mapped_vz_min = evals[k_star].vz_rel;
        }

        // 5. BRT-outside deterministic fallback (min_V < -0.25 m) -> u*_HJ cone projection.
        if n_eval > 0 && min_v < K_BRT_FALLBACK_THRESH_M {
            let hs = evals[k_star];
            let mut wx = hs.grad[1] * hs.er_n;
            let mut wy = hs.grad[1] * hs.er_e;
            let mut wz = -hs.s_z * hs.grad[3];
            if wx.hypot(wy) < 1e-6 && wz.abs() < 1e-6 {
                wx = hs.grad[0] * hs.er_n;
                wy = hs.grad[0] * hs.er_e;
                wz = -hs.s_z * hs.grad[2];
            }
            out.a_safe_ned =
                project_to_actuator_cone([wx, wy, wz], a_xy_max, a_d_min, a_d_max, tilt_max);
            out.yaw_rate_safe = safe_clamp(yaw_nom_safe, -1.5, 1.5, 0.0);
            out.used_hj_fallback = true;
            out.qp_exit_flag = 1;
            out.qp_iters = 0;
            return out;
        }

        // 6. Pack 5-variable QP: u = [a_N, a_E, a_D, yaw_rate, slack]
        let v_h = vel_ned.horiz_norm();
        let need_vcap_row = v_h.is_finite() && (v_h > v_cap + 0.1) && (v_h > 1e-6);
        let max_haz_rows = if need_vcap_row { 14 } else { 15 };
        let n_haz_rows = n_eval.min(max_haz_rows);

        let h_diag = [1.0, 1.0, 2.0, 1.0, 1e4];
        let f = [
            -a_nom_safe[0],
            -a_nom_safe[1],
            -2.0 * a_nom_safe[2],
            -yaw_nom_safe,
            1e3,
        ];
        let x_lo = [-a_xy_max, -a_xy_max, a_d_min, -1.5, 0.0];
        let x_hi = [a_xy_max, a_xy_max, a_d_max, 1.5, 200.0];

        let mut rows = [QpRow {
            a: [0.0; 5],
            b_lo: -1e20,
            b_hi: 1e20,
        }; MAX_GENERAL_ROWS];
        let mut n_rows: usize = 0;

        // 6a. CBVF hazard rows
        for eh in evals.iter().take(n_haz_rows) {
            let [vr_g, vvr_g, vz_g, vvz_g] = eh.grad;
            let lf_v = vr_g * eh.v_r
                + vvr_g * (eh.v_perp2 / eh.r_clamped - K_CD_R * eh.v_r * eh.v_r.abs() - eh.a_obs_r)
                + vz_g * eh.vz_rel
                - vvz_g * (K_CD_Z * eh.vz_rel * eh.vz_rel.abs() + eh.s_z * eh.a_obs_z_up);
            let d_term = vr_g.abs() * K_DVR_MAX
                + vvr_g.abs() * d_ar
                + vz_g.abs() * K_DVZ_MAX
                + vvz_g.abs() * d_az;
            let rhs = -lf_v + d_term - eh.gamma * eh.v_eff;
            if !rhs.is_finite() {
                continue;
            }
            rows[n_rows] = QpRow {
                a: [vvr_g * eh.er_n, vvr_g * eh.er_e, -eh.s_z * vvz_g, 0.0, 1.0],
                b_lo: rhs,
                b_hi: 1e20,
            };
            n_rows += 1;
        }

        // 6b. Optional degraded v_cap_f speed-cap braking row
        if need_vcap_row {
            rows[n_rows] = QpRow {
                a: [vel_ned.n.get() / v_h, vel_ned.e.get() / v_h, 0.0, 0.0, -1.0],
                b_lo: -1e20,
                b_hi: -1.5 * (v_h - v_cap),
            };
            n_rows += 1;
        }

        // 6c. 8-gon inscribed horizontal acceleration disk
        let r_disk = a_xy_max * K_COS_PI_OVER_8;
        for j in 0..8 {
            let ang = (j as f64) * (0.25 * PI);
            rows[n_rows] = QpRow {
                a: [ang.cos(), ang.sin(), 0.0, 0.0, 0.0],
                b_lo: -1e20,
                b_hi: r_disk,
            };
            n_rows += 1;
        }

        // 6d. 4 tilt-thrust cone coupling rows
        let tan_t = tilt_max.tan();
        let g_tan_t = K_GRAVITY * tan_t;
        let tilt_signs = [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]];
        for sign in tilt_signs {
            rows[n_rows] = QpRow {
                a: [sign[0], sign[1], tan_t, 0.0, 0.0],
                b_lo: -1e20,
                b_hi: g_tan_t,
            };
            n_rows += 1;
        }

        let res = solve_diag_qp_5(h_diag, f, x_lo, x_hi, &rows[..n_rows]);
        out.qp_exit_flag = res.exit_flag;
        out.qp_iters = res.iterations;

        if !res.used_fallback && res.x.iter().all(|v| v.is_finite()) {
            out.a_safe_ned = [res.x[0], res.x[1], res.x[2]];
            out.yaw_rate_safe = res.x[3];
            out.slack = res.x[4];
            out.used_hj_fallback = false;
        } else {
            let w_dir = if n_eval > 0 {
                let hs = evals[k_star];
                [
                    hs.grad[1] * hs.er_n,
                    hs.grad[1] * hs.er_e,
                    -hs.s_z * hs.grad[3],
                ]
            } else {
                [-vel_ned.n.get(), -vel_ned.e.get(), -1.0]
            };
            out.a_safe_ned = project_to_actuator_cone(w_dir, a_xy_max, a_d_min, a_d_max, tilt_max);
            out.yaw_rate_safe = safe_clamp(yaw_nom_safe, -1.5, 1.5, 0.0);
            out.used_hj_fallback = true;
        }

        if !is_finite_arr3(out.a_safe_ned) || !out.yaw_rate_safe.is_finite() {
            out.a_safe_ned = [0.0; 3];
            out.yaw_rate_safe = 0.0;
            out.slack = 0.0;
            out.used_hj_fallback = true;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qp_unconstrained_and_box_clamped_exact() {
        let h = [1.0, 1.0, 2.0, 1.0, 1e4];
        let f = [-2.0, 3.0, -4.0, -0.5, 1e3];
        let lo = [-5.0, -5.0, -5.0, -1.5, 0.0];
        let hi = [5.0, 5.0, 4.0, 1.5, 200.0];
        let sol = solve_diag_qp_5(h, f, lo, hi, &[]);
        assert!(!sol.used_fallback);
        assert!((sol.x[0] - 2.0).abs() < 1e-10);
        assert!((sol.x[1] + 3.0).abs() < 1e-10);
        assert!((sol.x[2] - 2.0).abs() < 1e-10);
        assert!((sol.x[3] - 0.5).abs() < 1e-10);
        assert!(sol.x[4].abs() < 1e-10);
    }

    #[test]
    fn qp_projects_onto_halfspace_and_respects_kkt() {
        // Minimize 0.5 * ((x0 - 4)^2 + (x1 - 4)^2) s.t. x0 + x1 <= 2 => optimum (1, 1)
        let h = [1.0, 1.0, 2.0, 1.0, 1e4];
        let f = [-4.0, -4.0, 0.0, 0.0, 1e3];
        let lo = [-10.0, -10.0, -10.0, -1.5, 0.0];
        let hi = [10.0, 10.0, 10.0, 1.5, 200.0];
        let rows = [QpRow {
            a: [1.0, 1.0, 0.0, 0.0, 0.0],
            b_lo: -1e20,
            b_hi: 2.0,
        }];
        let sol = solve_diag_qp_5(h, f, lo, hi, &rows);
        assert!(!sol.used_fallback);
        assert!((sol.x[0] - 1.0).abs() < 1e-9);
        assert!((sol.x[1] - 1.0).abs() < 1e-9);
        assert!(sol.x[4].abs() < 1e-9);
    }

    #[test]
    fn qp_detects_infeasible_constraints_cleanly() {
        let h = [1.0, 1.0, 2.0, 1.0, 1e4];
        let f = [0.0; 5];
        let lo = [-1.0, -1.0, -1.0, -1.0, 0.0];
        let hi = [1.0, 1.0, 1.0, 1.0, 1.0];
        let rows = [QpRow {
            a: [1.0, 0.0, 0.0, 0.0, 0.0],
            b_lo: 5.0,
            b_hi: 1e20,
        }];
        let sol = solve_diag_qp_5(h, f, lo, hi, &rows);
        assert!(sol.used_fallback);
        assert_eq!(sol.exit_flag, -1);
    }

    #[test]
    fn cbvf_filter_brakes_before_ltfj_wall_and_triggers_hj_fallback_inside_brt() {
        let mut filter = CbvfSafetyFilter::new();
        let env = CapabilityEnvelope::default();

        // Approaching LTFJ east wall at 12 m/s from 35 m west -> CBVF QP must decelerate westward (a_E < 0)
        let wall = HazardPoint {
            pos_ned: [500.0, 126.0, -60.0],
            radius_h_m: 25.0,
            radius_z_m: 200.0,
            gamma: 1.5,
            kind: 3,
            ..Default::default()
        };
        let pos = Vec3Ned::new(500.0, 80.0, -60.0).expect("finite");
        let vel = Vec3Ned::new(0.0, 12.0, 0.0).expect("finite");
        let out = filter.step_100hz(pos, vel, [0.0, 3.0, 0.0], 0.0, &env, &[wall]);
        assert!(
            out.a_safe_ned[1] < 0.0,
            "expected westward braking, got {:?}",
            out.a_safe_ned
        );
        assert!(out.a_safe_ned.iter().all(|v| v.is_finite()));

        // Deep inside BRT -> deterministic u*_HJ cone fallback pushing strictly west
        let pos_in = Vec3Ned::new(500.0, 102.0, -60.0).expect("finite");
        let out_brt = filter.step_100hz(pos_in, vel, [0.0, 4.0, 0.0], 0.0, &env, &[wall]);
        assert!(out_brt.used_hj_fallback);
        assert!(out_brt.a_safe_ned[1] < -2.0);
    }

    #[test]
    fn cbvf_filter_clutter_inflation_and_vcap_braking() {
        let mut filter = CbvfSafetyFilter::new();
        let env = CapabilityEnvelope::default();
        let h_east = HazardPoint {
            pos_ned: [0.0, 12.0, -50.0],
            radius_h_m: 1.0,
            radius_z_m: 20.0,
            ..Default::default()
        };
        let h_west = HazardPoint {
            pos_ned: [0.0, -12.0, -50.0],
            radius_h_m: 1.0,
            radius_z_m: 20.0,
            ..Default::default()
        };
        let pos = Vec3Ned::new(0.0, 0.0, -50.0).expect("finite");
        let vel = Vec3Ned::new(20.0, 0.0, 0.0).expect("finite"); // exceeds v_cap = 16 m/s
        let out = filter.step_100hz(pos, vel, [2.0, 0.0, 0.0], 0.0, &env, &[h_east, h_west]);
        assert!(out.clutter_inflated);
        assert!(!out.used_hj_fallback);
        assert!(
            out.a_safe_ned[0] < -2.0,
            "v_cap braking row must decelerate overspeed, got {:?}",
            out.a_safe_ned
        );
    }

    #[test]
    fn exact_numerical_parity_with_cpp20_static_daqp_solver() {
        // Ground-truth reference vectors captured directly from C++20
        // `core/rta_companion/src/cbvf_safety_filter.cpp` (`StaticDaqpSolver<5, 32>`).
        let mut filter = CbvfSafetyFilter::new();
        let env = CapabilityEnvelope::default();

        let wall = HazardPoint {
            pos_ned: [500.0, 126.0, -60.0],
            radius_h_m: 25.0,
            radius_z_m: 200.0,
            gamma: 1.5,
            kind: 3,
            ..Default::default()
        };

        // Case A: LTFJ wall approach (active CBVF + tilt-cone coupling)
        let out_a = filter.step_100hz(
            Vec3Ned::new(500.0, 80.0, -60.0).unwrap(),
            Vec3Ned::new(0.0, 12.0, 0.0).unwrap(),
            [0.0, 3.0, 0.0],
            0.0,
            &env,
            &[wall],
        );
        assert!(!out_a.used_hj_fallback);
        assert!((out_a.a_safe_ned[0] - 0.0).abs() < 1e-6);
        assert!((out_a.a_safe_ned[1] - (-6.023_160_110)).abs() < 1e-6);
        assert!((out_a.a_safe_ned[2] - (-2.662_239_620)).abs() < 1e-6);
        assert!((out_a.min_cbvf_v - 1.091_210_596).abs() < 1e-6);

        // Case B: Deep inside BRT -> exact u*_HJ actuator-cone fallback
        let out_b = filter.step_100hz(
            Vec3Ned::new(500.0, 102.0, -60.0).unwrap(),
            Vec3Ned::new(0.0, 12.0, 0.0).unwrap(),
            [0.0, 4.0, 0.0],
            0.0,
            &env,
            &[wall],
        );
        assert!(out_b.used_hj_fallback);
        assert!((out_b.a_safe_ned[0] - 0.0).abs() < 1e-6);
        assert!((out_b.a_safe_ned[1] - (-6.347_052_283)).abs() < 1e-6);
        assert!((out_b.a_safe_ned[2] - (-14.718_350_000)).abs() < 1e-6);
        assert!((out_b.min_cbvf_v - (-20.908_789_404)).abs() < 1e-6);

        // Case C: Opposing-gradient clutter inflation + degraded v_cap speed braking
        let hs = [
            HazardPoint {
                pos_ned: [0.0, 12.0, -50.0],
                radius_h_m: 1.0,
                radius_z_m: 20.0,
                ..Default::default()
            },
            HazardPoint {
                pos_ned: [0.0, -12.0, -50.0],
                radius_h_m: 1.0,
                radius_z_m: 20.0,
                ..Default::default()
            },
        ];
        let out_c = filter.step_100hz(
            Vec3Ned::new(0.0, 0.0, -50.0).unwrap(),
            Vec3Ned::new(20.0, 0.0, 0.0).unwrap(),
            [2.0, 0.0, 0.0],
            0.0,
            &env,
            &hs,
        );
        assert!(!out_c.used_hj_fallback);
        assert!(out_c.clutter_inflated);
        assert!((out_c.a_safe_ned[0] - (-6.0)).abs() < 1e-6);
        assert!((out_c.a_safe_ned[1] - 0.0).abs() < 1e-6);
        assert!((out_c.a_safe_ned[2] - (-2.614_294_546)).abs() < 1e-6);
        assert!((out_c.min_cbvf_v - 4.825_585_937).abs() < 1e-6);

        // Case D: Nominal far from hazard -> unconstrained pass-through
        let out_d = filter.step_100hz(
            Vec3Ned::new(500.0, -400.0, -60.0).unwrap(),
            Vec3Ned::new(4.0, 0.0, 0.0).unwrap(),
            [1.0, -0.5, 0.2],
            0.3,
            &env,
            &[wall],
        );
        assert!(!out_d.used_hj_fallback);
        assert!((out_d.a_safe_ned[0] - 1.0).abs() < 1e-6);
        assert!((out_d.a_safe_ned[1] - (-0.5)).abs() < 1e-6);
        assert!((out_d.a_safe_ned[2] - 0.2).abs() < 1e-6);
        assert!((out_d.min_cbvf_v - 496.325_585_937).abs() < 1e-6);
    }

    #[test]
    fn terrain_floor_hazard_pushes_strictly_upward_never_sideways_during_low_agl() {
        let mut filter = CbvfSafetyFilter::new();
        let env = CapabilityEnvelope::default();
        let terrain = HazardPoint {
            pos_ned: [0.0, 0.0, 0.0],
            radius_h_m: 0.0,
            radius_z_m: 7.0,
            gamma: 1.6,
            kind: 4,
            ..Default::default()
        };
        // Low-AGL takeoff state (0.5 m AGL): must push strictly UP (a_D < -5), zero lateral shove!
        let out = filter.step_100hz(
            Vec3Ned::new(0.0, 0.0, -0.5).unwrap(),
            Vec3Ned::new(0.0, 0.0, 0.0).unwrap(),
            [0.0, 0.0, -2.0],
            0.0,
            &env,
            &[terrain],
        );
        assert!(out.used_hj_fallback);
        assert!(
            out.a_safe_ned[0].abs() < 1e-6,
            "lateral N shove: {:?}",
            out.a_safe_ned
        );
        assert!(
            out.a_safe_ned[1].abs() < 1e-6,
            "lateral E shove: {:?}",
            out.a_safe_ned
        );
        assert!(
            out.a_safe_ned[2] < -5.0,
            "must push upward: {:?}",
            out.a_safe_ned
        );
    }
}
