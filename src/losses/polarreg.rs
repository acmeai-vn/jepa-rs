use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::{Mutex, OnceLock};

pub const POLAR_MAX_SAMPLES: usize = 512;
const NORM_EPS: f64 = 1e-12;

type QuantileCache = OnceLock<Mutex<HashMap<(usize, usize), Vec<f32>>>>;

static CHI_QUANTILE_CACHE: QuantileCache = OnceLock::new();
static SPHERE_QUANTILE_CACHE: QuantileCache = OnceLock::new();

/// Peter J. Acklam rational approximation to the standard normal inverse CDF (probit).
/// Max relative error < 1.15e-9 across `p in (0, 1)`.
pub fn normal_icdf(p: f64) -> f64 {
    const A: [f64; 6] = [
        -3.969_683_028_665_376e1,
        2.209_460_984_245_205e2,
        -2.759_285_104_469_687e2,
        1.383_577_518_672_69e2,
        -3.066_479_806_614_716e1,
        2.506_628_277_459_239,
    ];
    const B: [f64; 5] = [
        -5.447_609_879_822_406e1,
        1.615_858_368_580_409e2,
        -1.556_989_798_598_866e2,
        6.680_131_188_771_972e1,
        -1.328_068_155_288_572e1,
    ];
    const C: [f64; 6] = [
        -7.784_894_002_430_293e-3,
        -3.223_964_580_411_365e-1,
        -2.400_758_277_161_838,
        -2.549_732_539_343_734,
        4.374_664_141_464_968,
        2.938_163_982_698_783,
    ];
    const D: [f64; 4] = [
        7.784_695_709_041_462e-3,
        3.224_671_290_700_398e-1,
        2.445_134_137_142_996,
        3.754_408_661_907_416,
    ];
    const P_LOW: f64 = 0.02425;
    const P_HIGH: f64 = 1.0 - P_LOW;

    let pc = p.clamp(1e-15, 1.0 - 1e-15);
    if pc < P_LOW {
        let q = (-2.0 * pc.ln()).sqrt();
        let num = (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q) + C[5];
        let den = ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q) + 1.0;
        num / den
    } else if pc <= P_HIGH {
        let q = pc - 0.5;
        let r = q * q;
        let num = ((((((A[0] * r + A[1]) * r + A[2]) * r + A[3]) * r + A[4]) * r) + A[5]) * q;
        let den = (((((B[0] * r + B[1]) * r + B[2]) * r + B[3]) * r) + B[4]) * r + 1.0;
        num / den
    } else {
        let q = (-2.0 * (1.0 - pc).ln()).sqrt();
        let num = (((((C[0] * q + C[1]) * q + C[2]) * q + C[3]) * q + C[4]) * q) + C[5];
        let den = ((((D[0] * q + D[1]) * q + D[2]) * q + D[3]) * q) + 1.0;
        -num / den
    }
}

/// Wilson-Hilferty scaled chi_d / sqrt(d) midpoint quantiles for `p_r = (r + 0.5) / count`.
pub fn chi_norm_quantiles(count: usize, dim: usize) -> Vec<f32> {
    if count == 0 || dim == 0 {
        return Vec::new();
    }
    let cache = CHI_QUANTILE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(&(count, dim)) {
            return hit.clone();
        }
    }

    let v = 2.0 / (9.0 * dim as f64);
    let s = v.sqrt();
    let inv_k = 1.0 / (count as f64);
    let mut out = Vec::with_capacity(count);
    for r in 0..count {
        let p = (r as f64 + 0.5) * inv_k;
        let z = normal_icdf(p);
        let w = (1.0 - v + s * z).max(0.0);
        out.push((w * w.sqrt()) as f32);
    }

    if let Ok(mut guard) = cache.lock() {
        guard.insert((count, dim), out.clone());
    }
    out
}

/// Exact-bijection Student-t_nu (`nu = dim - 1`) hypersphere inner-product quantiles `C_d`.
///
/// Uses exact closed-form expressions for `nu = 1` (`d = 2`) and `nu = 2` (`d = 3`), and
/// Hill (1970) 4-term Cornish-Fisher expansion for `nu >= 3` (`d >= 4`). Enforces exact
/// antisymmetry `q[r] == -q[count - 1 - r]` around `p = 0.5`.
pub fn sphere_dot_quantiles(count: usize, dim: usize) -> Vec<f32> {
    if count == 0 {
        return Vec::new();
    }
    if dim < 2 {
        return vec![0.0; count];
    }
    let cache = SPHERE_QUANTILE_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(guard) = cache.lock() {
        if let Some(hit) = guard.get(&(count, dim)) {
            return hit.clone();
        }
    }

    let nu = (dim - 1) as f64;
    let inv_k = 1.0 / (count as f64);
    let mut out = vec![0.0f32; count];
    let half = count / 2;

    for r in 0..half {
        let p = (r as f64 + 0.5) * inv_k;
        let t = if dim == 2 {
            (PI * (p - 0.5)).tan()
        } else if dim == 3 {
            let u = 2.0 * p - 1.0;
            u * (2.0 / (1.0 - u * u).max(1e-30)).sqrt()
        } else {
            let x = normal_icdf(p);
            let x2 = x * x;
            let g1 = x * (x2 + 1.0) / 4.0;
            let g2 = x * (x2 * (x2 * 5.0 + 16.0) + 3.0) / 96.0;
            let g3 = x * (x2 * (x2 * (x2 * 3.0 + 19.0) + 17.0) - 15.0) / 384.0;
            let g4 =
                x * (x2 * (x2 * (x2 * (x2 * 79.0 + 776.0) + 1482.0) - 1920.0) - 945.0) / 92160.0;
            let inv_nu = 1.0 / nu;
            x + inv_nu * (g1 + inv_nu * (g2 + inv_nu * (g3 + inv_nu * g4)))
        };
        let c = (t / (nu + t * t).sqrt()).clamp(-1.0 + 1e-15, 1.0 - 1e-15);
        let cf = c as f32;
        out[r] = cf;
        out[count - 1 - r] = -cf;
    }

    if let Ok(mut guard) = cache.lock() {
        guard.insert((count, dim), out.clone());
    }
    out
}

/// Deterministic even-stride subsampling indices capped at `max_count`.
pub fn even_indices_capped(total: usize, max_count: usize) -> Vec<usize> {
    if total == 0 || max_count == 0 {
        return Vec::new();
    }
    if total <= max_count {
        return (0..total).collect();
    }
    if max_count == 1 {
        return vec![0];
    }
    let last = total - 1;
    let denom = max_count - 1;
    (0..max_count).map(|i| (i * last) / denom).collect()
}

/// PolarReg directional marginal loss over capped-512 even-stride valid rows.
///
/// Sorts all `M * (M - 1) / 2` pairwise cosine similarities ascending and regresses them
/// against exact hypersphere inner-product quantiles `Q_{C_d}((r + 0.5) / K_pairs)`.
pub fn polarreg_dir_fwd_bwd(
    z: &[f32],
    n_samples: usize,
    dim: usize,
    valid_mask: Option<&[bool]>,
) -> (f32, Vec<f32>) {
    assert_eq!(
        z.len(),
        n_samples * dim,
        "polarreg_dir_fwd_bwd: z.len() {} != n_samples ({n_samples}) * dim ({dim})",
        z.len()
    );
    if let Some(mask) = valid_mask {
        assert_eq!(
            mask.len(),
            n_samples,
            "polarreg_dir_fwd_bwd: valid_mask.len() {} != n_samples ({n_samples})",
            mask.len()
        );
    }

    let valid_indices: Vec<usize> = match valid_mask {
        Some(mask) => mask
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| if v { Some(i) } else { None })
            .collect(),
        None => (0..n_samples).collect(),
    };
    let sub_pos = even_indices_capped(valid_indices.len(), POLAR_MAX_SAMPLES);
    let m = sub_pos.len();
    if m < 2 || dim < 2 {
        return (0.0, vec![0.0; z.len()]);
    }

    let mut z_u = vec![0.0f64; m * dim];
    let mut norms = vec![0.0f64; m];
    for (p, &vr) in sub_pos.iter().enumerate() {
        let orig_r = valid_indices[vr];
        let src_off = orig_r * dim;
        let dst_off = p * dim;
        let mut sq_sum = 0.0f64;
        for j in 0..dim {
            let v = z[src_off + j] as f64;
            sq_sum += v * v;
        }
        let norm = sq_sum.sqrt();
        norms[p] = norm;
        let inv_denom = 1.0 / norm.max(NORM_EPS);
        for j in 0..dim {
            z_u[dst_off + j] = (z[src_off + j] as f64) * inv_denom;
        }
    }

    let k_pairs = m * (m - 1) / 2;
    let mut pairs: Vec<(f32, u32, u16, u16)> = Vec::with_capacity(k_pairs);
    let mut pair_idx = 0u32;
    for p in 0..m {
        let zp = &z_u[p * dim..(p + 1) * dim];
        for q in (p + 1)..m {
            let zq = &z_u[q * dim..(q + 1) * dim];
            let mut dot = 0.0f64;
            for j in 0..dim {
                dot += zp[j] * zq[j];
            }
            pairs.push((dot as f32, pair_idx, p as u16, q as u16));
            pair_idx += 1;
        }
    }

    pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    let q_grid = sphere_dot_quantiles(k_pairs, dim);
    let inv_k = 1.0 / (k_pairs as f64);
    let mut loss_sum = 0.0f64;
    let mut d_zu = vec![0.0f64; m * dim];

    for (r, &(c_val, _, p_u16, q_u16)) in pairs.iter().enumerate() {
        let diff = (c_val as f64) - (q_grid[r] as f64);
        loss_sum += diff * diff;
        let dc = 2.0 * inv_k * diff;
        let p_off = (p_u16 as usize) * dim;
        let q_off = (q_u16 as usize) * dim;
        for j in 0..dim {
            let up = z_u[p_off + j];
            let uq = z_u[q_off + j];
            d_zu[p_off + j] += dc * uq;
            d_zu[q_off + j] += dc * up;
        }
    }

    let mut d_z = vec![0.0f32; z.len()];
    for (p, &vr) in sub_pos.iter().enumerate() {
        let orig_r = valid_indices[vr];
        let u_off = p * dim;
        let dst_off = orig_r * dim;
        let norm = norms[p];
        if norm > NORM_EPS {
            let mut dot_gz = 0.0f64;
            for j in 0..dim {
                dot_gz += d_zu[u_off + j] * z_u[u_off + j];
            }
            let inv_norm = 1.0 / norm;
            for j in 0..dim {
                d_z[dst_off + j] = ((d_zu[u_off + j] - dot_gz * z_u[u_off + j]) * inv_norm) as f32;
            }
        } else {
            let inv_eps = 1.0 / NORM_EPS;
            for j in 0..dim {
                d_z[dst_off + j] = (d_zu[u_off + j] * inv_eps) as f32;
            }
        }
    }

    ((loss_sum * inv_k) as f32, d_z)
}

/// PolarReg radial marginal loss over capped-512 even-stride valid rows.
///
/// Sorts the sampled norms ascending and regresses them against scaled chi_d / sqrt(d)
/// Wilson-Hilferty quantiles `Q~_{chi_d}((k + 0.5) / M)`.
pub fn polarreg_radial_fwd_bwd(
    norms: &[f32],
    n_samples: usize,
    dim: usize,
    valid_mask: Option<&[bool]>,
) -> (f32, Vec<f32>) {
    assert_eq!(
        norms.len(),
        n_samples,
        "polarreg_radial_fwd_bwd: norms.len() {} != n_samples ({n_samples})",
        norms.len()
    );
    if let Some(mask) = valid_mask {
        assert_eq!(
            mask.len(),
            n_samples,
            "polarreg_radial_fwd_bwd: valid_mask.len() {} != n_samples ({n_samples})",
            mask.len()
        );
    }

    let valid_indices: Vec<usize> = match valid_mask {
        Some(mask) => mask
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| if v { Some(i) } else { None })
            .collect(),
        None => (0..n_samples).collect(),
    };
    let sub_pos = even_indices_capped(valid_indices.len(), POLAR_MAX_SAMPLES);
    let m = sub_pos.len();
    if m < 2 || dim == 0 {
        return (0.0, vec![0.0; norms.len()]);
    }

    let mut items: Vec<(f32, usize, usize)> = Vec::with_capacity(m);
    for (idx, &vr) in sub_pos.iter().enumerate() {
        let orig_r = valid_indices[vr];
        items.push((norms[orig_r], orig_r, idx));
    }
    items.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.2.cmp(&b.2)));

    let q_grid = chi_norm_quantiles(m, dim);
    let inv_m = 1.0 / (m as f64);
    let mut loss_sum = 0.0f64;
    let mut d_norms = vec![0.0f32; norms.len()];
    for (k, &(val, orig_r, _)) in items.iter().enumerate() {
        let diff = (val as f64) - (q_grid[k] as f64);
        loss_sum += diff * diff;
        d_norms[orig_r] = (2.0 * inv_m * diff) as f32;
    }

    ((loss_sum * inv_m) as f32, d_norms)
}

/// Standalone combined PolarReg (directional + `radial_weight * radial`) on unnormalized `[N, D]`.
pub fn polarreg_fwd_bwd(
    x: &[f32],
    n_samples: usize,
    dim: usize,
    valid_mask: Option<&[bool]>,
    radial_weight: f32,
) -> (f32, Vec<f32>) {
    assert_eq!(
        x.len(),
        n_samples * dim,
        "polarreg_fwd_bwd: x.len() {} != n_samples ({n_samples}) * dim ({dim})",
        x.len()
    );
    if let Some(mask) = valid_mask {
        assert_eq!(
            mask.len(),
            n_samples,
            "polarreg_fwd_bwd: valid_mask.len() {} != n_samples ({n_samples})",
            mask.len()
        );
    }

    let nv = match valid_mask {
        Some(mask) => mask.iter().filter(|&&v| v).count(),
        None => n_samples,
    };
    if nv < 2 || dim == 0 {
        return (0.0, vec![0.0; x.len()]);
    }

    let (dir_loss, mut d_x) = polarreg_dir_fwd_bwd(x, n_samples, dim, valid_mask);
    if radial_weight == 0.0 {
        return (dir_loss, d_x);
    }

    let mut norms = vec![0.0f32; n_samples];
    for (r, norm_slot) in norms.iter_mut().enumerate() {
        let off = r * dim;
        let mut sq_sum = 0.0f64;
        for j in 0..dim {
            let v = x[off + j] as f64;
            sq_sum += v * v;
        }
        *norm_slot = sq_sum.sqrt() as f32;
    }

    let (rad_loss, d_norms) = polarreg_radial_fwd_bwd(&norms, n_samples, dim, valid_mask);
    let rw = radial_weight as f64;
    for (r, (&dr, &r_norm)) in d_norms.iter().zip(norms.iter()).enumerate() {
        if dr != 0.0 && r_norm > 0.0 {
            let scale = rw * (dr as f64) / (r_norm as f64);
            let off = r * dim;
            for j in 0..dim {
                d_x[off + j] += ((x[off + j] as f64) * scale) as f32;
            }
        }
    }

    ((dir_loss as f64 + rw * (rad_loss as f64)) as f32, d_x)
}
