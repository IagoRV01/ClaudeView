//! Edge-avoiding à-trous wavelet denoiser (SVGF-style, spatial only), guided by the
//! first-hit albedo / normal / depth that the path tracers accumulate per pixel.
//!
//! The radiance is divided by the albedo ("demodulated") so that texture detail is
//! not blurred, filtered in 5 passes with growing step (1, 2, 4, 8, 16) whose weights
//! stop at geometric edges (normal/depth) and at luminance edges relative to the
//! per-pixel noise estimate (sample variance), and then multiplied back by the albedo.

use glam::Vec3;
use rayon::prelude::*;

const KERNEL: [f32; 5] = [1.0 / 16.0, 1.0 / 4.0, 3.0 / 8.0, 1.0 / 4.0, 1.0 / 16.0];

#[inline]
fn lum(c: Vec3) -> f32 {
    c.dot(Vec3::new(0.2126, 0.7152, 0.0722))
}

/// `px`: rgb sum + sample count per pixel. `aux`: 2 per pixel, [albedo sum, depth sum], [normal sum, 0].
/// Returns a film (rgb, count = 1) ready for `tonemap`.
pub fn denoise(w: usize, h: usize, px: &[[f32; 4]], aux: &[[f32; 4]]) -> Vec<[f32; 4]> {
    let n = w * h;
    if n == 0 || px.len() < n || aux.len() < 2 * n {
        return px.to_vec();
    }
    // G-buffer + demodulated irradiance.
    let mut alb = vec![Vec3::ONE; n];
    let mut nrm = vec![Vec3::ZERO; n];
    let mut dep = vec![0.0f32; n];
    let mut irr = vec![Vec3::ZERO; n];
    alb.par_iter_mut()
        .zip(nrm.par_iter_mut())
        .zip(dep.par_iter_mut())
        .zip(irr.par_iter_mut())
        .enumerate()
        .for_each(|(i, (((a, nn), d), r))| {
            let c = px[i][3];
            if c <= 0.0 {
                return;
            }
            let inv = 1.0 / c;
            let col = Vec3::new(px[i][0], px[i][1], px[i][2]) * inv;
            let al = Vec3::new(aux[2 * i][0], aux[2 * i][1], aux[2 * i][2]) * inv;
            *d = aux[2 * i][3] * inv;
            let nv = Vec3::new(aux[2 * i + 1][0], aux[2 * i + 1][1], aux[2 * i + 1][2]) * inv;
            *nn = if nv.length() > 0.2 { nv.normalize() } else { Vec3::ZERO };
            *a = al.max(Vec3::splat(0.03));
            *r = col / *a;
        });

    // Per-pixel variance of the mean (from the accumulated luminance^2), in
    // demodulated units, then a 3x3 blur for stability (as in SVGF).
    let raw_var: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let c = px[i][3];
            if c <= 0.0 {
                return 0.0;
            }
            let m = lum(Vec3::new(px[i][0], px[i][1], px[i][2])) / c;
            let m2 = aux[2 * i + 1][3] / c;
            let v = (m2 - m * m).max(0.0) / c;
            v / lum(alb[i]).max(0.03).powi(2)
        })
        .collect();
    let mut var: Vec<f32> = (0..n)
        .into_par_iter()
        .map(|i| {
            let (x, y) = ((i % w) as i64, (i / w) as i64);
            let (mut s, mut k) = (0.0f32, 0.0f32);
            for dy in -1..=1i64 {
                for dx in -1..=1i64 {
                    let (qx, qy) = (x + dx, y + dy);
                    if qx < 0 || qy < 0 || qx >= w as i64 || qy >= h as i64 {
                        continue;
                    }
                    let g = if dx == 0 && dy == 0 { 0.25 } else if dx == 0 || dy == 0 { 0.125 } else { 0.0625 };
                    s += g * raw_var[qy as usize * w + qx as usize];
                    k += g;
                }
            }
            s / k
        })
        .collect();

    for it in 0..5 {
        let step = 1i64 << it;
        let (nirr, nvar): (Vec<Vec3>, Vec<f32>) = (0..n)
            .into_par_iter()
            .map(|i| {
                let (x, y) = ((i % w) as i64, (i / w) as i64);
                let (np, dp, cp) = (nrm[i], dep[i], irr[i]);
                if np == Vec3::ZERO {
                    return (cp, var[i]); // background/sky: already noise-free
                }
                let lp = lum(cp);
                let sigma_l = 4.0 * var[i].sqrt() + 1e-4;
                let (mut sw, mut sc, mut sv) = (0.0f32, Vec3::ZERO, 0.0f32);
                for (ky, wy) in KERNEL.iter().enumerate() {
                    let qy = y + (ky as i64 - 2) * step;
                    if qy < 0 || qy >= h as i64 {
                        continue;
                    }
                    for (kx, wx) in KERNEL.iter().enumerate() {
                        let qx = x + (kx as i64 - 2) * step;
                        if qx < 0 || qx >= w as i64 {
                            continue;
                        }
                        let q = qy as usize * w + qx as usize;
                        let nq = nrm[q];
                        let wn = if nq == Vec3::ZERO { 0.0 } else { np.dot(nq).max(0.0).powi(64) };
                        if wn <= 1e-4 {
                            continue;
                        }
                        let wd = (-(dp - dep[q]).abs() / (0.015 * dp.max(dep[q]) * step as f32 + 1e-3)).exp();
                        let wl = (-(lp - lum(irr[q])).abs() / sigma_l).exp();
                        let wgt = wx * wy * wn * wd * wl;
                        sw += wgt;
                        sc += irr[q] * wgt;
                        sv += wgt * wgt * var[q];
                    }
                }
                if sw > 1e-8 {
                    (sc / sw, sv / (sw * sw))
                } else {
                    (cp, var[i])
                }
            })
            .unzip();
        irr = nirr;
        var = nvar;
    }

    (0..n)
        .into_par_iter()
        .map(|i| {
            if px[i][3] <= 0.0 {
                return [0.0; 4];
            }
            let c = irr[i] * alb[i];
            [c.x, c.y, c.z, 1.0]
        })
        .collect()
}
