//! CPU ray picking using the per-mesh BVHs stored in the .cvscene.

use cvformat::{xform_aabb, Scene};
use glam::{Affine3A, Mat3, Vec3};
use rayon::prelude::*;

fn ray_box(ro: Vec3, ird: Vec3, mn: Vec3, mx: Vec3, tmax: f32) -> Option<f32> {
    let t0 = (mn - ro) * ird;
    let t1 = (mx - ro) * ird;
    let tn = t0.min(t1).max_element().max(0.0);
    let tf = t0.max(t1).min_element().min(tmax);
    (tn <= tf).then_some(tn)
}

fn affine(m: &[f32; 12]) -> Affine3A {
    Affine3A::from_mat3_translation(
        Mat3::from_cols(Vec3::new(m[0], m[4], m[8]), Vec3::new(m[1], m[5], m[9]), Vec3::new(m[2], m[6], m[10])),
        Vec3::new(m[3], m[7], m[11]),
    )
}

/// Returns (instance index, distance) of the closest hit.
pub fn pick(scene: &Scene, ro: Vec3, rd: Vec3) -> Option<(u32, f32)> {
    let ird = rd.recip();
    let mut cands: Vec<(f32, u32)> = scene
        .instances
        .par_iter()
        .enumerate()
        .filter_map(|(i, inst)| {
            let m = &scene.meta.meshes[inst.mesh as usize];
            let (lo, hi) = xform_aabb(&inst.xform, m.aabb_min, m.aabb_max);
            ray_box(ro, ird, lo.into(), hi.into(), f32::MAX).map(|t| (t, i as u32))
        })
        .collect();
    cands.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut best: Option<(u32, f32)> = None;
    for (tn, i) in cands {
        if best.map(|b| tn > b.1).unwrap_or(false) {
            break;
        }
        let inst = &scene.instances[i as usize];
        let aff = affine(&inst.xform);
        if aff.matrix3.determinant().abs() < 1e-30 {
            continue;
        }
        let inv = aff.inverse();
        let oro = inv.transform_point3(ro);
        let ord = inv.transform_vector3(rd);
        let oird = ord.recip();
        let mesh = &scene.meta.meshes[inst.mesh as usize];
        let mut tmax = best.map(|b| b.1).unwrap_or(f32::MAX);
        let mut hit = false;
        let mut stack = vec![mesh.bvh_root];
        while let Some(n) = stack.pop() {
            let node = &scene.bvh_nodes[n as usize];
            if ray_box(oro, oird, node.min.into(), node.max.into(), tmax).is_none() {
                continue;
            }
            if node.count > 0 {
                for t in node.left_first..node.left_first + node.count {
                    let tr = &scene.tris[t as usize];
                    let p0 = Vec3::from(scene.vertices[tr.v[0] as usize].pos);
                    let e1 = Vec3::from(scene.vertices[tr.v[1] as usize].pos) - p0;
                    let e2 = Vec3::from(scene.vertices[tr.v[2] as usize].pos) - p0;
                    let pv = ord.cross(e2);
                    let det = e1.dot(pv);
                    if det.abs() < 1e-20 {
                        continue;
                    }
                    let inv_det = 1.0 / det;
                    let tv = oro - p0;
                    let u = tv.dot(pv) * inv_det;
                    if !(0.0..=1.0).contains(&u) {
                        continue;
                    }
                    let qv = tv.cross(e1);
                    let v = ord.dot(qv) * inv_det;
                    if v < 0.0 || u + v > 1.0 {
                        continue;
                    }
                    let tt = e2.dot(qv) * inv_det;
                    if tt > 0.0 && tt < tmax {
                        tmax = tt;
                        hit = true;
                    }
                }
            } else {
                stack.push(node.left_first);
                stack.push(node.left_first + 1);
            }
        }
        if hit {
            best = Some((i, tmax));
        }
    }
    best
}
