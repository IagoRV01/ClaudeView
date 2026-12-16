//! Parallel binned-SAH BVH builder (used for mesh BLAS at conversion time and the
//! instance TLAS at render time). Output nodes are laid out so that the two
//! children of an interior node are adjacent (`left_first`, `left_first + 1`).

use crate::BvhNode;

const BINS: usize = 16;
const PAR_THRESHOLD: usize = 8192;

#[derive(Clone, Copy)]
struct Aabb {
    min: [f32; 3],
    max: [f32; 3],
}

impl Aabb {
    const EMPTY: Aabb = Aabb { min: [f32::MAX; 3], max: [f32::MIN; 3] };
    #[inline]
    fn grow(&mut self, mn: &[f32; 3], mx: &[f32; 3]) {
        for k in 0..3 {
            self.min[k] = self.min[k].min(mn[k]);
            self.max[k] = self.max[k].max(mx[k]);
        }
    }
    #[inline]
    fn grow_p(&mut self, p: &[f32; 3]) {
        self.grow(p, p)
    }
    #[inline]
    fn area(&self) -> f32 {
        let d = [self.max[0] - self.min[0], self.max[1] - self.min[1], self.max[2] - self.min[2]];
        if d[0] < 0.0 {
            return 0.0;
        }
        2.0 * (d[0] * d[1] + d[1] * d[2] + d[2] * d[0])
    }
}

pub struct Prims<'a> {
    pub min: &'a [[f32; 3]],
    pub max: &'a [[f32; 3]],
    pub centroid: &'a [[f32; 3]],
}

/// Builds a BVH. Returns `(nodes, order)` where leaves index into `order`,
/// which maps to the original primitive indices.
pub fn build(prims: &Prims, max_leaf: usize) -> (Vec<BvhNode>, Vec<u32>) {
    let n = prims.min.len();
    let mut order: Vec<u32> = (0..n as u32).collect();
    if n == 0 {
        return (vec![BvhNode::default()], order);
    }
    let nodes = build_rec(prims, &mut order, 0, max_leaf.max(1));
    (nodes, order)
}

fn leaf(b: &Aabb, first: usize, count: usize) -> BvhNode {
    BvhNode { min: b.min, left_first: first as u32, max: b.max, count: count as u32 }
}

fn build_rec(p: &Prims, idx: &mut [u32], base: usize, max_leaf: usize) -> Vec<BvhNode> {
    let n = idx.len();
    let mut bounds = Aabb::EMPTY;
    let mut cb = Aabb::EMPTY;
    for &i in idx.iter() {
        let i = i as usize;
        bounds.grow(&p.min[i], &p.max[i]);
        cb.grow_p(&p.centroid[i]);
    }
    if n <= 1 {
        return vec![leaf(&bounds, base, n)];
    }

    // Binned SAH over the three axes.
    let mut best = (f32::MAX, 0usize, 0usize); // cost, axis, split bin
    for axis in 0..3 {
        let lo = cb.min[axis];
        let ext = cb.max[axis] - lo;
        if !(ext > 1e-12) {
            continue;
        }
        let scale = BINS as f32 / ext;
        let mut bin_b = [Aabb::EMPTY; BINS];
        let mut bin_n = [0usize; BINS];
        for &i in idx.iter() {
            let i = i as usize;
            let b = (((p.centroid[i][axis] - lo) * scale) as usize).min(BINS - 1);
            bin_n[b] += 1;
            bin_b[b].grow(&p.min[i], &p.max[i]);
        }
        let mut left_area = [0.0f32; BINS - 1];
        let mut left_n = [0usize; BINS - 1];
        let mut acc = Aabb::EMPTY;
        let mut cnt = 0;
        for k in 0..BINS - 1 {
            if bin_n[k] > 0 {
                acc.grow(&bin_b[k].min, &bin_b[k].max);
            }
            cnt += bin_n[k];
            left_area[k] = acc.area();
            left_n[k] = cnt;
        }
        let mut acc = Aabb::EMPTY;
        let mut cnt = 0;
        for k in (1..BINS).rev() {
            if bin_n[k] > 0 {
                acc.grow(&bin_b[k].min, &bin_b[k].max);
            }
            cnt += bin_n[k];
            let ln = left_n[k - 1];
            if ln == 0 || cnt == 0 {
                continue;
            }
            let cost = left_area[k - 1] * ln as f32 + acc.area() * cnt as f32;
            if cost < best.0 {
                best = (cost, axis, k);
            }
        }
    }

    let parent_area = bounds.area().max(1e-30);
    let split_cost = 1.0 + best.0 / parent_area;
    if n <= max_leaf && (best.0 == f32::MAX || split_cost >= n as f32) {
        return vec![leaf(&bounds, base, n)];
    }

    let mid = if best.0 == f32::MAX {
        // All centroids coincide: split in the middle of the list.
        n / 2
    } else {
        let (axis, k) = (best.1, best.2);
        let lo = cb.min[axis];
        let scale = BINS as f32 / (cb.max[axis] - lo);
        let mut l = 0;
        for j in 0..n {
            let i = idx[j] as usize;
            let b = (((p.centroid[i][axis] - lo) * scale) as usize).min(BINS - 1);
            if b < k {
                idx.swap(l, j);
                l += 1;
            }
        }
        if l == 0 || l == n {
            n / 2
        } else {
            l
        }
    };

    let (li, ri) = idx.split_at_mut(mid);
    let (ln, rn) = if n > PAR_THRESHOLD {
        rayon::join(|| build_rec(p, li, base, max_leaf), || build_rec(p, ri, base + mid, max_leaf))
    } else {
        (build_rec(p, li, base, max_leaf), build_rec(p, ri, base + mid, max_leaf))
    };

    // Merge: [root, L0, R0, L1.., R1..]
    let lnl = ln.len();
    let mut out = Vec::with_capacity(1 + lnl + rn.len());
    out.push(BvhNode { min: bounds.min, left_first: 1, max: bounds.max, count: 0 });
    let remap_l = |k: u32| if k == 0 { 1 } else { k + 2 };
    let remap_r = |k: u32| if k == 0 { 2 } else { k + lnl as u32 + 1 };
    let fix = |mut node: BvhNode, f: &dyn Fn(u32) -> u32| {
        if node.count == 0 {
            node.left_first = f(node.left_first);
        }
        node
    };
    out.push(fix(ln[0], &remap_l));
    out.push(fix(rn[0], &remap_r));
    out.extend(ln[1..].iter().map(|&nd| fix(nd, &remap_l)));
    out.extend(rn[1..].iter().map(|&nd| fix(nd, &remap_r)));
    out
}

/// Convenience: build over triangles given vertex positions and index triplets.
pub fn build_triangles(positions: &[[f32; 3]], tris: &[[u32; 3]], max_leaf: usize) -> (Vec<BvhNode>, Vec<u32>) {
    let n = tris.len();
    let mut mn = Vec::with_capacity(n);
    let mut mx = Vec::with_capacity(n);
    let mut c = Vec::with_capacity(n);
    for t in tris {
        let a = positions[t[0] as usize];
        let b = positions[t[1] as usize];
        let d = positions[t[2] as usize];
        let lo = [a[0].min(b[0]).min(d[0]), a[1].min(b[1]).min(d[1]), a[2].min(b[2]).min(d[2])];
        let hi = [a[0].max(b[0]).max(d[0]), a[1].max(b[1]).max(d[1]), a[2].max(b[2]).max(d[2])];
        mn.push(lo);
        mx.push(hi);
        c.push([(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5]);
    }
    build(&Prims { min: &mn, max: &mx, centroid: &c }, max_leaf)
}
