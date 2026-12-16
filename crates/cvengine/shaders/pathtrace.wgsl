// ClaudeView Vulkan compute path tracer.
// Keep in sync with cuda/pathtrace.cu (same algorithm, same RNG => same image).

struct Vertex { px: f32, py: f32, pz: f32, n: u32, u: f32, v: f32 };
struct Tri { v0: u32, v1: u32, v2: u32, mat: u32 };
struct Node { mn: vec3<f32>, lf: u32, mx: vec3<f32>, cnt: u32 };
struct Inst { x0: vec4<f32>, x1: vec4<f32>, x2: vec4<f32>, i0: vec4<f32>, i1: vec4<f32>, i2: vec4<f32>, blas: u32, flags: u32, p0: u32, p1: u32 };
struct Mat { base: vec4<f32>, emis: vec4<f32>, p: vec4<f32>, t: vec4<i32> };
struct Tex { off: u32, w: u32, h: u32, fmt: u32 };
struct Light { pos: vec4<f32>, dir: vec4<f32>, col: vec4<f32>, u: vec4<f32>, v: vec4<f32>, prm: vec4<f32> };
struct Params {
    cam_pos: vec4<f32>,
    cam_fwd: vec4<f32>,    // w = tan(fov_y / 2)
    cam_right: vec4<f32>,  // w = aspect
    cam_up: vec4<f32>,     // w = ortho half height (0 = perspective)
    world: vec4<f32>,      // rgb, w = indirect clamp
    size: vec4<u32>,       // width, height, max_bounces, local light count (light tree)
    misc: vec4<u32>,       // env texture (0xffffffff none), instance count, sun light index (or none), 0
    env: vec4<f32>,        // strength, rotation z
};
struct Push { tile: vec4<u32>, smp: vec4<u32> };

@group(0) @binding(0) var<uniform> P: Params;
@group(0) @binding(1) var<storage, read> verts: array<Vertex>;
@group(0) @binding(2) var<storage, read> tris: array<Tri>;
@group(0) @binding(3) var<storage, read> blas: array<Node>;
@group(0) @binding(4) var<storage, read> tlas: array<Node>;
@group(0) @binding(5) var<storage, read> tlas_prims: array<u32>;
@group(0) @binding(6) var<storage, read> insts: array<Inst>;
@group(0) @binding(7) var<storage, read> mats: array<Mat>;
@group(0) @binding(8) var<storage, read> texs: array<Tex>;
@group(0) @binding(9) var<storage, read> texels: array<u32>;
@group(0) @binding(10) var<storage, read> lights: array<Light>;
@group(0) @binding(11) var<storage, read_write> accum: array<vec4<f32>>;
@group(0) @binding(12) var<storage, read> lnodes: array<Node>;
@group(0) @binding(13) var<storage, read> lpower: array<f32>;
// Denoiser guides per pixel: [albedo.rgb, depth], [normal.xyz, 0] (summed over samples)
@group(0) @binding(14) var<storage, read_write> aux: array<vec4<f32>>;
var<immediate> pc: Push;

const PI: f32 = 3.14159265358979;
const INF: f32 = 1e30;
const NONE: u32 = 0xffffffffu;

var<private> rng: u32;
var<private> aov_alb: vec3<f32>;
var<private> aov_nrm: vec3<f32>;
var<private> aov_dep: f32;

fn hash(x0: u32) -> u32 {
    var x = x0;
    x = x ^ (x >> 16u);
    x = x * 0x7feb352du;
    x = x ^ (x >> 15u);
    x = x * 0x846ca68bu;
    x = x ^ (x >> 16u);
    return x;
}

fn rnd() -> f32 {
    rng = rng * 747796405u + 2891336453u;
    var w = ((rng >> ((rng >> 28u) + 4u)) ^ rng) * 277803737u;
    w = (w >> 22u) ^ w;
    return f32(w >> 8u) * (1.0 / 16777216.0);
}

fn vpos(i: u32) -> vec3<f32> {
    let v = verts[i];
    return vec3<f32>(v.px, v.py, v.pz);
}

fn vnrm(i: u32) -> vec3<f32> {
    let e = unpack2x16snorm(verts[i].n);
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    n.x = n.x + select(t, -t, n.x >= 0.0);
    n.y = n.y + select(t, -t, n.y >= 0.0);
    return normalize(n);
}

fn vuv(i: u32) -> vec2<f32> {
    let v = verts[i];
    return vec2<f32>(v.u, v.v);
}

fn srgb_to_linear(c: vec3<f32>) -> vec3<f32> {
    let lo = c / 12.92;
    let hi = pow((c + 0.055) / 1.055, vec3<f32>(2.4));
    return select(hi, lo, c <= vec3<f32>(0.04045));
}

fn texel(t: Tex, x: u32, y: u32) -> vec4<f32> {
    let i = y * t.w + x;
    if (t.fmt == 2u) {
        let a = unpack2x16float(texels[t.off + i * 2u]);
        let b = unpack2x16float(texels[t.off + i * 2u + 1u]);
        return vec4<f32>(a, b);
    }
    var c = unpack4x8unorm(texels[t.off + i]);
    if (t.fmt == 0u) {
        c = vec4<f32>(srgb_to_linear(c.rgb), c.a);
    }
    return c;
}

fn tex_sample(ti: i32, uv: vec2<f32>) -> vec4<f32> {
    let t = texs[u32(ti)];
    let sz = vec2<f32>(f32(t.w), f32(t.h));
    let f = fract(uv) * sz - 0.5;
    let fl = floor(f);
    let fr = f - fl;
    let w = i32(t.w);
    let h = i32(t.h);
    let x0 = u32(((i32(fl.x) % w) + w) % w);
    let y0 = u32(((i32(fl.y) % h) + h) % h);
    let x1 = (x0 + 1u) % t.w;
    let y1 = (y0 + 1u) % t.h;
    let a = mix(texel(t, x0, y0), texel(t, x1, y0), fr.x);
    let b = mix(texel(t, x0, y1), texel(t, x1, y1), fr.x);
    return mix(a, b, fr.y);
}

fn env_radiance(d: vec3<f32>) -> vec3<f32> {
    if (P.misc.x != NONE) {
        let c = cos(-P.env.y);
        let s = sin(-P.env.y);
        let r = vec3<f32>(c * d.x - s * d.y, s * d.x + c * d.y, d.z);
        let u = -atan2(r.y, r.x) / (2.0 * PI) + 0.5;
        let v = atan2(r.z, length(r.xy)) / PI + 0.5;
        return tex_sample(i32(P.misc.x), vec2<f32>(u, v)).rgb * P.env.x;
    }
    return P.world.rgb;
}

struct Hit { t: f32, inst: u32, tri: u32, b1: f32, b2: f32 };

fn box_t(ro: vec3<f32>, ird: vec3<f32>, mn: vec3<f32>, mx: vec3<f32>, tmax: f32) -> f32 {
    let t0 = (mn - ro) * ird;
    let t1 = (mx - ro) * ird;
    let tn = max(max(min(t0.x, t1.x), min(t0.y, t1.y)), max(min(t0.z, t1.z), 0.0));
    let tf = min(min(max(t0.x, t1.x), max(t0.y, t1.y)), min(max(t0.z, t1.z), tmax));
    return select(INF, tn, tn <= tf);
}

fn safe_inv(d: vec3<f32>) -> vec3<f32> {
    let e = 1e-20;
    return vec3<f32>(
        1.0 / select(d.x, select(-e, e, d.x >= 0.0), abs(d.x) < e),
        1.0 / select(d.y, select(-e, e, d.y >= 0.0), abs(d.y) < e),
        1.0 / select(d.z, select(-e, e, d.z >= 0.0), abs(d.z) < e));
}

// Returns true if the surface at this hit should be ignored (alpha cutout / transparency).
fn transparent_at(tr: Tri, b1: f32, b2: f32, shadow: bool) -> bool {
    let m = mats[tr.mat];
    if (shadow && m.p.z > 0.5) {
        return true; // glass lets light through for shadow rays
    }
    if (m.t.y == 0) {
        return false;
    }
    var a = m.base.a;
    if (m.t.x >= 0) {
        let uv = vuv(tr.v0) * (1.0 - b1 - b2) + vuv(tr.v1) * b1 + vuv(tr.v2) * b2;
        a = a * tex_sample(m.t.x, uv).a;
    }
    if (m.t.y == 1) {
        return a < 0.5;
    }
    return rnd() >= a;
}

fn trace(ro: vec3<f32>, rd: vec3<f32>, tmax: f32, shadow: bool) -> Hit {
    var h: Hit;
    h.t = tmax;
    h.inst = NONE;
    let ird = safe_inv(rd);
    var st: array<u32, 32>;
    var sp = 1u;
    st[0] = 0u;
    loop {
        if (sp == 0u) { break; }
        sp = sp - 1u;
        let node = tlas[st[sp]];
        if (box_t(ro, ird, node.mn, node.mx, h.t) >= h.t) { continue; }
        if (node.cnt > 0u) {
            for (var k = 0u; k < node.cnt; k = k + 1u) {
                let ii = tlas_prims[node.lf + k];
                let I = insts[ii];
                let oro = vec3<f32>(dot(I.i0.xyz, ro) + I.i0.w, dot(I.i1.xyz, ro) + I.i1.w, dot(I.i2.xyz, ro) + I.i2.w);
                let ord = vec3<f32>(dot(I.i0.xyz, rd), dot(I.i1.xyz, rd), dot(I.i2.xyz, rd));
                let oird = safe_inv(ord);
                var bst: array<u32, 48>;
                var bsp = 1u;
                bst[0] = I.blas;
                loop {
                    if (bsp == 0u) { break; }
                    bsp = bsp - 1u;
                    let bn = blas[bst[bsp]];
                    if (bn.cnt > 0u) {
                        for (var j = 0u; j < bn.cnt; j = j + 1u) {
                            let ti = bn.lf + j;
                            let tr = tris[ti];
                            let p0 = vpos(tr.v0);
                            let e1 = vpos(tr.v1) - p0;
                            let e2 = vpos(tr.v2) - p0;
                            let pv = cross(ord, e2);
                            let det = dot(e1, pv);
                            if (abs(det) < 1e-20) { continue; }
                            let inv = 1.0 / det;
                            let tv = oro - p0;
                            let u = dot(tv, pv) * inv;
                            if (u < 0.0 || u > 1.0) { continue; }
                            let qv = cross(tv, e1);
                            let v = dot(ord, qv) * inv;
                            if (v < 0.0 || u + v > 1.0) { continue; }
                            let t = dot(e2, qv) * inv;
                            if (t <= 0.0 || t >= h.t) { continue; }
                            if (transparent_at(tr, u, v, shadow)) { continue; }
                            h.t = t;
                            h.inst = ii;
                            h.tri = ti;
                            h.b1 = u;
                            h.b2 = v;
                            if (shadow) { return h; }
                        }
                    } else {
                        let c0 = blas[bn.lf];
                        let c1 = blas[bn.lf + 1u];
                        let d0 = box_t(oro, oird, c0.mn, c0.mx, h.t);
                        let d1 = box_t(oro, oird, c1.mn, c1.mx, h.t);
                        if (bsp + 2u > 48u) { continue; }
                        if (d0 < d1) {
                            if (d1 < h.t) { bst[bsp] = bn.lf + 1u; bsp = bsp + 1u; }
                            if (d0 < h.t) { bst[bsp] = bn.lf; bsp = bsp + 1u; }
                        } else {
                            if (d0 < h.t) { bst[bsp] = bn.lf; bsp = bsp + 1u; }
                            if (d1 < h.t) { bst[bsp] = bn.lf + 1u; bsp = bsp + 1u; }
                        }
                    }
                }
            }
        } else {
            if (sp + 2u > 32u) { continue; }
            let c0 = tlas[node.lf];
            let c1 = tlas[node.lf + 1u];
            let d0 = box_t(ro, ird, c0.mn, c0.mx, h.t);
            let d1 = box_t(ro, ird, c1.mn, c1.mx, h.t);
            if (d0 < d1) {
                if (d1 < h.t) { st[sp] = node.lf + 1u; sp = sp + 1u; }
                if (d0 < h.t) { st[sp] = node.lf; sp = sp + 1u; }
            } else {
                if (d0 < h.t) { st[sp] = node.lf; sp = sp + 1u; }
                if (d1 < h.t) { st[sp] = node.lf + 1u; sp = sp + 1u; }
            }
        }
    }
    return h;
}

fn onb(n: vec3<f32>) -> mat3x3<f32> {
    let s = select(-1.0, 1.0, n.z >= 0.0);
    let a = -1.0 / (s + n.z);
    let b = n.x * n.y * a;
    let t = vec3<f32>(1.0 + s * n.x * n.x * a, s * b, -s * n.x);
    let bt = vec3<f32>(b, s + n.y * n.y * a, -n.y);
    return mat3x3<f32>(t, bt, n);
}

fn lum(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

struct Surf { base: vec3<f32>, metal: f32, rough: f32 };

fn spec_prob(s: Surf, nv: f32) -> f32 {
    let f0 = mix(vec3<f32>(0.04), s.base, s.metal);
    let fs = f0 + (1.0 - f0) * pow(1.0 - nv, 5.0);
    let ws = lum(fs);
    let wd = lum(s.base) * (1.0 - s.metal);
    return clamp(ws / max(ws + wd, 1e-6), 0.1, 0.9);
}

// rgb = f * cos(theta_i), a = pdf
fn bsdf_eval(s: Surf, n: vec3<f32>, wo: vec3<f32>, wi: vec3<f32>) -> vec4<f32> {
    let nl = dot(n, wi);
    let nv = dot(n, wo);
    if (nl <= 0.0 || nv <= 0.0) {
        return vec4<f32>(0.0);
    }
    let h = normalize(wo + wi);
    let nh = max(dot(n, h), 0.0);
    let vh = max(dot(wo, h), 1e-6);
    let a = max(s.rough * s.rough, 0.002);
    let a2 = a * a;
    let dd = nh * nh * (a2 - 1.0) + 1.0;
    let D = a2 / (PI * dd * dd);
    let g1v = 2.0 * nv / (nv + sqrt(a2 + (1.0 - a2) * nv * nv));
    let g1l = 2.0 * nl / (nl + sqrt(a2 + (1.0 - a2) * nl * nl));
    let f0 = mix(vec3<f32>(0.04), s.base, s.metal);
    let F = f0 + (1.0 - f0) * pow(1.0 - vh, 5.0);
    let spec = D * g1v * g1l * F / (4.0 * nv * nl);
    let diff = s.base * (1.0 - s.metal) / PI;
    let ps = spec_prob(s, nv);
    let pdf = ps * D * nh / (4.0 * vh) + (1.0 - ps) * nl / PI;
    return vec4<f32>((diff + spec) * nl, pdf);
}

fn sample_dir(s: Surf, n: vec3<f32>, wo: vec3<f32>) -> vec3<f32> {
    let nv = max(dot(n, wo), 1e-4);
    let F = onb(n);
    let u1 = rnd();
    let u2 = rnd();
    if (rnd() < spec_prob(s, nv)) {
        let a = max(s.rough * s.rough, 0.002);
        let a2 = a * a;
        let phi = 2.0 * PI * u1;
        let ct = sqrt((1.0 - u2) / (1.0 + (a2 - 1.0) * u2));
        let stt = sqrt(max(1.0 - ct * ct, 0.0));
        let h = F * vec3<f32>(stt * cos(phi), stt * sin(phi), ct);
        return 2.0 * dot(wo, h) * h - wo;
    }
    let r = sqrt(u1);
    let phi = 2.0 * PI * u2;
    return F * vec3<f32>(r * cos(phi), r * sin(phi), sqrt(max(1.0 - u1, 0.0)));
}

fn sample_sphere() -> vec3<f32> {
    let z = 1.0 - 2.0 * rnd();
    let r = sqrt(max(1.0 - z * z, 0.0));
    let phi = 2.0 * PI * rnd();
    return vec3<f32>(r * cos(phi), r * sin(phi), z);
}

fn offset_pos(p: vec3<f32>, n: vec3<f32>) -> vec3<f32> {
    let m = max(max(abs(p.x), abs(p.y)), abs(p.z));
    return p + n * (1e-4 + m * 2e-6);
}

fn light_importance(i: u32, p: vec3<f32>) -> f32 {
    let nd = lnodes[i];
    let c = (nd.mn + nd.mx) * 0.5;
    let e = nd.mx - nd.mn;
    let d = p - c;
    return lpower[i] / max(dot(d, d), max(dot(e, e) * 0.25, 1e-6));
}

struct LPick { idx: u32, pdf: f32 };

// Stochastic light-tree descent (importance = power / distance^2).
fn pick_local_light(p: vec3<f32>) -> LPick {
    var n = 0u;
    var pdf = 1.0;
    for (var d = 0; d < 64; d = d + 1) {
        let nd = lnodes[n];
        if (nd.cnt > 0u) {
            return LPick(nd.lf, pdf);
        }
        let ia = light_importance(nd.lf, p);
        let ib = light_importance(nd.lf + 1u, p);
        var pa = 0.5;
        if (ia + ib > 0.0) { pa = ia / (ia + ib); }
        if (rnd() < pa) {
            n = nd.lf;
            pdf = pdf * pa;
        } else {
            n = nd.lf + 1u;
            pdf = pdf * (1.0 - pa);
        }
    }
    return LPick(NONE, 0.0);
}

fn direct_light(p: vec3<f32>, n: vec3<f32>, ng: vec3<f32>, wo: vec3<f32>, s: Surf) -> vec3<f32> {
    var r = vec3<f32>(0.0);
    if (P.misc.z != NONE) {
        r = r + eval_light(P.misc.z, p, n, ng, wo, s);
    }
    if (P.size.w > 0u) {
        let pk = pick_local_light(p);
        if (pk.idx != NONE && pk.pdf > 0.0) {
            r = r + eval_light(pk.idx, p, n, ng, wo, s) / pk.pdf;
        }
    }
    return r;
}

fn eval_light(li: u32, p: vec3<f32>, n: vec3<f32>, ng: vec3<f32>, wo: vec3<f32>, s: Surf) -> vec3<f32> {
    let L = lights[li];
    let kind = u32(L.pos.w);
    var wi: vec3<f32>;
    var dist: f32;
    var radiance: vec3<f32>;
    if (kind == 1u) {
        // Sun: sample a cone of half-angle radius/2 around -dir.
        let F = onb(-L.dir.xyz);
        let ca = cos(L.dir.w * 0.5);
        let z = mix(1.0, ca, rnd());
        let r = sqrt(max(1.0 - z * z, 0.0));
        let phi = 2.0 * PI * rnd();
        wi = normalize(F * vec3<f32>(r * cos(phi), r * sin(phi), z));
        dist = INF;
        radiance = L.col.rgb;
    } else if (kind == 3u) {
        let q = L.pos.xyz + L.u.xyz * (2.0 * rnd() - 1.0) + L.v.xyz * (2.0 * rnd() - 1.0);
        let d = q - p;
        let d2 = dot(d, d);
        dist = sqrt(d2);
        wi = d / dist;
        let cl = dot(L.dir.xyz, -wi);
        if (cl <= 0.0) { return vec3<f32>(0.0); }
        radiance = L.col.rgb * cl * L.prm.x / max(d2, 1e-8);
    } else {
        let q = L.pos.xyz + sample_sphere() * L.dir.w;
        let d = q - p;
        let d2 = dot(d, d);
        dist = sqrt(d2);
        wi = d / dist;
        radiance = L.col.rgb / max(d2, 1e-8);
        if (kind == 2u) {
            let ca = dot(L.dir.xyz, -wi);
            radiance = radiance * smoothstep(0.0, 1.0, (ca - L.u.w) / L.v.w);
        }
    }
    if (dot(wi, ng) <= 0.0) { return vec3<f32>(0.0); }
    let f = bsdf_eval(s, n, wo, wi);
    if (f.a <= 0.0 || lum(radiance) <= 0.0) { return vec3<f32>(0.0); }
    let sh = trace(offset_pos(p, ng), wi, dist * 0.999, true);
    if (sh.inst != NONE) { return vec3<f32>(0.0); }
    return f.rgb * radiance;
}

fn radiance(ro0: vec3<f32>, rd0: vec3<f32>) -> vec3<f32> {
    var ro = ro0;
    var rd = rd0;
    var thr = vec3<f32>(1.0);
    var acc = vec3<f32>(0.0);
    aov_alb = vec3<f32>(1.0);
    aov_nrm = vec3<f32>(0.0);
    aov_dep = 0.0;
    let clampv = P.world.w;
    for (var bounce = 0u; bounce <= P.size.z; bounce = bounce + 1u) {
        let h = trace(ro, rd, INF, false);
        if (h.inst == NONE) {
            var e = thr * env_radiance(rd);
            if (bounce > 0u && lum(e) > clampv) { e = e * (clampv / lum(e)); }
            acc = acc + e;
            break;
        }
        let I = insts[h.inst];
        let tr = tris[h.tri];
        let b0 = 1.0 - h.b1 - h.b2;
        let p = ro + rd * h.t;
        let p0 = vpos(tr.v0);
        let on = cross(vpos(tr.v1) - p0, vpos(tr.v2) - p0);
        var ng = normalize(on.x * I.i0.xyz + on.y * I.i1.xyz + on.z * I.i2.xyz);
        let sn = vnrm(tr.v0) * b0 + vnrm(tr.v1) * h.b1 + vnrm(tr.v2) * h.b2;
        var n = normalize(sn.x * I.i0.xyz + sn.y * I.i1.xyz + sn.z * I.i2.xyz);
        let m = mats[tr.mat];
        var base = m.base.rgb;
        if (m.t.x >= 0) {
            let uv = vuv(tr.v0) * b0 + vuv(tr.v1) * h.b1 + vuv(tr.v2) * h.b2;
            base = base * tex_sample(m.t.x, uv).rgb;
        }
        if (dot(ng, rd) > 0.0) { ng = -ng; }
        if (dot(n, ng) < 0.0) { n = n - 2.0 * dot(n, ng) * ng; }
        let wo = -rd;
        if (dot(n, wo) <= 0.0) { n = ng; }
        if (bounce == 0u) {
            aov_alb = base;
            aov_nrm = n;
            aov_dep = h.t;
        }

        var em = thr * m.emis.rgb;
        if (bounce > 0u && lum(em) > clampv) { em = em * (clampv / lum(em)); }
        acc = acc + em;
        if (bounce == P.size.z) { break; }

        // Thin glass: Fresnel reflect or pass straight through.
        if (m.p.z > 0.5) {
            let r0 = pow((1.0 - m.p.w) / (1.0 + m.p.w), 2.0);
            let fr = r0 + (1.0 - r0) * pow(1.0 - abs(dot(n, wo)), 5.0);
            if (rnd() < fr) {
                rd = reflect(rd, n);
                ro = offset_pos(p, ng);
            } else {
                thr = thr * mix(vec3<f32>(1.0), base, 0.5);
                ro = offset_pos(p, -ng);
            }
            continue;
        }

        let s = Surf(base, m.p.x, m.p.y);
        if (P.size.w > 0u || P.misc.z != NONE) {
            var d = thr * direct_light(p, n, ng, wo, s);
            if (bounce > 0u && lum(d) > clampv) { d = d * (clampv / lum(d)); }
            acc = acc + d;
        }
        let wi = sample_dir(s, n, wo);
        if (dot(wi, ng) <= 0.0) { break; }
        let f = bsdf_eval(s, n, wo, wi);
        if (f.a <= 1e-8) { break; }
        thr = thr * f.rgb / f.a;
        ro = offset_pos(p, ng);
        rd = wi;
        if (bounce >= 3u) {
            let q = clamp(max(max(thr.x, thr.y), thr.z), 0.05, 0.95);
            if (rnd() > q) { break; }
            thr = thr / q;
        }
    }
    return acc;
}

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let lx = gid.x;
    let ly = gid.y;
    if (lx >= pc.tile.z || ly >= pc.tile.w) { return; }
    let x = pc.tile.x + lx;
    let y = pc.tile.y + ly;
    let W = P.size.x;
    let H = P.size.y;
    if (x >= W || y >= H) { return; }
    var sum = vec3<f32>(0.0);
    var salb = vec3<f32>(0.0);
    var snrm = vec3<f32>(0.0);
    var sdep = 0.0;
    var sl2 = 0.0;
    for (var s = 0u; s < pc.smp.y; s = s + 1u) {
        let si = pc.smp.x + s;
        rng = hash(hash(y * W + x) ^ hash(si * 0x9e3779b9u + 1u));
        let jx = rnd();
        let jy = rnd();
        let ndc = vec2<f32>((f32(x) + jx) / f32(W) * 2.0 - 1.0, 1.0 - (f32(y) + jy) / f32(H) * 2.0);
        var ro: vec3<f32>;
        var rd: vec3<f32>;
        if (P.cam_up.w > 0.0) {
            ro = P.cam_pos.xyz + P.cam_right.xyz * (ndc.x * P.cam_up.w * P.cam_right.w) + P.cam_up.xyz * (ndc.y * P.cam_up.w);
            rd = P.cam_fwd.xyz;
        } else {
            ro = P.cam_pos.xyz;
            rd = normalize(P.cam_fwd.xyz + P.cam_right.xyz * (ndc.x * P.cam_fwd.w * P.cam_right.w) + P.cam_up.xyz * (ndc.y * P.cam_fwd.w));
        }
        let c = radiance(ro, rd);
        if (c.x == c.x && c.y == c.y && c.z == c.z) {
            sum = sum + c;
            let l = lum(c);
            sl2 = sl2 + l * l;
        }
        salb = salb + aov_alb;
        snrm = snrm + aov_nrm;
        sdep = sdep + aov_dep;
    }
    let idx = ly * pc.tile.z + lx;
    accum[idx] = accum[idx] + vec4<f32>(sum, f32(pc.smp.y));
    aux[idx * 2u] = aux[idx * 2u] + vec4<f32>(salb, sdep);
    aux[idx * 2u + 1u] = aux[idx * 2u + 1u] + vec4<f32>(snrm, sl2);
}
