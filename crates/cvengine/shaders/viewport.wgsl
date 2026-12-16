// ClaudeView viewport shaders (compiled to SPIR-V by naga at build time).
enable wgpu_binding_array;

struct Globals {
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
    cam_pos: vec4<f32>,      // xyz, w = 1 if ortho
    light_dir: vec4<f32>,    // xyz = direction towards the key light, w = has scene sun
    params: vec4<u32>,       // x = shading (0 solid, 1 material, 2 wire), y = selected instance, z = flags (1 textures in solid)
    viewport: vec4<f32>,     // x, y, w, h (pixels)
    world: vec4<f32>,        // world/background color
};

struct Xform { r0: vec4<f32>, r1: vec4<f32>, r2: vec4<f32> };
struct VMat { base: vec4<f32>, emis: vec4<f32>, p: vec4<f32>, t: vec4<i32> };

@group(0) @binding(0) var<uniform> g: Globals;
@group(0) @binding(1) var<storage, read> items: array<vec2<u32>>;
@group(0) @binding(2) var<storage, read> xforms: array<Xform>;
@group(0) @binding(3) var<storage, read> mats: array<VMat>;
@group(0) @binding(4) var samp: sampler;
@group(0) @binding(5) var texs: binding_array<texture_2d<f32>>;

struct VIn {
    @location(0) pos: vec3<f32>,
    @location(1) nrm: vec2<f32>,
    @location(2) uv: vec2<f32>,
    @builtin(instance_index) ii: u32,
};

struct VOut {
    @builtin(position) clip: vec4<f32>,
    @location(0) wpos: vec3<f32>,
    @location(1) n: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) @interpolate(flat) mat: u32,
    @location(4) @interpolate(flat) inst: u32,
};

fn oct_decode(e: vec2<f32>) -> vec3<f32> {
    var n = vec3<f32>(e.x, e.y, 1.0 - abs(e.x) - abs(e.y));
    let t = max(-n.z, 0.0);
    n.x = n.x + select(t, -t, n.x >= 0.0);
    n.y = n.y + select(t, -t, n.y >= 0.0);
    return normalize(n);
}

@vertex
fn vs_mesh(v: VIn) -> VOut {
    let item = items[v.ii];
    let x = xforms[item.x];
    let p = vec4<f32>(v.pos, 1.0);
    let w = vec3<f32>(dot(x.r0, p), dot(x.r1, p), dot(x.r2, p));
    let n0 = oct_decode(v.nrm);
    let n = vec3<f32>(dot(x.r0.xyz, n0), dot(x.r1.xyz, n0), dot(x.r2.xyz, n0));
    var o: VOut;
    o.clip = g.view_proj * vec4<f32>(w, 1.0);
    o.wpos = w;
    o.n = n;
    o.uv = v.uv;
    o.mat = item.y;
    o.inst = item.x;
    return o;
}

fn bayer4(p: vec2<f32>) -> f32 {
    let x = u32(p.x) & 3u;
    let y = u32(p.y) & 3u;
    let m = array<f32, 16>(0.0, 8.0, 2.0, 10.0, 12.0, 4.0, 14.0, 6.0, 3.0, 11.0, 1.0, 9.0, 15.0, 7.0, 13.0, 5.0);
    return (m[y * 4u + x] + 0.5) / 16.0;
}

@fragment
fn fs_mesh(i: VOut) -> @location(0) vec4<f32> {
    let duvdx = dpdx(i.uv);
    let duvdy = dpdy(i.uv);
    let gn = normalize(cross(dpdx(i.wpos), dpdy(i.wpos)));
    let m = mats[i.mat];
    let mode = g.params.x;
    var base = m.base.rgb;
    var alpha = m.base.a;
    let use_tex = mode == 1u || (g.params.z & 1u) != 0u;
    if (m.t.x >= 0 && (use_tex || m.t.y == 1)) {
        let tc = textureSampleGrad(texs[m.t.x], samp, i.uv, duvdx, duvdy);
        if (use_tex) {
            base = base * tc.rgb;
        }
        alpha = alpha * tc.a;
    }
    if (m.t.y == 1 && alpha < 0.5) {
        discard;
    }
    if (m.t.y == 2 && alpha < bayer4(i.clip.xy)) {
        discard;
    }

    var v: vec3<f32>;
    if (g.cam_pos.w > 0.5) {
        v = normalize(-(g.inv_view_proj * vec4<f32>(0.0, 0.0, 1.0, 0.0)).xyz);
    } else {
        v = normalize(g.cam_pos.xyz - i.wpos);
    }
    var n = i.n;
    if (dot(n, n) < 1e-12) {
        n = gn;
    }
    n = normalize(n);
    if (dot(n, v) < 0.0) {
        n = -n;
    }

    var col: vec3<f32>;
    if (mode == 0u) {
        // Studio-like solid shading: camera-relative key + fill + hemisphere ambient.
        let right = normalize(cross(v, vec3<f32>(0.0, 0.0, 1.0) + vec3<f32>(1e-4, 0.0, 0.0)));
        let up = normalize(cross(right, v));
        let key = normalize(v * 0.6 + up * 0.6 - right * 0.5);
        let fill = normalize(v * 0.8 - up * 0.2 + right * 0.6);
        let kd = max(dot(n, key), 0.0);
        let fd = max(dot(n, fill), 0.0) * 0.35;
        let hemi = mix(0.18, 0.32, n.z * 0.5 + 0.5);
        let h = normalize(key + v);
        let spec = pow(max(dot(n, h), 0.0), 48.0) * 0.15 * (1.0 - m.p.y);
        col = base * (kd * 0.75 + fd + hemi) + vec3<f32>(spec);
    } else {
        // Material preview: key light (scene sun or default) + sky/ground hemisphere.
        let l = normalize(g.light_dir.xyz);
        let nl = max(dot(n, l), 0.0);
        let sky = mix(vec3<f32>(0.20, 0.19, 0.18), vec3<f32>(0.55, 0.62, 0.75), n.z * 0.5 + 0.5);
        let h = normalize(l + v);
        let rough = clamp(m.p.y, 0.05, 1.0);
        let sp = pow(max(dot(n, h), 0.0), 2.0 / (rough * rough * rough * rough) + 2.0);
        let f0 = mix(vec3<f32>(0.04), base, m.p.x);
        let diff = base * (1.0 - m.p.x);
        let refl = mix(vec3<f32>(0.25, 0.24, 0.23), vec3<f32>(0.75, 0.82, 0.95), reflect(-v, n).z * 0.5 + 0.5);
        col = diff * (nl * 1.6 + sky * 0.6) + f0 * sp * nl * (1.0 - rough * 0.7) + f0 * refl * (1.0 - rough * 0.6);
        col = col + m.emis.rgb;
    }
    if (i.inst == g.params.y) {
        col = mix(col, vec3<f32>(1.0, 0.55, 0.1), 0.35);
    }
    return vec4<f32>(col, 1.0);
}

@fragment
fn fs_wire(i: VOut) -> @location(0) vec4<f32> {
    if (i.inst == g.params.y) {
        return vec4<f32>(1.0, 0.6, 0.15, 1.0);
    }
    if (g.params.x == 2u) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
    }
    return vec4<f32>(0.02, 0.02, 0.02, 1.0);
}

// ---------------------------------------------------------------- grid
struct GOut {
    @builtin(position) clip: vec4<f32>,
};

@vertex
fn vs_grid(@builtin(vertex_index) vi: u32) -> GOut {
    let uv = vec2<f32>(f32((vi << 1u) & 2u), f32(vi & 2u));
    var o: GOut;
    o.clip = vec4<f32>(uv * 2.0 - 1.0, 0.0, 1.0);
    return o;
}

struct FOut {
    @location(0) color: vec4<f32>,
    @builtin(frag_depth) depth: f32,
};

fn unproject(ndc: vec2<f32>, z: f32) -> vec3<f32> {
    let p = g.inv_view_proj * vec4<f32>(ndc, z, 1.0);
    return p.xyz / p.w;
}

fn grid_lines(c: vec2<f32>) -> f32 {
    let d = fwidth(c);
    let gl = abs(fract(c - 0.5) - 0.5) / max(d, vec2<f32>(1e-6));
    return 1.0 - min(min(gl.x, gl.y), 1.0);
}

@fragment
fn fs_grid(i: GOut) -> FOut {
    let vp = g.viewport;
    let ndc = vec2<f32>((i.clip.x - vp.x) / vp.z * 2.0 - 1.0, 1.0 - (i.clip.y - vp.y) / vp.w * 2.0);
    let p1 = unproject(ndc, 1.0);
    let p2 = unproject(ndc, 0.01);
    let dir = normalize(p2 - p1);
    let t = -p1.z / dir.z;
    let hit = p1 + dir * t;
    let c = hit.xy;
    let cam_h = max(abs(g.cam_pos.z), 1.0);
    // Choose grid scale from camera height (Blender-like adaptive grid).
    let lvl = floor(log2(cam_h) / log2(10.0));
    let s0 = pow(10.0, max(lvl - 1.0, 0.0));
    let s1 = s0 * 10.0;
    let l0 = grid_lines(c / s0);
    let l1 = grid_lines(c / s1);
    let ax = grid_lines(vec2<f32>(c.x / s0, 1e6));
    let ay = grid_lines(vec2<f32>(1e6, c.y / s0));
    let dx = fwidth(c.x);
    let dy = fwidth(c.y);
    var o: FOut;
    if (t <= 0.0 || abs(dir.z) < 1e-6) {
        discard;
    }
    let dist = length(hit - g.cam_pos.xyz);
    let fade = 1.0 - smoothstep(cam_h * 8.0, cam_h * 60.0 + 50.0, dist);
    var col = vec3<f32>(0.33);
    var a = max(l0 * 0.35, l1 * 0.7);
    let on_x = 1.0 - min(abs(c.y) / max(dy * 1.5, 1e-6), 1.0);
    let on_y = 1.0 - min(abs(c.x) / max(dx * 1.5, 1e-6), 1.0);
    if (on_x > 0.0) {
        col = mix(col, vec3<f32>(0.85, 0.18, 0.2), on_x);
        a = max(a, on_x);
    }
    if (on_y > 0.0) {
        col = mix(col, vec3<f32>(0.35, 0.7, 0.1), on_y);
        a = max(a, on_y);
    }
    a = a * fade + 0.0 * (ax + ay);
    if (a < 0.01) {
        discard;
    }
    let clip = g.view_proj * vec4<f32>(hit, 1.0);
    o.color = vec4<f32>(col, a);
    o.depth = clamp(clip.z / clip.w, 0.0, 1.0);
    return o;
}
