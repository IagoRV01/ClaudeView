// ClaudeView CUDA path tracer. Mirror of shaders/pathtrace.wgsl (same algorithm and RNG).
// Compiled to PTX with NVRTC (tools/build_ptx.py) and embedded in the binary; at runtime
// only the NVIDIA driver (nvcuda.dll / libcuda.so) is required.

struct Vertex { float px, py, pz; unsigned n; float u, v; };
struct Tri { unsigned v0, v1, v2, mat; };
struct Node { float mn[3]; unsigned lf; float mx[3]; unsigned cnt; };
struct Inst { float4 x0, x1, x2, i0, i1, i2; unsigned blas, flags, p0, p1; };
struct Mat { float4 base, emis, p; int4 t; };
struct Tex { unsigned off, w, h, fmt; };
struct Light { float4 pos, dir, col, u, v, prm; };
struct Params { float4 cam_pos, cam_fwd, cam_right, cam_up, world; uint4 size, misc; float4 env; };
struct KParams {
    Params P;
    const Vertex* verts; const Tri* tris; const Node* blas; const Node* tlas; const unsigned* tlas_prims;
    const Inst* insts; const Mat* mats; const Tex* texs; const unsigned* texels; const Light* lights;
    float4* accum;
    const Node* lnodes; const float* lpower;
    float4* aux;   // denoiser guides: [albedo, depth], [normal, 0] per pixel
    uint4 tile; uint4 smp;
};

#define PI 3.14159265358979f
#define INF 1e30f
#define NONE 0xffffffffu

struct V3 { float x, y, z; };
__device__ __forceinline__ V3 v3(float x, float y, float z) { V3 r; r.x = x; r.y = y; r.z = z; return r; }
__device__ __forceinline__ V3 operator+(V3 a, V3 b) { return v3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ __forceinline__ V3 operator-(V3 a, V3 b) { return v3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ __forceinline__ V3 operator-(V3 a) { return v3(-a.x, -a.y, -a.z); }
__device__ __forceinline__ V3 operator*(V3 a, V3 b) { return v3(a.x * b.x, a.y * b.y, a.z * b.z); }
__device__ __forceinline__ V3 operator*(V3 a, float s) { return v3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ V3 operator*(float s, V3 a) { return v3(a.x * s, a.y * s, a.z * s); }
__device__ __forceinline__ V3 operator/(V3 a, float s) { return a * (1.0f / s); }
__device__ __forceinline__ float dot(V3 a, V3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ __forceinline__ V3 cross(V3 a, V3 b) { return v3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x); }
__device__ __forceinline__ V3 normalize(V3 a) { return a * rsqrtf(fmaxf(dot(a, a), 1e-30f)); }
__device__ __forceinline__ V3 xyz(float4 a) { return v3(a.x, a.y, a.z); }
__device__ __forceinline__ V3 mixv(V3 a, V3 b, float t) { return a + (b - a) * t; }
__device__ __forceinline__ float lum(V3 c) { return c.x * 0.2126f + c.y * 0.7152f + c.z * 0.0722f; }
__device__ __forceinline__ float clampf(float x, float a, float b) { return fminf(fmaxf(x, a), b); }
__device__ __forceinline__ float smoothstepf(float a, float b, float x) { float t = clampf((x - a) / (b - a), 0.f, 1.f); return t * t * (3.f - 2.f * t); }

struct Rng { unsigned s; };
__device__ __forceinline__ unsigned hashu(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16; return x;
}
__device__ __forceinline__ float rnd(Rng& r) {
    r.s = r.s * 747796405u + 2891336453u;
    unsigned w = ((r.s >> ((r.s >> 28u) + 4u)) ^ r.s) * 277803737u;
    w = (w >> 22u) ^ w;
    return (float)(w >> 8u) * (1.0f / 16777216.0f);
}

struct Ctx {
    const KParams* K;
};

__device__ __forceinline__ V3 vpos(const KParams& K, unsigned i) { const Vertex& v = K.verts[i]; return v3(v.px, v.py, v.pz); }
__device__ __forceinline__ V3 vnrm(const KParams& K, unsigned i) {
    unsigned e = K.verts[i].n;
    float x = fmaxf((float)(short)(e & 0xffffu) / 32767.f, -1.f);
    float y = fmaxf((float)(short)(e >> 16) / 32767.f, -1.f);
    float z = 1.f - fabsf(x) - fabsf(y);
    float t = fmaxf(-z, 0.f);
    x += x >= 0.f ? -t : t;
    y += y >= 0.f ? -t : t;
    return normalize(v3(x, y, z));
}
__device__ __forceinline__ float2 vuv(const KParams& K, unsigned i) { return make_float2(K.verts[i].u, K.verts[i].v); }

__device__ __forceinline__ float s2l(float c) { return c <= 0.04045f ? c / 12.92f : powf((c + 0.055f) / 1.055f, 2.4f); }

__device__ float4 texel(const KParams& K, const Tex& t, unsigned x, unsigned y) {
    unsigned i = y * t.w + x;
    if (t.fmt == 2u) {
        unsigned a = K.texels[t.off + i * 2u], b = K.texels[t.off + i * 2u + 1u];
        unsigned short h0 = a & 0xffff, h1 = a >> 16, h2 = b & 0xffff, h3 = b >> 16;
        float f0, f1, f2, f3;
        asm("cvt.f32.f16 %0, %1;" : "=f"(f0) : "h"(h0));
        asm("cvt.f32.f16 %0, %1;" : "=f"(f1) : "h"(h1));
        asm("cvt.f32.f16 %0, %1;" : "=f"(f2) : "h"(h2));
        asm("cvt.f32.f16 %0, %1;" : "=f"(f3) : "h"(h3));
        return make_float4(f0, f1, f2, f3);
    }
    unsigned c = K.texels[t.off + i];
    float r = (c & 255u) / 255.f, g = ((c >> 8) & 255u) / 255.f, b = ((c >> 16) & 255u) / 255.f, a = (c >> 24) / 255.f;
    if (t.fmt == 0u) { r = s2l(r); g = s2l(g); b = s2l(b); }
    return make_float4(r, g, b, a);
}

__device__ __forceinline__ float4 lerp4(float4 a, float4 b, float t) {
    return make_float4(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t, a.z + (b.z - a.z) * t, a.w + (b.w - a.w) * t);
}

__device__ float4 tex_sample(const KParams& K, int ti, float2 uv) {
    const Tex t = K.texs[ti];
    float fx = (uv.x - floorf(uv.x)) * (float)t.w - 0.5f;
    float fy = (uv.y - floorf(uv.y)) * (float)t.h - 0.5f;
    float flx = floorf(fx), fly = floorf(fy);
    float rx = fx - flx, ry = fy - fly;
    int w = (int)t.w, h = (int)t.h;
    unsigned x0 = (unsigned)((((int)flx % w) + w) % w);
    unsigned y0 = (unsigned)((((int)fly % h) + h) % h);
    unsigned x1 = (x0 + 1u) % t.w, y1 = (y0 + 1u) % t.h;
    float4 a = lerp4(texel(K, t, x0, y0), texel(K, t, x1, y0), rx);
    float4 b = lerp4(texel(K, t, x0, y1), texel(K, t, x1, y1), rx);
    return lerp4(a, b, ry);
}

__device__ V3 env_radiance(const KParams& K, V3 d) {
    const Params& P = K.P;
    if (P.misc.x != NONE) {
        float c = cosf(-P.env.y), s = sinf(-P.env.y);
        V3 r = v3(c * d.x - s * d.y, s * d.x + c * d.y, d.z);
        float u = -atan2f(r.y, r.x) / (2.f * PI) + 0.5f;
        float v = atan2f(r.z, sqrtf(r.x * r.x + r.y * r.y)) / PI + 0.5f;
        float4 e = tex_sample(K, (int)P.misc.x, make_float2(u, v));
        return v3(e.x, e.y, e.z) * P.env.x;
    }
    return xyz(P.world);
}

struct Hit { float t; unsigned inst, tri; float b1, b2; };

__device__ __forceinline__ float box_t(V3 ro, V3 ird, const Node& n, float tmax) {
    float t0x = (n.mn[0] - ro.x) * ird.x, t1x = (n.mx[0] - ro.x) * ird.x;
    float t0y = (n.mn[1] - ro.y) * ird.y, t1y = (n.mx[1] - ro.y) * ird.y;
    float t0z = (n.mn[2] - ro.z) * ird.z, t1z = (n.mx[2] - ro.z) * ird.z;
    float tn = fmaxf(fmaxf(fminf(t0x, t1x), fminf(t0y, t1y)), fmaxf(fminf(t0z, t1z), 0.f));
    float tf = fminf(fminf(fmaxf(t0x, t1x), fmaxf(t0y, t1y)), fminf(fmaxf(t0z, t1z), tmax));
    return tn <= tf ? tn : INF;
}

__device__ __forceinline__ float sinv(float d) {
    const float e = 1e-20f;
    return 1.f / (fabsf(d) < e ? (d >= 0.f ? e : -e) : d);
}
__device__ __forceinline__ V3 safe_inv(V3 d) { return v3(sinv(d.x), sinv(d.y), sinv(d.z)); }

__device__ bool transparent_at(const KParams& K, const Tri& tr, float b1, float b2, bool shadow, Rng& rng) {
    const Mat& m = K.mats[tr.mat];
    if (shadow && m.p.z > 0.5f) return true;
    if (m.t.y == 0) return false;
    float a = m.base.w;
    if (m.t.x >= 0) {
        float2 u0 = vuv(K, tr.v0), u1 = vuv(K, tr.v1), u2 = vuv(K, tr.v2);
        float b0 = 1.f - b1 - b2;
        float2 uv = make_float2(u0.x * b0 + u1.x * b1 + u2.x * b2, u0.y * b0 + u1.y * b1 + u2.y * b2);
        a *= tex_sample(K, m.t.x, uv).w;
    }
    if (m.t.y == 1) return a < 0.5f;
    return rnd(rng) >= a;
}

__device__ Hit trace(const KParams& K, V3 ro, V3 rd, float tmax, bool shadow, Rng& rng) {
    Hit h; h.t = tmax; h.inst = NONE; h.tri = 0; h.b1 = 0; h.b2 = 0;
    V3 ird = safe_inv(rd);
    unsigned st[32]; unsigned sp = 1; st[0] = 0;
    while (sp > 0) {
        const Node node = K.tlas[st[--sp]];
        if (box_t(ro, ird, node, h.t) >= h.t) continue;
        if (node.cnt > 0) {
            for (unsigned k = 0; k < node.cnt; ++k) {
                unsigned ii = K.tlas_prims[node.lf + k];
                const Inst I = K.insts[ii];
                V3 oro = v3(dot(xyz(I.i0), ro) + I.i0.w, dot(xyz(I.i1), ro) + I.i1.w, dot(xyz(I.i2), ro) + I.i2.w);
                V3 ord = v3(dot(xyz(I.i0), rd), dot(xyz(I.i1), rd), dot(xyz(I.i2), rd));
                V3 oird = safe_inv(ord);
                unsigned bst[48]; unsigned bsp = 1; bst[0] = I.blas;
                while (bsp > 0) {
                    const Node bn = K.blas[bst[--bsp]];
                    if (bn.cnt > 0) {
                        for (unsigned j = 0; j < bn.cnt; ++j) {
                            unsigned ti = bn.lf + j;
                            const Tri tr = K.tris[ti];
                            V3 p0 = vpos(K, tr.v0);
                            V3 e1 = vpos(K, tr.v1) - p0, e2 = vpos(K, tr.v2) - p0;
                            V3 pv = cross(ord, e2);
                            float det = dot(e1, pv);
                            if (fabsf(det) < 1e-20f) continue;
                            float inv = 1.f / det;
                            V3 tv = oro - p0;
                            float u = dot(tv, pv) * inv;
                            if (u < 0.f || u > 1.f) continue;
                            V3 qv = cross(tv, e1);
                            float v = dot(ord, qv) * inv;
                            if (v < 0.f || u + v > 1.f) continue;
                            float t = dot(e2, qv) * inv;
                            if (t <= 0.f || t >= h.t) continue;
                            if (transparent_at(K, tr, u, v, shadow, rng)) continue;
                            h.t = t; h.inst = ii; h.tri = ti; h.b1 = u; h.b2 = v;
                            if (shadow) return h;
                        }
                    } else {
                        if (bsp + 2 > 48) continue;
                        float d0 = box_t(oro, oird, K.blas[bn.lf], h.t);
                        float d1 = box_t(oro, oird, K.blas[bn.lf + 1], h.t);
                        if (d0 < d1) {
                            if (d1 < h.t) bst[bsp++] = bn.lf + 1;
                            if (d0 < h.t) bst[bsp++] = bn.lf;
                        } else {
                            if (d0 < h.t) bst[bsp++] = bn.lf;
                            if (d1 < h.t) bst[bsp++] = bn.lf + 1;
                        }
                    }
                }
            }
        } else {
            if (sp + 2 > 32) continue;
            float d0 = box_t(ro, ird, K.tlas[node.lf], h.t);
            float d1 = box_t(ro, ird, K.tlas[node.lf + 1], h.t);
            if (d0 < d1) {
                if (d1 < h.t) st[sp++] = node.lf + 1;
                if (d0 < h.t) st[sp++] = node.lf;
            } else {
                if (d0 < h.t) st[sp++] = node.lf;
                if (d1 < h.t) st[sp++] = node.lf + 1;
            }
        }
    }
    return h;
}

struct Onb { V3 t, b, n; };
__device__ __forceinline__ Onb onb(V3 n) {
    float s = n.z >= 0.f ? 1.f : -1.f;
    float a = -1.f / (s + n.z);
    float b = n.x * n.y * a;
    Onb o;
    o.t = v3(1.f + s * n.x * n.x * a, s * b, -s * n.x);
    o.b = v3(b, s + n.y * n.y * a, -n.y);
    o.n = n;
    return o;
}
__device__ __forceinline__ V3 tow(const Onb& o, V3 v) { return o.t * v.x + o.b * v.y + o.n * v.z; }

struct Surf { V3 base; float metal, rough; };

__device__ __forceinline__ float spec_prob(const Surf& s, float nv) {
    V3 f0 = mixv(v3(0.04f, 0.04f, 0.04f), s.base, s.metal);
    float k = powf(1.f - nv, 5.f);
    V3 fs = f0 + (v3(1.f, 1.f, 1.f) - f0) * k;
    float ws = lum(fs), wd = lum(s.base) * (1.f - s.metal);
    return clampf(ws / fmaxf(ws + wd, 1e-6f), 0.1f, 0.9f);
}

// returns f*cos in rgb, pdf in w
__device__ float4 bsdf_eval(const Surf& s, V3 n, V3 wo, V3 wi) {
    float nl = dot(n, wi), nv = dot(n, wo);
    if (nl <= 0.f || nv <= 0.f) return make_float4(0, 0, 0, 0);
    V3 h = normalize(wo + wi);
    float nh = fmaxf(dot(n, h), 0.f), vh = fmaxf(dot(wo, h), 1e-6f);
    float a = fmaxf(s.rough * s.rough, 0.002f), a2 = a * a;
    float dd = nh * nh * (a2 - 1.f) + 1.f;
    float D = a2 / (PI * dd * dd);
    float g1v = 2.f * nv / (nv + sqrtf(a2 + (1.f - a2) * nv * nv));
    float g1l = 2.f * nl / (nl + sqrtf(a2 + (1.f - a2) * nl * nl));
    V3 f0 = mixv(v3(0.04f, 0.04f, 0.04f), s.base, s.metal);
    V3 F = f0 + (v3(1.f, 1.f, 1.f) - f0) * powf(1.f - vh, 5.f);
    V3 spec = F * (D * g1v * g1l / (4.f * nv * nl));
    V3 diff = s.base * ((1.f - s.metal) / PI);
    float ps = spec_prob(s, nv);
    float pdf = ps * D * nh / (4.f * vh) + (1.f - ps) * nl / PI;
    V3 r = (diff + spec) * nl;
    return make_float4(r.x, r.y, r.z, pdf);
}

__device__ V3 sample_dir(const Surf& s, V3 n, V3 wo, Rng& rng) {
    float nv = fmaxf(dot(n, wo), 1e-4f);
    Onb F = onb(n);
    float u1 = rnd(rng), u2 = rnd(rng);
    if (rnd(rng) < spec_prob(s, nv)) {
        float a = fmaxf(s.rough * s.rough, 0.002f), a2 = a * a;
        float phi = 2.f * PI * u1;
        float ct = sqrtf((1.f - u2) / (1.f + (a2 - 1.f) * u2));
        float stt = sqrtf(fmaxf(1.f - ct * ct, 0.f));
        V3 h = tow(F, v3(stt * cosf(phi), stt * sinf(phi), ct));
        return h * (2.f * dot(wo, h)) - wo;
    }
    float r = sqrtf(u1), phi = 2.f * PI * u2;
    return tow(F, v3(r * cosf(phi), r * sinf(phi), sqrtf(fmaxf(1.f - u1, 0.f))));
}

__device__ __forceinline__ V3 sample_sphere(Rng& rng) {
    float z = 1.f - 2.f * rnd(rng);
    float r = sqrtf(fmaxf(1.f - z * z, 0.f));
    float phi = 2.f * PI * rnd(rng);
    return v3(r * cosf(phi), r * sinf(phi), z);
}

__device__ __forceinline__ V3 offset_pos(V3 p, V3 n) {
    float m = fmaxf(fmaxf(fabsf(p.x), fabsf(p.y)), fabsf(p.z));
    return p + n * (1e-4f + m * 2e-6f);
}

__device__ __forceinline__ float light_importance(const KParams& K, unsigned i, V3 p) {
    const Node nd = K.lnodes[i];
    V3 c = v3((nd.mn[0] + nd.mx[0]) * 0.5f, (nd.mn[1] + nd.mx[1]) * 0.5f, (nd.mn[2] + nd.mx[2]) * 0.5f);
    V3 e = v3(nd.mx[0] - nd.mn[0], nd.mx[1] - nd.mn[1], nd.mx[2] - nd.mn[2]);
    V3 d = p - c;
    return K.lpower[i] / fmaxf(dot(d, d), fmaxf(dot(e, e) * 0.25f, 1e-6f));
}

// Stochastic light-tree descent (importance = power / distance^2).
__device__ unsigned pick_local_light(const KParams& K, V3 p, float& pdf, Rng& rng) {
    unsigned n = 0;
    pdf = 1.f;
    for (int d = 0; d < 64; ++d) {
        const Node nd = K.lnodes[n];
        if (nd.cnt > 0) return nd.lf;
        float ia = light_importance(K, nd.lf, p), ib = light_importance(K, nd.lf + 1, p);
        float pa = (ia + ib > 0.f) ? ia / (ia + ib) : 0.5f;
        if (rnd(rng) < pa) { n = nd.lf; pdf *= pa; } else { n = nd.lf + 1; pdf *= (1.f - pa); }
    }
    pdf = 0.f;
    return NONE;
}

__device__ V3 eval_light(const KParams& K, unsigned li, V3 p, V3 n, V3 ng, V3 wo, const Surf& s, Rng& rng);

__device__ V3 direct_light(const KParams& K, V3 p, V3 n, V3 ng, V3 wo, const Surf& s, Rng& rng) {
    V3 r = v3(0, 0, 0);
    if (K.P.misc.z != NONE) r = r + eval_light(K, K.P.misc.z, p, n, ng, wo, s, rng);
    if (K.P.size.w > 0) {
        float pdf;
        unsigned li = pick_local_light(K, p, pdf, rng);
        if (li != NONE && pdf > 0.f) r = r + eval_light(K, li, p, n, ng, wo, s, rng) / pdf;
    }
    return r;
}

__device__ V3 eval_light(const KParams& K, unsigned li, V3 p, V3 n, V3 ng, V3 wo, const Surf& s, Rng& rng) {
    const Light L = K.lights[li];
    unsigned kind = (unsigned)L.pos.w;
    V3 wi, radiance;
    float dist;
    if (kind == 1u) {
        Onb F = onb(-xyz(L.dir));
        float ca = cosf(L.dir.w * 0.5f);
        float z = 1.f + (ca - 1.f) * rnd(rng);
        float r = sqrtf(fmaxf(1.f - z * z, 0.f));
        float phi = 2.f * PI * rnd(rng);
        wi = normalize(tow(F, v3(r * cosf(phi), r * sinf(phi), z)));
        dist = INF;
        radiance = xyz(L.col);
    } else if (kind == 3u) {
        float a = 2.f * rnd(rng) - 1.f;
        float b = 2.f * rnd(rng) - 1.f;
        V3 q = xyz(L.pos) + xyz(L.u) * a + xyz(L.v) * b;
        V3 d = q - p;
        float d2 = dot(d, d);
        dist = sqrtf(d2);
        wi = d / dist;
        float cl = dot(xyz(L.dir), -wi);
        if (cl <= 0.f) return v3(0, 0, 0);
        radiance = xyz(L.col) * (cl * L.prm.x / fmaxf(d2, 1e-8f));
    } else {
        V3 q = xyz(L.pos) + sample_sphere(rng) * L.dir.w;
        V3 d = q - p;
        float d2 = dot(d, d);
        dist = sqrtf(d2);
        wi = d / dist;
        radiance = xyz(L.col) / fmaxf(d2, 1e-8f);
        if (kind == 2u) {
            float ca = dot(xyz(L.dir), -wi);
            radiance = radiance * smoothstepf(0.f, 1.f, (ca - L.u.w) / L.v.w);
        }
    }
    if (dot(wi, ng) <= 0.f) return v3(0, 0, 0);
    float4 f = bsdf_eval(s, n, wo, wi);
    if (f.w <= 0.f || lum(radiance) <= 0.f) return v3(0, 0, 0);
    Hit sh = trace(K, offset_pos(p, ng), wi, dist * 0.999f, true, rng);
    if (sh.inst != NONE) return v3(0, 0, 0);
    return v3(f.x, f.y, f.z) * radiance;
}

__device__ V3 radiance(const KParams& K, V3 ro, V3 rd, Rng& rng, V3& aalb, V3& anrm, float& adep) {
    aalb = v3(1, 1, 1); anrm = v3(0, 0, 0); adep = 0.f;
    const Params& P = K.P;
    V3 thr = v3(1, 1, 1), acc = v3(0, 0, 0);
    float clampv = P.world.w;
    for (unsigned bounce = 0; bounce <= P.size.z; ++bounce) {
        Hit h = trace(K, ro, rd, INF, false, rng);
        if (h.inst == NONE) {
            V3 e = thr * env_radiance(K, rd);
            if (bounce > 0 && lum(e) > clampv) e = e * (clampv / lum(e));
            acc = acc + e;
            break;
        }
        const Inst I = K.insts[h.inst];
        const Tri tr = K.tris[h.tri];
        float b0 = 1.f - h.b1 - h.b2;
        V3 p = ro + rd * h.t;
        V3 p0 = vpos(K, tr.v0);
        V3 on = cross(vpos(K, tr.v1) - p0, vpos(K, tr.v2) - p0);
        V3 ng = normalize(xyz(I.i0) * on.x + xyz(I.i1) * on.y + xyz(I.i2) * on.z);
        V3 sn = vnrm(K, tr.v0) * b0 + vnrm(K, tr.v1) * h.b1 + vnrm(K, tr.v2) * h.b2;
        V3 n = normalize(xyz(I.i0) * sn.x + xyz(I.i1) * sn.y + xyz(I.i2) * sn.z);
        const Mat m = K.mats[tr.mat];
        V3 base = xyz(m.base);
        if (m.t.x >= 0) {
            float2 u0 = vuv(K, tr.v0), u1 = vuv(K, tr.v1), u2 = vuv(K, tr.v2);
            float2 uv = make_float2(u0.x * b0 + u1.x * h.b1 + u2.x * h.b2, u0.y * b0 + u1.y * h.b1 + u2.y * h.b2);
            float4 tc = tex_sample(K, m.t.x, uv);
            base = base * v3(tc.x, tc.y, tc.z);
        }
        if (dot(ng, rd) > 0.f) ng = -ng;
        if (dot(n, ng) < 0.f) n = n - ng * (2.f * dot(n, ng));
        V3 wo = -rd;
        if (dot(n, wo) <= 0.f) n = ng;
        if (bounce == 0) { aalb = base; anrm = n; adep = h.t; }

        V3 em = thr * xyz(m.emis);
        if (bounce > 0 && lum(em) > clampv) em = em * (clampv / lum(em));
        acc = acc + em;
        if (bounce == P.size.z) break;

        if (m.p.z > 0.5f) {
            float r0 = (1.f - m.p.w) / (1.f + m.p.w); r0 *= r0;
            float fr = r0 + (1.f - r0) * powf(1.f - fabsf(dot(n, wo)), 5.f);
            if (rnd(rng) < fr) {
                rd = rd - n * (2.f * dot(rd, n));
                ro = offset_pos(p, ng);
            } else {
                thr = thr * mixv(v3(1, 1, 1), base, 0.5f);
                ro = offset_pos(p, -ng);
            }
            continue;
        }

        Surf s; s.base = base; s.metal = m.p.x; s.rough = m.p.y;
        if (P.size.w > 0 || P.misc.z != NONE) {
            V3 d = thr * direct_light(K, p, n, ng, wo, s, rng);
            if (bounce > 0 && lum(d) > clampv) d = d * (clampv / lum(d));
            acc = acc + d;
        }
        V3 wi = sample_dir(s, n, wo, rng);
        if (dot(wi, ng) <= 0.f) break;
        float4 f = bsdf_eval(s, n, wo, wi);
        if (f.w <= 1e-8f) break;
        thr = thr * v3(f.x, f.y, f.z) / f.w;
        ro = offset_pos(p, ng);
        rd = wi;
        if (bounce >= 3) {
            float q = clampf(fmaxf(fmaxf(thr.x, thr.y), thr.z), 0.05f, 0.95f);
            if (rnd(rng) > q) break;
            thr = thr / q;
        }
    }
    return acc;
}

extern "C" __global__ void pathtrace(const KParams K) {
    unsigned lx = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned ly = blockIdx.y * blockDim.y + threadIdx.y;
    if (lx >= K.tile.z || ly >= K.tile.w) return;
    unsigned x = K.tile.x + lx, y = K.tile.y + ly;
    const Params& P = K.P;
    unsigned W = P.size.x, H = P.size.y;
    if (x >= W || y >= H) return;
    V3 sum = v3(0, 0, 0), salb = v3(0, 0, 0), snrm = v3(0, 0, 0);
    float sdep = 0.f, sl2 = 0.f;
    for (unsigned s = 0; s < K.smp.y; ++s) {
        unsigned si = K.smp.x + s;
        Rng rng; rng.s = hashu(hashu(y * W + x) ^ hashu(si * 0x9e3779b9u + 1u));
        float jx = rnd(rng), jy = rnd(rng);
        float nx = ((float)x + jx) / (float)W * 2.f - 1.f;
        float ny = 1.f - ((float)y + jy) / (float)H * 2.f;
        V3 ro, rd;
        if (P.cam_up.w > 0.f) {
            ro = xyz(P.cam_pos) + xyz(P.cam_right) * (nx * P.cam_up.w * P.cam_right.w) + xyz(P.cam_up) * (ny * P.cam_up.w);
            rd = xyz(P.cam_fwd);
        } else {
            ro = xyz(P.cam_pos);
            rd = normalize(xyz(P.cam_fwd) + xyz(P.cam_right) * (nx * P.cam_fwd.w * P.cam_right.w) + xyz(P.cam_up) * (ny * P.cam_fwd.w));
        }
        V3 al, nr; float dp;
        V3 c = radiance(K, ro, rd, rng, al, nr, dp);
        if (c.x == c.x && c.y == c.y && c.z == c.z) { sum = sum + c; float l = lum(c); sl2 += l * l; }
        salb = salb + al; snrm = snrm + nr; sdep += dp;
    }
    unsigned idx = ly * K.tile.z + lx;
    float4 a = K.accum[idx];
    K.accum[idx] = make_float4(a.x + sum.x, a.y + sum.y, a.z + sum.z, a.w + (float)K.smp.y);
    float4 b0 = K.aux[idx * 2], b1 = K.aux[idx * 2 + 1];
    K.aux[idx * 2] = make_float4(b0.x + salb.x, b0.y + salb.y, b0.z + salb.z, b0.w + sdep);
    K.aux[idx * 2 + 1] = make_float4(b1.x + snrm.x, b1.y + snrm.y, b1.z + snrm.z, b1.w + sl2);
}
