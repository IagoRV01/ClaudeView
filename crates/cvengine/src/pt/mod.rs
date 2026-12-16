//! Final-frame path tracer ("F12"). Backends: Vulkan compute and CUDA, on any
//! number of GPUs at once (even mixed). The image is split into tiles that GPUs
//! pull from a shared queue, so faster GPUs automatically take more work.

pub mod cuda;
pub mod cuda_ffi;
pub mod denoise;
pub mod live;
pub mod vulkan;

use anyhow::{bail, Result};
use bytemuck::{Pod, Zeroable};
use cvformat::{bvh, xform_aabb, BvhNode, LightKind, Scene};
use glam::{Affine3A, Mat3A, Vec3, Vec3A};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Backend {
    Vulkan,
    Cuda,
}

impl Backend {
    pub fn name(self) -> &'static str {
        match self {
            Backend::Vulkan => "Vulkan",
            Backend::Cuda => "CUDA",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DeviceSpec {
    pub backend: Backend,
    pub gpu: usize,
}

/// Parses "cuda:0,vulkan:1" or "0,1" (with a default backend).
pub fn parse_devices(s: &str, default: Backend) -> Result<Vec<DeviceSpec>> {
    let mut out = Vec::new();
    for part in s.split(',').map(str::trim).filter(|p| !p.is_empty()) {
        let (b, i) = match part.split_once(':') {
            Some((b, i)) => {
                let b = match b.to_ascii_lowercase().as_str() {
                    "cuda" | "c" => Backend::Cuda,
                    "vulkan" | "vk" | "v" => Backend::Vulkan,
                    other => bail!("unknown backend '{other}' (use vulkan or cuda)"),
                };
                (b, i)
            }
            None => (default, part),
        };
        out.push(DeviceSpec { backend: b, gpu: i.parse()? });
    }
    if out.is_empty() {
        bail!("no render devices given");
    }
    Ok(out)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ViewTransform {
    Standard,
    AgX,
}

#[derive(Clone, Copy, Debug)]
pub struct CameraDesc {
    pub pos: Vec3,
    pub fwd: Vec3,
    pub right: Vec3,
    pub up: Vec3,
    pub fov_y: f32,
    /// Blender ortho_scale (0 = perspective).
    pub ortho_scale: f32,
}

impl CameraDesc {
    pub fn from_scene(c: &cvformat::Camera) -> CameraDesc {
        let m = glam::Mat4::from_cols_array(&c.matrix);
        CameraDesc {
            pos: m.w_axis.truncate(),
            fwd: (-m.z_axis.truncate()).normalize(),
            right: m.x_axis.truncate().normalize(),
            up: m.y_axis.truncate().normalize(),
            fov_y: if c.fov_y > 0.0 { c.fov_y } else { 0.8 },
            ortho_scale: if c.ortho { c.ortho_scale } else { 0.0 },
        }
    }
}

#[derive(Clone, Debug)]
pub struct RenderConfig {
    pub width: u32,
    pub height: u32,
    pub spp: u32,
    pub max_bounces: u32,
    pub clamp: f32,
    pub exposure: f32,
    pub view: ViewTransform,
    pub devices: Vec<DeviceSpec>,
    pub camera: CameraDesc,
    pub tile: u32,
}

// ------------------------------------------------------------------ GPU records
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct GpuParams {
    pub cam_pos: [f32; 4],
    pub cam_fwd: [f32; 4],
    pub cam_right: [f32; 4],
    pub cam_up: [f32; 4],
    pub world: [f32; 4],
    pub size: [u32; 4],
    pub misc: [u32; 4],
    pub env: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct GpuInst {
    pub x: [[f32; 4]; 3],
    pub inv: [[f32; 4]; 3],
    pub blas: u32,
    pub flags: u32,
    pub _p: [u32; 2],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct GpuMat {
    pub base: [f32; 4],
    pub emis: [f32; 4],
    pub p: [f32; 4],
    pub t: [i32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct GpuTex {
    pub off: u32,
    pub w: u32,
    pub h: u32,
    pub fmt: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct GpuLight {
    pub pos: [f32; 4],
    pub dir: [f32; 4],
    pub col: [f32; 4],
    pub u: [f32; 4],
    pub v: [f32; 4],
    pub prm: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable, Default)]
pub struct Push {
    pub tile: [u32; 4],
    pub smp: [u32; 4],
}

pub fn gpu_materials(scene: &Scene) -> Vec<GpuMat> {
    scene
        .meta
        .materials
        .iter()
        .map(|m| {
            let tex = if m.base_texture >= 0 && (m.base_texture as usize) < scene.meta.textures.len() {
                m.base_texture
            } else {
                -1
            };
            GpuMat {
                base: [m.base_color[0], m.base_color[1], m.base_color[2], m.alpha],
                emis: [
                    m.emission[0] * m.emission_strength,
                    m.emission[1] * m.emission_strength,
                    m.emission[2] * m.emission_strength,
                    0.0,
                ],
                p: [m.metallic, m.roughness.clamp(0.0, 1.0), m.transmission, m.ior.max(1.0001)],
                t: [
                    tex,
                    match m.alpha_mode {
                        cvformat::AlphaMode::Opaque => 0,
                        cvformat::AlphaMode::Clip => 1,
                        cvformat::AlphaMode::Blend => 2,
                    },
                    0,
                    0,
                ],
            }
        })
        .collect()
}

/// Everything the tracer kernels need beyond the raw scene arrays.
pub struct TraceData {
    pub scene: Arc<Scene>,
    pub tlas: Vec<BvhNode>,
    pub tlas_prims: Vec<u32>,
    pub insts: Vec<GpuInst>,
    pub mats: Vec<GpuMat>,
    pub texs: Vec<GpuTex>,
    /// Local lights first (in light-tree leaf order), then the sun (if any).
    pub lights: Vec<GpuLight>,
    /// Light BVH over the local lights; traversed stochastically by power/distance.
    pub light_nodes: Vec<BvhNode>,
    pub light_power: Vec<f32>,
    pub local_lights: u32,
    pub sun_index: u32,
    pub params: GpuParams,
}

impl TraceData {
    pub fn build(scene: Arc<Scene>, cfg: &RenderConfig) -> TraceData {
        let s = &scene;
        // Instances + inverse transforms.
        let mut insts = Vec::with_capacity(s.instances.len());
        let mut mn = Vec::new();
        let mut mx = Vec::new();
        let mut cen = Vec::new();
        for inst in &s.instances {
            let m = &inst.xform;
            let mesh = &s.meta.meshes[inst.mesh as usize];
            let aff = Affine3A::from_mat3_translation(
                glam::Mat3::from_cols(
                    Vec3::new(m[0], m[4], m[8]),
                    Vec3::new(m[1], m[5], m[9]),
                    Vec3::new(m[2], m[6], m[10]),
                ),
                Vec3::new(m[3], m[7], m[11]),
            );
            if aff.matrix3.determinant().abs() < 1e-30 || mesh.tri_count == 0 {
                continue;
            }
            let inv = aff.inverse();
            let r = |mat: &Mat3A, t: Vec3A, i: usize| [mat.x_axis[i], mat.y_axis[i], mat.z_axis[i], t[i]];
            let gi = GpuInst {
                x: [[m[0], m[1], m[2], m[3]], [m[4], m[5], m[6], m[7]], [m[8], m[9], m[10], m[11]]],
                inv: [r(&inv.matrix3, inv.translation, 0), r(&inv.matrix3, inv.translation, 1), r(&inv.matrix3, inv.translation, 2)],
                blas: mesh.bvh_root,
                flags: 0,
                _p: [0; 2],
            };
            let (lo, hi) = xform_aabb(m, mesh.aabb_min, mesh.aabb_max);
            mn.push(lo);
            mx.push(hi);
            cen.push([(lo[0] + hi[0]) * 0.5, (lo[1] + hi[1]) * 0.5, (lo[2] + hi[2]) * 0.5]);
            insts.push(gi);
        }
        let (tlas, tlas_prims) = if insts.is_empty() {
            (vec![BvhNode { min: [1e30; 3], left_first: 0, max: [-1e30; 3], count: 0 }; 3], vec![0])
        } else {
            bvh::build(&bvh::Prims { min: &mn, max: &mx, centroid: &cen }, 2)
        };

        let texs: Vec<GpuTex> = s
            .meta
            .textures
            .iter()
            .map(|t| GpuTex {
                off: (t.offset / 4) as u32,
                w: t.width.max(1),
                h: t.height.max(1),
                fmt: match t.format {
                    cvformat::TexFormat::Rgba8Srgb => 0,
                    cvformat::TexFormat::Rgba8Linear => 1,
                    cvformat::TexFormat::Rgba16F => 2,
                },
            })
            .collect();

        let pi = std::f32::consts::PI;
        let all_lights: Vec<GpuLight> = s
            .meta
            .lights
            .iter()
            .filter(|l| l.power > 0.0)
            .map(|l| {
                let c = l.color;
                let p = l.position;
                let d = Vec3::from(l.direction).normalize_or_zero();
                let mut g = GpuLight::default();
                g.dir = [d.x, d.y, d.z, l.radius];
                match l.kind {
                    LightKind::Point | LightKind::Spot => {
                        let k = l.power / (4.0 * pi);
                        g.pos = [p[0], p[1], p[2], if l.kind == LightKind::Spot { 2.0 } else { 0.0 }];
                        g.col = [c[0] * k, c[1] * k, c[2] * k, 0.0];
                        let ch = (l.spot_size * 0.5).cos();
                        g.u[3] = ch;
                        g.v[3] = (l.spot_blend * (1.0 - ch)).max(1e-4);
                    }
                    LightKind::Sun => {
                        g.pos = [0.0, 0.0, 0.0, 1.0];
                        g.col = [c[0] * l.power, c[1] * l.power, c[2] * l.power, 0.0];
                    }
                    LightKind::Area => {
                        let u = Vec3::from(l.axis_u);
                        let v = Vec3::from(l.axis_v);
                        let area = (4.0 * u.cross(v).length()).max(1e-6);
                        let k = l.power / (pi * area);
                        g.pos = [p[0], p[1], p[2], 3.0];
                        g.col = [c[0] * k, c[1] * k, c[2] * k, 0.0];
                        g.u = [u.x, u.y, u.z, 0.0];
                        g.v = [v.x, v.y, v.z, 0.0];
                        g.prm = [area, 0.0, 0.0, 0.0];
                    }
                }
                g
            })
            .collect();

        // Split sun / local lights and build the light tree.
        let sun = all_lights.iter().find(|l| l.pos[3] == 1.0).copied();
        let local: Vec<GpuLight> = all_lights.iter().filter(|l| l.pos[3] != 1.0).copied().collect();
        let lum = |c: [f32; 4]| (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]).max(1e-9);
        let flux = |l: &GpuLight| if l.pos[3] == 3.0 { lum(l.col) * pi * l.prm[0] } else { lum(l.col) * 4.0 * pi };
        let (mut lights, light_nodes, light_power) = if local.is_empty() {
            (Vec::new(), vec![BvhNode::default()], vec![0.0])
        } else {
            let ext = |l: &GpuLight| {
                if l.pos[3] == 3.0 {
                    let e = |k: usize| l.u[k].abs() + l.v[k].abs();
                    [e(0), e(1), e(2)]
                } else {
                    [l.dir[3].max(1e-3); 3]
                }
            };
            let mn: Vec<[f32; 3]> = local.iter().map(|l| { let e = ext(l); [l.pos[0] - e[0], l.pos[1] - e[1], l.pos[2] - e[2]] }).collect();
            let mx: Vec<[f32; 3]> = local.iter().map(|l| { let e = ext(l); [l.pos[0] + e[0], l.pos[1] + e[1], l.pos[2] + e[2]] }).collect();
            let c: Vec<[f32; 3]> = local.iter().map(|l| [l.pos[0], l.pos[1], l.pos[2]]).collect();
            let (nodes, order) = bvh::build(&bvh::Prims { min: &mn, max: &mx, centroid: &c }, 1);
            let ordered: Vec<GpuLight> = order.iter().map(|&i| local[i as usize]).collect();
            // Children always come after their parent, so a reverse sweep sums powers bottom-up.
            let mut power = vec![0.0f32; nodes.len()];
            for i in (0..nodes.len()).rev() {
                let n = &nodes[i];
                power[i] = if n.count > 0 {
                    (n.left_first..n.left_first + n.count).map(|k| flux(&ordered[k as usize])).sum()
                } else {
                    power[n.left_first as usize] + power[n.left_first as usize + 1]
                };
            }
            (ordered, nodes, power)
        };
        let local_count = lights.len() as u32;
        let sun_index = if let Some(sl) = sun {
            lights.push(sl);
            local_count
        } else {
            u32::MAX
        };

        let mut td = TraceData {
            mats: gpu_materials(s),
            scene: scene.clone(),
            tlas,
            tlas_prims,
            insts,
            texs,
            lights,
            light_nodes,
            light_power,
            local_lights: local_count,
            sun_index,
            params: GpuParams::default(),
        };
        td.params = td.params_for(cfg);
        td
    }

    /// Kernel parameters (camera, resolution, bounces...) for a render configuration.
    pub fn params_for(&self, cfg: &RenderConfig) -> GpuParams {
        let w = &self.scene.meta.world;
        let cam = &cfg.camera;
        let aspect = cfg.width as f32 / cfg.height as f32;
        let ortho_half_h = if cam.ortho_scale > 0.0 {
            if aspect >= 1.0 { cam.ortho_scale * 0.5 / aspect } else { cam.ortho_scale * 0.5 }
        } else {
            0.0
        };
        let env_ok = w.env_texture >= 0 && (w.env_texture as usize) < self.texs.len();
        GpuParams {
            cam_pos: [cam.pos.x, cam.pos.y, cam.pos.z, 0.0],
            cam_fwd: [cam.fwd.x, cam.fwd.y, cam.fwd.z, (cam.fov_y * 0.5).tan()],
            cam_right: [cam.right.x, cam.right.y, cam.right.z, aspect],
            cam_up: [cam.up.x, cam.up.y, cam.up.z, ortho_half_h],
            world: [w.color[0] * w.strength, w.color[1] * w.strength, w.color[2] * w.strength, cfg.clamp.max(0.01)],
            size: [cfg.width, cfg.height, cfg.max_bounces, self.local_lights],
            misc: [if env_ok { w.env_texture as u32 } else { u32::MAX }, self.insts.len() as u32, self.sun_index, 0],
            env: [w.strength, w.env_rotation_z, 0.0, 0.0],
        }
    }
}

/// Never hand a zero-sized slice to a GPU API.
pub fn nonempty<T: Pod>(v: &[T]) -> &[u8] {
    static ZERO: [u8; 64] = [0; 64];
    if v.is_empty() {
        &ZERO
    } else {
        bytemuck::cast_slice(v)
    }
}

// ------------------------------------------------------------------ film / progress
pub struct Progress {
    pub width: u32,
    pub height: u32,
    /// Per pixel: rgb sum, sample count.
    pub film: Mutex<Vec<[f32; 4]>>,
    /// Denoiser guides (2 per pixel). Lock after `film` when taking both.
    pub aux: Mutex<Vec<[f32; 4]>>,
    pub tiles_total: usize,
    pub tiles_done: AtomicUsize,
    pub samples_total: u64,
    pub samples_done: AtomicU64,
    pub cancel: AtomicBool,
    pub workers_running: AtomicUsize,
    pub errors: Mutex<Vec<String>>,
    pub device_log: Mutex<Vec<String>>,
    pub version: AtomicU64,
    pub start: Instant,
    pub end: Mutex<Option<f32>>,
}

impl Progress {
    pub fn fraction(&self) -> f32 {
        self.samples_done.load(Ordering::Relaxed) as f32 / self.samples_total.max(1) as f32
    }
    pub fn done(&self) -> bool {
        self.workers_running.load(Ordering::Acquire) == 0
    }
    pub fn elapsed(&self) -> f32 {
        self.end.lock().unwrap().unwrap_or_else(|| self.start.elapsed().as_secs_f32())
    }
}

pub struct Shared {
    pub data: TraceData,
    pub cfg: RenderConfig,
    pub tiles: Vec<[u32; 4]>,
    pub next: AtomicUsize,
    pub progress: Arc<Progress>,
}

impl Shared {
    fn next_tile(&self) -> Option<[u32; 4]> {
        if self.progress.cancel.load(Ordering::Relaxed) {
            return None;
        }
        self.tiles.get(self.next.fetch_add(1, Ordering::Relaxed)).copied()
    }
}

/// A backend renders sample batches into a tile-sized accumulation buffer.
pub trait TileRenderer {
    /// Adds `count` samples starting at `start` to the tile accumulator (cleared when
    /// `reset`) and returns the accumulator (rgb sum + sample count per pixel).
    /// Second slice: denoiser guides, 2 entries per pixel ([albedo, depth], [normal, 0]), summed.
    fn render_batch(&mut self, tile: [u32; 4], start: u32, count: u32, reset: bool) -> Result<(&[[f32; 4]], &[[f32; 4]])>;
    fn label(&self) -> String;
    /// Changes camera/resolution/bounces between batches (used by the live viewport render).
    fn set_params(&mut self, p: &GpuParams);
}

/// Creates a tracer for one device (called on the worker thread that will use it).
pub fn make_tracer(dev: DeviceSpec, data: &TraceData, tile: u32) -> Result<Box<dyn TileRenderer>> {
    Ok(match dev.backend {
        Backend::Vulkan => Box::new(vulkan::VkTracer::new(dev.gpu, data, tile)?),
        Backend::Cuda => Box::new(cuda::CudaTracer::new(dev.gpu, data, tile)?),
    })
}

pub fn worker_loop(shared: &Shared, r: &mut dyn TileRenderer) -> Result<()> {
    let spp = shared.cfg.spp;
    let mut batch = 1u32;
    let mut px_samples = 0u64;
    let t0 = Instant::now();
    while let Some(tile) = shared.next_tile() {
        let mut s = 0;
        while s < spp {
            if shared.progress.cancel.load(Ordering::Relaxed) {
                return Ok(());
            }
            let n = batch.min(spp - s);
            let t = Instant::now();
            let (acc, aux) = r.render_batch(tile, s, n, s == 0)?;
            let dt = t.elapsed().as_secs_f32();
            // Keep every GPU submission short (<~100 ms) so Windows' TDR never kicks in
            // and the UI stays responsive, but long enough to amortize overhead.
            if dt < 0.03 && batch < 1024 {
                batch *= 2;
            } else if dt > 0.12 && batch > 1 {
                batch /= 2;
            }
            {
                let mut film = shared.progress.film.lock().unwrap();
                let mut faux = shared.progress.aux.lock().unwrap();
                let w = shared.cfg.width as usize;
                let tw = tile[2] as usize;
                for y in 0..tile[3] as usize {
                    let row = (tile[1] as usize + y) * w + tile[0] as usize;
                    film[row..row + tw].copy_from_slice(&acc[y * tw..(y + 1) * tw]);
                    faux[row * 2..(row + tw) * 2].copy_from_slice(&aux[y * tw * 2..(y + 1) * tw * 2]);
                }
            }
            let px = n as u64 * tile[2] as u64 * tile[3] as u64;
            px_samples += px;
            shared.progress.samples_done.fetch_add(px, Ordering::Relaxed);
            shared.progress.version.fetch_add(1, Ordering::Relaxed);
            s += n;
        }
        shared.progress.tiles_done.fetch_add(1, Ordering::Relaxed);
    }
    let secs = t0.elapsed().as_secs_f32().max(1e-3);
    shared.progress.device_log.lock().unwrap().push(format!(
        "{}: {:.1} Msamples/s ({:.0}% of the image)",
        r.label(),
        px_samples as f32 / secs / 1e6,
        100.0 * px_samples as f32 / shared.progress.samples_total.max(1) as f32
    ));
    Ok(())
}

pub struct RenderJob {
    pub progress: Arc<Progress>,
    pub cfg: RenderConfig,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl RenderJob {
    pub fn start(scene: Arc<Scene>, cfg: RenderConfig) -> Result<RenderJob> {
        if cfg.devices.is_empty() {
            bail!("no render devices selected");
        }
        let (w, h, ts) = (cfg.width, cfg.height, cfg.tile.max(16));
        let mut tiles = Vec::new();
        for ty in (0..h).step_by(ts as usize) {
            for tx in (0..w).step_by(ts as usize) {
                tiles.push([tx, ty, ts.min(w - tx), ts.min(h - ty)]);
            }
        }
        // Center-out order, like Cycles.
        let (cx, cy) = (w as f32 * 0.5, h as f32 * 0.5);
        tiles.sort_by(|a, b| {
            let da = (a[0] as f32 + a[2] as f32 * 0.5 - cx).powi(2) + (a[1] as f32 + a[3] as f32 * 0.5 - cy).powi(2);
            let db = (b[0] as f32 + b[2] as f32 * 0.5 - cx).powi(2) + (b[1] as f32 + b[3] as f32 * 0.5 - cy).powi(2);
            da.total_cmp(&db)
        });
        let progress = Arc::new(Progress {
            width: w,
            height: h,
            film: Mutex::new(vec![[0.0; 4]; (w * h) as usize]),
            aux: Mutex::new(vec![[0.0; 4]; (w * h * 2) as usize]),
            tiles_total: tiles.len(),
            tiles_done: AtomicUsize::new(0),
            samples_total: w as u64 * h as u64 * cfg.spp as u64,
            samples_done: AtomicU64::new(0),
            cancel: AtomicBool::new(false),
            workers_running: AtomicUsize::new(cfg.devices.len()),
            errors: Mutex::new(Vec::new()),
            device_log: Mutex::new(Vec::new()),
            version: AtomicU64::new(0),
            start: Instant::now(),
            end: Mutex::new(None),
        });
        let data = TraceData::build(scene, &cfg);
        let shared = Arc::new(Shared { data, cfg: cfg.clone(), tiles, next: AtomicUsize::new(0), progress: progress.clone() });
        let mut handles = Vec::new();
        for dev in cfg.devices.clone() {
            let sh = shared.clone();
            handles.push(std::thread::spawn(move || {
                let res = match dev.backend {
                    Backend::Vulkan => vulkan::run_worker(&sh, dev.gpu),
                    Backend::Cuda => cuda::run_worker(&sh, dev.gpu),
                };
                if let Err(e) = res {
                    sh.progress.errors.lock().unwrap().push(format!("{} GPU {}: {e:#}", dev.backend.name(), dev.gpu));
                }
                if sh.progress.workers_running.fetch_sub(1, Ordering::AcqRel) == 1 {
                    *sh.progress.end.lock().unwrap() = Some(sh.progress.start.elapsed().as_secs_f32());
                }
            }));
        }
        Ok(RenderJob { progress, cfg, handles })
    }

    pub fn cancel(&self) {
        self.progress.cancel.store(true, Ordering::Relaxed);
    }

    pub fn wait(mut self) -> Arc<Progress> {
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
        self.progress.clone()
    }
}

// ------------------------------------------------------------------ tonemapping
/// Contrast of Blender's AgX looks (applied in AgX log space around middle grey).
pub fn look_contrast(look: &str) -> f32 {
    let l = look.to_ascii_lowercase();
    if l.contains("very high") {
        1.55
    } else if l.contains("medium high") {
        1.2
    } else if l.contains("high") {
        1.35
    } else if l.contains("medium low") {
        0.9
    } else if l.contains("very low") {
        0.65
    } else if l.contains("low") {
        0.8
    } else if l.contains("punchy") {
        1.15
    } else {
        1.0
    }
}

fn agx(c: Vec3, contrast: f32) -> Vec3 {
    // Minimal AgX (Benjamin Wrensch's fit of Troy Sobotka's AgX), close to Blender's default.
    let m0 = Vec3::new(0.842479062253094, 0.0423282422610123, 0.0423756549057051);
    let m1 = Vec3::new(0.0784335999999992, 0.878468636469772, 0.0784336);
    let m2 = Vec3::new(0.0792237451477643, 0.0791661274605434, 0.879142973793104);
    let v = m0 * c.x + m1 * c.y + m2 * c.z;
    let (min_ev, max_ev) = (-12.47393f32, 4.026069f32);
    let f = |x: f32| {
        let x = (x.max(1e-10).log2() - min_ev) / (max_ev - min_ev);
        let pivot = (0.18f32.log2() - min_ev) / (max_ev - min_ev);
        let x = ((x - pivot) * contrast + pivot).clamp(0.0, 1.0);
        let x2 = x * x;
        let x4 = x2 * x2;
        15.5 * x4 * x2 - 40.14 * x4 * x + 31.96 * x4 - 6.868 * x2 * x + 0.4298 * x2 + 0.1191 * x - 0.00232
    };
    let v = Vec3::new(f(v.x), f(v.y), f(v.z));
    let i0 = Vec3::new(1.19687900512017, -0.0528968517574562, -0.0529716355144438);
    let i1 = Vec3::new(-0.0980208811401368, 1.15190312990417, -0.0980434501171241);
    let i2 = Vec3::new(-0.0990297440797205, -0.0989611768448433, 1.15107367264116);
    (i0 * v.x + i1 * v.y + i2 * v.z).clamp(Vec3::ZERO, Vec3::ONE)
}

fn srgb_oetf(x: f32) -> f32 {
    let x = x.clamp(0.0, 1.0);
    if x <= 0.0031308 {
        x * 12.92
    } else {
        1.055 * x.powf(1.0 / 2.4) - 0.055
    }
}

/// Film (rgb sum + count) -> display RGBA8, with an AgX look contrast (see `look_contrast`).
pub fn tonemap_look(film: &[[f32; 4]], exposure: f32, view: ViewTransform, contrast: f32) -> Vec<u8> {
    use rayon::prelude::*;
    let k = 2f32.powf(exposure);
    let mut out = vec![0u8; film.len() * 4];
    out.par_chunks_mut(4).zip(film.par_iter()).for_each(|(o, p)| {
        if p[3] <= 0.0 {
            o.copy_from_slice(&[0, 0, 0, 255]);
            return;
        }
        let c = Vec3::new(p[0], p[1], p[2]) * (k / p[3]);
        let d = match view {
            ViewTransform::AgX => agx(c, contrast),
            ViewTransform::Standard => Vec3::new(srgb_oetf(c.x), srgb_oetf(c.y), srgb_oetf(c.z)),
        };
        o[0] = (d.x * 255.0 + 0.5) as u8;
        o[1] = (d.y * 255.0 + 0.5) as u8;
        o[2] = (d.z * 255.0 + 0.5) as u8;
        o[3] = 255;
    });
    out
}

pub fn save_image(path: &std::path::Path, p: &Progress, exposure: f32, view: ViewTransform, contrast: f32, denoise: bool) -> Result<()> {
    let raw = p.film.lock().unwrap().clone();
    let film = if denoise {
        let aux = p.aux.lock().unwrap();
        denoise::denoise(p.width as usize, p.height as usize, &raw, &aux)
    } else {
        raw
    };
    let ext = path.extension().map(|e| e.to_string_lossy().to_ascii_lowercase()).unwrap_or_default();
    if ext == "exr" {
        let k = 2f32.powf(exposure);
        let data: Vec<f32> = film
            .iter()
            .flat_map(|q| {
                let n = q[3].max(1.0);
                [q[0] * k / n, q[1] * k / n, q[2] * k / n, 1.0]
            })
            .collect();
        let img = image::Rgba32FImage::from_raw(p.width, p.height, data).unwrap();
        img.save(path)?;
    } else {
        let px = tonemap_look(&film, exposure, view, contrast);
        let img = image::RgbaImage::from_raw(p.width, p.height, px).unwrap();
        img.save(path)?;
    }
    Ok(())
}
