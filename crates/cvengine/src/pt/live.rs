//! Live ("Rendered" viewport) path tracing, like Cycles in Blender's viewport.
//!
//! Persistent worker threads (one per selected GPU, Vulkan or CUDA, mixed allowed)
//! progressively path-trace whatever the viewport camera is looking at. Each camera
//! change bumps a generation counter: workers switch to the new view after their
//! current tile (a few ms) and the image restarts at low sample counts, so you can
//! fly through the whole scene and see it rendered.

use super::{make_tracer, DeviceSpec, GpuParams, TraceData};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

const TILE: u32 = 128;

/// Samples added per pass: quick first feedback, then bigger passes.
fn pass_count(p: u32) -> u32 {
    match p {
        0 | 1 => 1,
        2 => 2,
        3 => 4,
        4 => 8,
        _ => 16,
    }
}

fn pass_start(p: u32) -> u32 {
    (0..p).map(pass_count).sum()
}

struct View {
    gen: u64,
    params: GpuParams,
    w: u32,
    h: u32,
    tiles: Vec<[u32; 4]>,
    max_samples: u32,
    pass: u32,
    next_tile: usize,
}

pub struct Film {
    pub gen: u64,
    pub w: u32,
    pub h: u32,
    /// rgb sum + sample count per pixel
    pub px: Vec<[f32; 4]>,
    /// Denoiser guides, 2 per pixel.
    pub aux: Vec<[f32; 4]>,
    pub tiles_done: usize,
    pub tiles_per_pass: usize,
    pub sample_px: u64,
    pub started: Instant,
}

impl Film {
    pub fn avg_samples(&self) -> f32 {
        self.sample_px as f32 / (self.w as f32 * self.h as f32).max(1.0)
    }
    /// True once at least one complete pass covers the whole image.
    pub fn covered(&self) -> bool {
        self.tiles_done >= self.tiles_per_pass
    }
}

pub struct Shared {
    data: TraceData,
    view: Mutex<View>,
    pub film: Mutex<Film>,
    pub stop: AtomicBool,
    pub pause: AtomicBool,
    pub version: AtomicU64,
    pub ready: AtomicUsize,
    pub errors: Mutex<Vec<String>>,
}

struct Job {
    gen: u64,
    params: GpuParams,
    tile: [u32; 4],
    start: u32,
    count: u32,
}

impl Shared {
    fn next_job(&self) -> Option<Job> {
        let mut v = self.view.lock().unwrap();
        if v.tiles.is_empty() || pass_start(v.pass) >= v.max_samples {
            return None;
        }
        let tile = v.tiles[v.next_tile];
        let pass = v.pass;
        v.next_tile += 1;
        if v.next_tile == v.tiles.len() {
            v.next_tile = 0;
            v.pass += 1;
        }
        let start = pass_start(pass);
        Some(Job { gen: v.gen, params: v.params, tile, start, count: pass_count(pass).min(v.max_samples - start) })
    }
}

pub struct LiveRender {
    pub shared: Arc<Shared>,
    pub devices: Vec<DeviceSpec>,
    handles: Vec<std::thread::JoinHandle<()>>,
}

impl LiveRender {
    pub fn start(data: TraceData, devices: Vec<DeviceSpec>) -> LiveRender {
        let shared = Arc::new(Shared {
            data,
            view: Mutex::new(View {
                gen: 0,
                params: GpuParams::default(),
                w: 0,
                h: 0,
                tiles: Vec::new(),
                max_samples: 0,
                pass: 0,
                next_tile: 0,
            }),
            film: Mutex::new(Film {
                gen: 0,
                w: 0,
                h: 0,
                px: Vec::new(),
                aux: Vec::new(),
                tiles_done: 0,
                tiles_per_pass: 1,
                sample_px: 0,
                started: Instant::now(),
            }),
            stop: AtomicBool::new(false),
            pause: AtomicBool::new(false),
            version: AtomicU64::new(0),
            ready: AtomicUsize::new(0),
            errors: Mutex::new(Vec::new()),
        });
        let handles = devices
            .iter()
            .map(|&dev| {
                let sh = shared.clone();
                std::thread::spawn(move || {
                    if let Err(e) = worker(&sh, dev) {
                        sh.errors.lock().unwrap().push(format!("{} GPU {}: {e:#}", dev.backend.name(), dev.gpu));
                    }
                })
            })
            .collect();
        LiveRender { shared, devices, handles }
    }

    /// Sets the view to render. Restarts accumulation only if something changed.
    pub fn set_view(&self, params: GpuParams, w: u32, h: u32, max_samples: u32) {
        let mut v = self.shared.view.lock().unwrap();
        let same = v.w == w && v.h == h && bytemuck::bytes_of(&v.params) == bytemuck::bytes_of(&params);
        if same {
            if max_samples != v.max_samples {
                v.max_samples = max_samples;
            }
            return;
        }
        v.gen += 1;
        v.params = params;
        v.w = w;
        v.h = h;
        v.max_samples = max_samples;
        v.pass = 0;
        v.next_tile = 0;
        v.tiles.clear();
        for ty in (0..h).step_by(TILE as usize) {
            for tx in (0..w).step_by(TILE as usize) {
                v.tiles.push([tx, ty, TILE.min(w - tx), TILE.min(h - ty)]);
            }
        }
        // Center-out, so the middle of the screen sharpens first.
        let (cx, cy) = (w as f32 * 0.5, h as f32 * 0.5);
        let d = |t: &[u32; 4]| (t[0] as f32 + t[2] as f32 * 0.5 - cx).powi(2) + (t[1] as f32 + t[3] as f32 * 0.5 - cy).powi(2);
        v.tiles.sort_by(|a, b| d(a).total_cmp(&d(b)));
        let mut f = self.shared.film.lock().unwrap();
        f.gen = v.gen;
        f.w = w;
        f.h = h;
        f.px.clear();
        f.px.resize((w * h) as usize, [0.0; 4]);
        f.aux.clear();
        f.aux.resize((w * h * 2) as usize, [0.0; 4]);
        f.tiles_done = 0;
        f.tiles_per_pass = v.tiles.len().max(1);
        f.sample_px = 0;
        f.started = Instant::now();
        self.shared.version.fetch_add(1, Ordering::Relaxed);
    }

    pub fn params_for(&self, cfg: &super::RenderConfig) -> GpuParams {
        self.shared.data.params_for(cfg)
    }
}

impl Drop for LiveRender {
    fn drop(&mut self) {
        self.shared.stop.store(true, Ordering::Relaxed);
        for h in self.handles.drain(..) {
            let _ = h.join();
        }
    }
}

fn worker(sh: &Shared, dev: DeviceSpec) -> anyhow::Result<()> {
    let mut tracer = make_tracer(dev, &sh.data, TILE)?;
    sh.ready.fetch_add(1, Ordering::Relaxed);
    let mut cur_gen = u64::MAX;
    while !sh.stop.load(Ordering::Relaxed) {
        if sh.pause.load(Ordering::Relaxed) {
            std::thread::sleep(Duration::from_millis(15));
            continue;
        }
        let Some(job) = sh.next_job() else {
            std::thread::sleep(Duration::from_millis(5));
            continue;
        };
        if job.gen != cur_gen {
            tracer.set_params(&job.params);
            cur_gen = job.gen;
        }
        let (acc, aux) = tracer.render_batch(job.tile, job.start, job.count, true)?;
        let mut f = sh.film.lock().unwrap();
        if f.gen != job.gen {
            continue; // the camera moved meanwhile: drop this stale tile
        }
        let t = job.tile;
        let w = f.w as usize;
        for y in 0..t[3] as usize {
            let row = (t[1] as usize + y) * w + t[0] as usize;
            for x in 0..t[2] as usize {
                let a = acc[y * t[2] as usize + x];
                let p = &mut f.px[row + x];
                p[0] += a[0];
                p[1] += a[1];
                p[2] += a[2];
                p[3] += a[3];
                for k in 0..2 {
                    let b = aux[(y * t[2] as usize + x) * 2 + k];
                    let q = &mut f.aux[(row + x) * 2 + k];
                    q[0] += b[0];
                    q[1] += b[1];
                    q[2] += b[2];
                    q[3] += b[3];
                }
            }
        }
        f.tiles_done += 1;
        f.sample_px += job.count as u64 * t[2] as u64 * t[3] as u64;
        drop(f);
        sh.version.fetch_add(1, Ordering::Relaxed);
    }
    Ok(())
}
