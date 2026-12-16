//! ClaudeView — lightweight viewer for huge scenes (Vulkan) with a multi-GPU
//! Vulkan/CUDA path tracer for final renders.

mod app;
mod camera;
mod pick;
mod pt;
mod viewport;
mod vk;

use anyhow::{bail, Context, Result};
use clap::{Args, Parser, Subcommand};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Parser)]
#[command(name = "claudeview", version, about = "ClaudeView: Vulkan scene viewer + Vulkan/CUDA multi-GPU path tracer")]
struct Cli {
    #[command(subcommand)]
    cmd: Option<Cmd>,
}

#[derive(Subcommand)]
enum Cmd {
    /// Open the interactive viewer (or render a viewport snapshot with --headless)
    View(ViewArgs),
    /// Path-trace the scene (F12) without opening a window
    Render(RenderArgs),
    /// List GPUs (Vulkan and CUDA)
    Devices,
    /// Print scene information (use --json for the full metadata)
    Info {
        file: PathBuf,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Args, Clone, Default)]
pub struct ViewArgs {
    /// .cvscene file (or .blend: converted automatically with blend2cv)
    pub file: Option<PathBuf>,
    /// GPU index for the viewport (default: the one with most VRAM)
    #[arg(long)]
    pub gpu: Option<usize>,
    /// No window: render one viewport frame to --screenshot
    #[arg(long)]
    pub headless: bool,
    /// Output image for --headless
    #[arg(long, default_value = "viewport.png")]
    pub screenshot: PathBuf,
    /// Size for --headless, e.g. 1920x1080
    #[arg(long, default_value = "1920x1080")]
    pub size: String,
    /// Shading: solid | material | wire
    #[arg(long, default_value = "solid")]
    pub shading: String,
    /// Start from the scene camera instead of framing the whole scene
    #[arg(long)]
    pub scene_camera: bool,
    /// Disable vsync
    #[arg(long)]
    pub no_vsync: bool,
    /// GPUs for F12 and the live viewport render, e.g. "cuda:1" or "vulkan:0,cuda:1"
    #[arg(long)]
    pub render_devices: Option<String>,
}

#[derive(Args)]
struct RenderArgs {
    /// .cvscene file
    file: PathBuf,
    /// Output image (.png or .exr)
    #[arg(short, long, default_value = "render.png")]
    out: PathBuf,
    /// Devices, e.g. "cuda:0,cuda:1", "vulkan:1" or mixed "vulkan:0,cuda:1"
    #[arg(long)]
    devices: Option<String>,
    /// Backend used with --gpus: vulkan | cuda
    #[arg(long, default_value = "vulkan")]
    backend: String,
    /// GPU indices used with --backend, e.g. "0,1"
    #[arg(long)]
    gpus: Option<String>,
    /// Samples per pixel (default: scene setting)
    #[arg(long)]
    spp: Option<u32>,
    #[arg(long)]
    width: Option<u32>,
    #[arg(long)]
    height: Option<u32>,
    /// Max bounces (default: scene setting)
    #[arg(long)]
    bounces: Option<u32>,
    /// Indirect light clamp
    #[arg(long, default_value_t = 10.0)]
    clamp: f32,
    /// View transform: agx | standard
    #[arg(long, default_value = "agx")]
    view: String,
    /// Tile size in pixels
    #[arg(long, default_value_t = 256)]
    tile: u32,
    /// Disable the denoiser
    #[arg(long)]
    no_denoise: bool,
}

fn main() {
    // Double-clicking a .cvscene/.blend passes it as the first argument.
    let mut args: Vec<String> = std::env::args().collect();
    if args.len() >= 2 && !["view", "render", "devices", "info", "help", "-h", "--help", "-V", "--version"].contains(&args[1].as_str()) {
        args.insert(1, "view".into());
    }
    let cli = Cli::parse_from(args);
    let res = match cli.cmd {
        None => app::run(ViewArgs::default()),
        Some(Cmd::View(v)) if v.headless => headless_view(v),
        Some(Cmd::View(v)) => app::run(v),
        Some(Cmd::Render(r)) => render_cli(r),
        Some(Cmd::Devices) => devices(),
        Some(Cmd::Info { file, json }) => info(&file, json),
    };
    if let Err(e) = res {
        eprintln!("error: {e:#}");
        std::process::exit(1);
    }
}

pub fn load_scene(path: &Path) -> Result<cvformat::Scene> {
    let path = ensure_cvscene(path)?;
    cvformat::Scene::load(&path)
}

/// If given a .blend, converts it next to itself with blend2cv (unless up to date).
pub fn ensure_cvscene(path: &Path) -> Result<PathBuf> {
    let is_blend = path.extension().map(|e| e.eq_ignore_ascii_case("blend")).unwrap_or(false);
    if !is_blend {
        return Ok(path.to_path_buf());
    }
    let out = path.with_extension("cvscene");
    let fresh = match (std::fs::metadata(path), std::fs::metadata(&out)) {
        (Ok(a), Ok(b)) => b.modified()? >= a.modified()?,
        _ => false,
    };
    if !fresh {
        let exe = converter_exe();
        println!("Converting {} with {}...", path.display(), exe.display());
        let st = std::process::Command::new(&exe).arg(path).arg("-o").arg(&out).status().context("run blend2cv")?;
        if !st.success() {
            bail!("blend2cv failed");
        }
    }
    Ok(out)
}

pub fn converter_exe() -> PathBuf {
    let name = if cfg!(windows) { "blend2cv.exe" } else { "blend2cv" };
    std::env::current_exe().ok().and_then(|p| p.parent().map(|d| d.join(name))).filter(|p| p.exists()).unwrap_or(name.into())
}

fn parse_size(s: &str) -> Result<(u32, u32)> {
    let (w, h) = s.split_once(['x', 'X']).context("size must be WxH")?;
    Ok((w.trim().parse()?, h.trim().parse()?))
}

fn info(path: &Path, json: bool) -> Result<()> {
    let s = cvformat::Scene::load(path)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&s.meta)?);
        return Ok(());
    }
    let m = &s.meta;
    println!("{}", path.display());
    println!("  generator : {}", m.generator);
    println!("  source    : {}", m.source);
    println!("  meshes {} | instances {} | triangles {:.2} M | vertices {:.2} M", m.meshes.len(), s.instances.len(), s.total_triangles() as f64 / 1e6, s.vertices.len() as f64 / 1e6);
    println!("  materials {} | textures {} ({:.1} MB) | lights {}", m.materials.len(), m.textures.len(), s.texels.len() as f64 * 4.0 / 1048576.0, m.lights.len());
    println!("  bounds {:?} .. {:?}", m.bounds_min, m.bounds_max);
    for l in &m.lights {
        println!("  light {:<20} {:?} power {} color {:?} radius {}", l.name, l.kind, l.power, l.color, l.radius);
    }
    println!("  world {:?}", m.world);
    println!("  render {:?}", m.render);
    if let Some(c) = &m.camera {
        println!("  camera {} at {:?} fov_y {:.3}", c.name, &c.matrix[12..15], c.fov_y);
    }
    Ok(())
}

fn devices() -> Result<()> {
    println!("Vulkan GPUs:");
    match vk::list_gpus() {
        Ok(l) => {
            for g in l {
                println!("  [{}] {} ({:.1} GB) pci {:06x}", g.index, g.name, g.vram as f64 / 1073741824.0, g.pci_bus);
            }
        }
        Err(e) => println!("  unavailable: {e:#}"),
    }
    println!("CUDA GPUs:");
    match pt::cuda_ffi::devices() {
        Ok(l) => {
            for d in l {
                println!("  [{}] {} ({:.1} GB) pci {:06x}", d.index, d.name, d.vram as f64 / 1073741824.0, d.pci);
            }
        }
        Err(e) => println!("  unavailable: {e:#}"),
    }
    Ok(())
}

fn render_cli(a: RenderArgs) -> Result<()> {
    let t0 = Instant::now();
    let scene = Arc::new(load_scene(&a.file)?);
    println!(
        "Loaded {} in {:.2}s: {} instances, {:.2} M triangles",
        a.file.display(),
        t0.elapsed().as_secs_f32(),
        scene.instances.len(),
        scene.total_triangles() as f64 / 1e6
    );
    let backend = match a.backend.to_ascii_lowercase().as_str() {
        "cuda" => pt::Backend::Cuda,
        _ => pt::Backend::Vulkan,
    };
    let devices = match (&a.devices, &a.gpus) {
        (Some(d), _) => pt::parse_devices(d, backend)?,
        (None, Some(g)) => pt::parse_devices(g, backend)?,
        (None, None) => pt::parse_devices("0", backend)?,
    };
    let rs = &scene.meta.render;
    let scene_look = rs.look.clone();
    let width = a.width.unwrap_or(rs.width.max(16));
    let height = a.height.unwrap_or(if a.width.is_some() && a.height.is_none() {
        (width as f32 * rs.height as f32 / rs.width.max(1) as f32) as u32
    } else {
        rs.height.max(16)
    });
    let camera = match &scene.meta.camera {
        Some(c) => pt::CameraDesc::from_scene(c),
        None => {
            let mut cam = camera::OrbitCamera::default();
            cam.frame(glam::Vec3::from(scene.meta.bounds_min), glam::Vec3::from(scene.meta.bounds_max));
            cam.desc(width as f32 / height as f32)
        }
    };
    let cfg = pt::RenderConfig {
        width,
        height,
        spp: a.spp.unwrap_or(rs.samples.clamp(1, 4096)),
        max_bounces: a.bounces.unwrap_or(rs.max_bounces.clamp(1, 64)),
        clamp: a.clamp,
        exposure: rs.exposure,
        view: if a.view.eq_ignore_ascii_case("standard") { pt::ViewTransform::Standard } else { pt::ViewTransform::AgX },
        devices: devices.clone(),
        camera,
        tile: a.tile,
    };
    println!(
        "Rendering {}x{} @ {} spp, {} bounces on {}",
        cfg.width,
        cfg.height,
        cfg.spp,
        cfg.max_bounces,
        devices.iter().map(|d| format!("{}:{}", d.backend.name(), d.gpu)).collect::<Vec<_>>().join(", ")
    );
    let t1 = Instant::now();
    let job = pt::RenderJob::start(scene, cfg.clone())?;
    let p = job.progress.clone();
    while !p.done() {
        std::thread::sleep(std::time::Duration::from_millis(1000));
        print!(
            "\r  {:5.1}%  tiles {}/{}  {:.1}s   ",
            p.fraction() * 100.0,
            p.tiles_done.load(std::sync::atomic::Ordering::Relaxed),
            p.tiles_total,
            t1.elapsed().as_secs_f32()
        );
        use std::io::Write;
        let _ = std::io::stdout().flush();
    }
    let p = job.wait();
    println!();
    for l in p.device_log.lock().unwrap().iter() {
        println!("  {l}");
    }
    let errs = p.errors.lock().unwrap().clone();
    for e in &errs {
        eprintln!("  ERROR {e}");
    }
    if p.samples_done.load(std::sync::atomic::Ordering::Relaxed) < p.samples_total {
        bail!("render incomplete");
    }
    let contrast = pt::look_contrast(&scene_look);
    pt::save_image(&a.out, &p, cfg.exposure, cfg.view, contrast, !a.no_denoise)?;
    println!("Saved {} (render {:.2}s)", a.out.display(), p.elapsed());
    Ok(())
}

fn headless_view(v: ViewArgs) -> Result<()> {
    let file = v.file.clone().context("no scene file given")?;
    let (w, h) = parse_size(&v.size)?;
    let t0 = Instant::now();
    let scene = Arc::new(load_scene(&file)?);
    let t_load = t0.elapsed().as_secs_f32();
    let (mut ctx, _) = vk::Ctx::new(v.gpu, &[], None)?;
    println!("GPU {}: {}", ctx.info.index, ctx.info.name);
    let t1 = Instant::now();
    let mut vp = viewport::Viewport::new(&ctx)?;
    vp.load_scene(&ctx, scene.clone())?;
    let t_upload = t1.elapsed().as_secs_f32();
    let mut cam = camera::OrbitCamera::default();
    cam.frame(glam::Vec3::from(scene.meta.bounds_min), glam::Vec3::from(scene.meta.bounds_max));
    if v.scene_camera {
        if let Some(c) = &scene.meta.camera {
            cam.set_from_scene(c, w as f32 / h as f32);
        }
    }
    let settings = viewport::ViewSettings { shading: viewport::Shading::parse(&v.shading), ..Default::default() };
    let t2 = Instant::now();
    let (pixels, stats) = vp.render_offscreen(&ctx, &cam, &settings, w, h)?;
    let t_frame = t2.elapsed().as_secs_f32();
    // Time a few more frames for a steady-state number.
    let t3 = Instant::now();
    let n = 10;
    let mut cam2 = cam.clone();
    for i in 0..n {
        cam2.yaw += 0.01 * i as f32;
        vp.render_offscreen(&ctx, &cam2, &settings, w, h)?;
    }
    let t_avg = t3.elapsed().as_secs_f32() / n as f32;
    image::RgbaImage::from_raw(w, h, pixels).unwrap().save(&v.screenshot)?;
    println!(
        "load {t_load:.2}s, upload {t_upload:.2}s, first frame {:.1} ms, avg frame (incl. readback) {:.1} ms",
        t_frame * 1000.0,
        t_avg * 1000.0
    );
    println!(
        "visible instances {}/{}, drawn triangles {:.2} M (scene {:.2} M), draws {}",
        stats.visible,
        scene.instances.len(),
        stats.triangles as f64 / 1e6,
        scene.total_triangles() as f64 / 1e6,
        stats.draws
    );
    println!("Saved {}", v.screenshot.display());
    vp.destroy(&ctx);
    ctx.destroy();
    Ok(())
}
