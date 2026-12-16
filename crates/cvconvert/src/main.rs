//! blend2cv — converts Blender .blend files into ClaudeView .cvscene files.
//!
//! 1. Runs Blender in background mode (headless, no GPU) with an embedded Python
//!    exporter that dumps the *evaluated* scene (modifiers, geometry nodes,
//!    instances) to a raw intermediate file.
//! 2. Optimizes it: vertex welding, splitting of huge meshes into spatial chunks
//!    (so the viewer can cull/LOD them), vertex cache/fetch optimization, automatic
//!    LOD generation (meshoptimizer) and per-mesh BVH construction for the path tracers.
//! 3. Writes the compressed, parallel-decodable .cvscene file.

use anyhow::{bail, Context, Result};
use clap::Parser;
use cvformat::*;
use rayon::prelude::*;
use serde::Deserialize;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::Instant;

const EXPORTER: &str = include_str!("../../../python/export_blend.py");

#[derive(Parser, Debug)]
#[command(name = "blend2cv", version, about = "Convert .blend -> .cvscene (ClaudeView)")]
struct Args {
    /// Input .blend file (opens a file dialog if omitted)
    input: Option<PathBuf>,
    /// Output .cvscene (default: next to the input)
    #[arg(short, long)]
    output: Option<PathBuf>,
    /// Path to blender executable (auto-detected otherwise)
    #[arg(long, env = "BLENDER")]
    blender: Option<PathBuf>,
    /// Max texture size (textures are downscaled to this)
    #[arg(long, default_value_t = 2048)]
    max_tex: u32,
    /// Meshes with more triangles than this are split into spatial chunks
    #[arg(long, default_value_t = 65536)]
    chunk_tris: usize,
    /// Do not generate LODs
    #[arg(long)]
    no_lod: bool,
    /// Keep the intermediate raw files
    #[arg(long)]
    keep_raw: bool,
    /// Start Blender with factory settings (ignores user add-ons)
    #[arg(long)]
    factory_startup: bool,
    /// Only re-run the optimizer on an existing <output>.raw.json/.raw.bin
    #[arg(long)]
    from_raw: bool,
}

fn main() {
    let interactive = std::env::args().len() == 1;
    let code = match run(interactive) {
        Ok(()) => 0,
        Err(e) => {
            eprintln!("\n[blend2cv] ERROR: {e:#}");
            1
        }
    };
    if interactive {
        println!("\nPulsa Enter para salir...");
        let _ = std::io::stdin().read_line(&mut String::new());
    }
    std::process::exit(code);
}

fn run(interactive: bool) -> Result<()> {
    let mut args = Args::parse();
    if args.input.is_none() {
        args.input = rfd::FileDialog::new()
            .set_title("Selecciona el archivo .blend a convertir")
            .add_filter("Blender", &["blend"])
            .pick_file();
        if args.input.is_none() {
            bail!("no se seleccionó ningún archivo");
        }
        if interactive && args.output.is_none() {
            let inp = args.input.as_ref().unwrap();
            args.output = rfd::FileDialog::new()
                .set_title("Guardar .cvscene")
                .add_filter("ClaudeView scene", &["cvscene"])
                .set_directory(inp.parent().unwrap_or(Path::new(".")))
                .set_file_name(format!("{}.cvscene", inp.file_stem().unwrap().to_string_lossy()))
                .save_file();
        }
    }
    let input = args.input.clone().unwrap();
    let output = args.output.clone().unwrap_or_else(|| input.with_extension("cvscene"));
    let prefix = output.with_extension("cvtmp");
    let t0 = Instant::now();

    if !args.from_raw {
        let blender = find_blender(args.blender.clone())?;
        println!("[blend2cv] Blender: {}", blender.display());
        println!("[blend2cv] Exportando {} (modo headless)...", input.display());
        run_blender(&blender, &input, &prefix, &args)?;
        println!("[blend2cv] Exportación de Blender: {:.1}s", t0.elapsed().as_secs_f32());
    }

    let t1 = Instant::now();
    let scene = optimize(&prefix, &args)?;
    println!("[blend2cv] Optimización: {:.1}s", t1.elapsed().as_secs_f32());

    let t2 = Instant::now();
    scene.save(&output)?;
    let size = std::fs::metadata(&output)?.len();
    println!(
        "[blend2cv] Guardado {} ({:.1} MB) en {:.1}s",
        output.display(),
        size as f64 / 1048576.0,
        t2.elapsed().as_secs_f32()
    );
    if !args.keep_raw {
        let _ = std::fs::remove_file(raw_path(&prefix, "json"));
        let _ = std::fs::remove_file(raw_path(&prefix, "bin"));
    }
    println!(
        "[blend2cv] Hecho: {} mallas, {} instancias, {:.2} M triángulos, {} materiales, {} texturas. Total {:.1}s",
        scene.meta.meshes.len(),
        scene.instances.len(),
        scene.total_triangles() as f64 / 1e6,
        scene.meta.materials.len(),
        scene.meta.textures.len(),
        t0.elapsed().as_secs_f32()
    );
    Ok(())
}

fn raw_path(prefix: &Path, ext: &str) -> PathBuf {
    let mut s = prefix.as_os_str().to_owned();
    s.push(format!(".raw.{ext}"));
    PathBuf::from(s)
}

// ---------------------------------------------------------------------------
// Blender discovery / execution
// ---------------------------------------------------------------------------

fn find_blender(explicit: Option<PathBuf>) -> Result<PathBuf> {
    if let Some(p) = explicit {
        if p.exists() {
            return Ok(p);
        }
        bail!("blender no encontrado en {}", p.display());
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if cfg!(windows) {
        for root in [r"C:\Program Files\Blender Foundation", r"C:\Program Files (x86)\Blender Foundation"] {
            if let Ok(rd) = std::fs::read_dir(root) {
                let mut dirs: Vec<PathBuf> = rd.flatten().map(|e| e.path()).collect();
                // Highest version first ("Blender 5.3" > "Blender 4.2").
                dirs.sort_by_key(|p| {
                    let s = p.file_name().unwrap().to_string_lossy().to_string();
                    let nums: Vec<u32> = s
                        .split(|c: char| !c.is_ascii_digit())
                        .filter_map(|x| x.parse().ok())
                        .collect();
                    std::cmp::Reverse(nums)
                });
                candidates.extend(dirs.into_iter().map(|d| d.join("blender.exe")));
            }
        }
        candidates.push(PathBuf::from(r"C:\Program Files (x86)\Steam\steamapps\common\Blender\blender.exe"));
        candidates.push(PathBuf::from(r"C:\Program Files\Steam\steamapps\common\Blender\blender.exe"));
    } else if cfg!(target_os = "macos") {
        candidates.push("/Applications/Blender.app/Contents/MacOS/Blender".into());
    } else {
        candidates.extend(["/usr/bin/blender", "/usr/local/bin/blender", "/snap/bin/blender"].map(PathBuf::from));
    }
    if let Some(path) = std::env::var_os("PATH") {
        for dir in std::env::split_paths(&path) {
            candidates.push(dir.join(if cfg!(windows) { "blender.exe" } else { "blender" }));
        }
    }
    candidates
        .into_iter()
        .find(|p| p.exists())
        .context("no se encontró Blender. Usa --blender <ruta> o la variable BLENDER")
}

fn run_blender(blender: &Path, input: &Path, prefix: &Path, args: &Args) -> Result<()> {
    let script = std::env::temp_dir().join(format!("cv_export_{}.py", std::process::id()));
    std::fs::write(&script, EXPORTER)?;
    let mut cmd = Command::new(blender);
    if args.factory_startup {
        cmd.arg("--factory-startup");
    }
    cmd.arg("-noaudio")
        .arg("-b")
        .arg(input)
        .args(["--python-exit-code", "3", "--python"])
        .arg(&script)
        .arg("--")
        .arg("--out")
        .arg(prefix)
        .arg("--max-tex")
        .arg(args.max_tex.to_string())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit());
    let mut child = cmd.spawn().context("no se pudo lanzar Blender")?;
    let out = child.stdout.take().unwrap();
    let mut last_stage = String::new();
    let mut errors = Vec::new();
    for line in BufReader::new(out).lines() {
        let line = line.unwrap_or_default();
        if let Some(rest) = line.strip_prefix("CVPROGRESS ") {
            let p: Vec<&str> = rest.split_whitespace().collect();
            let stage = p.first().copied().unwrap_or("");
            let i = p.get(1).copied().unwrap_or("0");
            let t = p.get(3).copied().unwrap_or("0");
            if stage != last_stage || stage == "instances" || stage == "objects" {
                println!("  [{t:>6}s] {stage} {i}");
                last_stage = stage.to_string();
            }
        } else if let Some(rest) = line.strip_prefix("CVDONE ") {
            println!("  Blender: {rest}");
        } else if let Some(rest) = line.strip_prefix("CVWARN ") {
            println!("  aviso: {rest}");
        } else if let Some(rest) = line.strip_prefix("CVERROR ") {
            errors.push(rest.to_string());
        } else if line.contains("Error") || line.contains("Traceback") {
            println!("  blender: {line}");
        }
    }
    let status = child.wait()?;
    let _ = std::fs::remove_file(&script);
    if !status.success() {
        bail!("Blender terminó con error ({status}) {}", errors.join("; "));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Raw intermediate format
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct RawDoc {
    source: String,
    blender: String,
    meshes: Vec<RawMesh>,
    instances: RawInstances,
    object_names: Vec<String>,
    materials: Vec<Material>,
    textures: Vec<TextureMeta>,
    lights: Vec<Light>,
    camera: Option<Camera>,
    world: World,
    render: RenderSettings,
}

#[derive(Deserialize)]
struct RawMesh {
    name: String,
    vertex_count: usize,
    loop_count: usize,
    tri_count: usize,
    co: usize,
    loop_vert: usize,
    normals: usize,
    uv: Option<usize>,
    tri_loops: usize,
    tri_mat: usize,
}

#[derive(Deserialize)]
struct RawInstances {
    count: usize,
    matrices: usize,
    mesh_ids: usize,
    name_ids: usize,
}

fn read_vec<T: bytemuck::Pod>(bin: &[u8], off: usize, count: usize) -> Vec<T> {
    let bytes = &bin[off..off + count * std::mem::size_of::<T>()];
    bytemuck::pod_collect_to_vec(bytes)
}

// ---------------------------------------------------------------------------
// Optimization
// ---------------------------------------------------------------------------

struct Piece {
    name: String,
    vertices: Vec<Vertex>,
    /// lods[l] = list of (indices, material)
    lods: Vec<(Vec<(Vec<u32>, u32)>, f32)>,
    nodes: Vec<BvhNode>,
    /// Triangles in BVH order, local vertex indices.
    tris: Vec<TriRef>,
    aabb: ([f32; 3], [f32; 3]),
}

fn optimize(prefix: &Path, args: &Args) -> Result<Scene> {
    let json = std::fs::read(raw_path(prefix, "json")).context("leer raw.json")?;
    let doc: RawDoc = serde_json::from_slice(&json).context("parsear raw.json")?;
    let file = std::fs::File::open(raw_path(prefix, "bin")).context("abrir raw.bin")?;
    let map = unsafe { memmap2::Mmap::map(&file)? };
    let bin: &[u8] = &map;

    println!(
        "[blend2cv] Optimizando {} mallas únicas ({:.2} M triángulos únicos)...",
        doc.meshes.len(),
        doc.meshes.iter().map(|m| m.tri_count).sum::<usize>() as f64 / 1e6
    );
    let done = std::sync::atomic::AtomicUsize::new(0);
    let total = doc.meshes.len();
    // Process meshes in parallel; each produces 1..n pieces.
    let pieces: Vec<Vec<Piece>> = doc
        .meshes
        .par_iter()
        .map(|m| {
            let r = process_mesh(m, bin, args);
            let d = done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if d % 500 == 0 || m.tri_count > 500_000 {
                println!("  mallas {d}/{total}");
            }
            r
        })
        .collect();

    // Assemble global buffers.
    let mut scene = Scene::default();
    let mut mesh_map: Vec<Vec<u32>> = Vec::with_capacity(pieces.len());
    for group in pieces {
        let mut ids = Vec::new();
        for p in group {
            let vertex_offset = scene.vertices.len() as u64;
            let node_offset = scene.bvh_nodes.len() as u32;
            let tri_offset = scene.tris.len() as u32;
            scene.vertices.extend_from_slice(&p.vertices);
            let mut lods = Vec::new();
            for (subs, err) in &p.lods {
                let mut submeshes = Vec::new();
                for (idx, mat) in subs {
                    submeshes.push(Submesh {
                        index_offset: scene.indices.len() as u64,
                        index_count: idx.len() as u32,
                        material: *mat,
                    });
                    scene.indices.extend_from_slice(idx);
                }
                lods.push(Lod { submeshes, error: *err });
            }
            scene.bvh_nodes.extend(p.nodes.iter().map(|n| {
                let mut n = *n;
                n.left_first += if n.count > 0 { tri_offset } else { node_offset };
                n
            }));
            let vo = vertex_offset as u32;
            scene.tris.extend(p.tris.iter().map(|t| TriRef {
                v: [t.v[0] + vo, t.v[1] + vo, t.v[2] + vo],
                material: t.material,
            }));
            ids.push(scene.meta.meshes.len() as u32);
            scene.meta.meshes.push(MeshMeta {
                name: p.name,
                vertex_offset,
                vertex_count: p.vertices.len() as u32,
                lods,
                aabb_min: p.aabb.0,
                aabb_max: p.aabb.1,
                bvh_root: node_offset,
                bvh_count: p.nodes.len() as u32,
                tri_offset: tri_offset as u64,
                tri_count: p.tris.len() as u32,
            });
        }
        mesh_map.push(ids);
    }

    // Instances
    let ri = &doc.instances;
    let mats: Vec<f32> = if ri.count > 0 { read_vec(bin, ri.matrices, ri.count * 12) } else { vec![] };
    let mids: Vec<i32> = if ri.count > 0 { read_vec(bin, ri.mesh_ids, ri.count) } else { vec![] };
    let nids: Vec<i32> = if ri.count > 0 { read_vec(bin, ri.name_ids, ri.count) } else { vec![] };
    let mut bmin = [f32::MAX; 3];
    let mut bmax = [f32::MIN; 3];
    for i in 0..ri.count {
        let mut xform = [0f32; 12];
        xform.copy_from_slice(&mats[i * 12..i * 12 + 12]);
        for &mesh in &mesh_map[mids[i] as usize] {
            let mm = &scene.meta.meshes[mesh as usize];
            let (lo, hi) = xform_aabb(&xform, mm.aabb_min, mm.aabb_max);
            for k in 0..3 {
                bmin[k] = bmin[k].min(lo[k]);
                bmax[k] = bmax[k].max(hi[k]);
            }
            scene.instances.push(Instance { xform, mesh, name: nids[i] as u32, flags: 0, _pad: 0 });
        }
    }
    if scene.instances.is_empty() {
        bmin = [-1.0; 3];
        bmax = [1.0; 3];
    }

    // Textures: repack into TEXL.
    let tex_bytes: usize = doc.textures.iter().map(|t| (t.size as usize + 3) & !3).sum();
    let mut texels = vec![0u32; tex_bytes / 4];
    let mut textures = doc.textures.clone();
    {
        let dst: &mut [u8] = bytemuck::cast_slice_mut(&mut texels);
        let mut pos = 0usize;
        for t in &mut textures {
            let s = t.size as usize;
            dst[pos..pos + s].copy_from_slice(&bin[t.offset as usize..t.offset as usize + s]);
            t.offset = pos as u64;
            pos += (s + 3) & !3;
        }
    }
    scene.texels = texels;

    scene.meta.generator = format!("blend2cv {} (Blender {})", env!("CARGO_PKG_VERSION"), doc.blender);
    scene.meta.source = doc.source;
    scene.meta.materials = if doc.materials.is_empty() { vec![Material::default()] } else { doc.materials };
    scene.meta.textures = textures;
    scene.meta.lights = doc.lights;
    scene.meta.camera = doc.camera;
    scene.meta.world = doc.world;
    scene.meta.render = doc.render;
    scene.meta.object_names = doc.object_names;
    scene.meta.bounds_min = bmin;
    scene.meta.bounds_max = bmax;
    Ok(scene)
}

fn process_mesh(m: &RawMesh, bin: &[u8], args: &Args) -> Vec<Piece> {
    let co: Vec<[f32; 3]> = read_vec(bin, m.co, m.vertex_count * 3)
        .chunks_exact(3)
        .map(|c: &[f32]| [c[0], c[1], c[2]])
        .collect();
    let loop_vert: Vec<i32> = read_vec(bin, m.loop_vert, m.loop_count);
    let normals: Vec<f32> = read_vec(bin, m.normals, m.loop_count * 3);
    let uvs: Option<Vec<f32>> = m.uv.map(|o| read_vec(bin, o, m.loop_count * 2));
    let tri_loops: Vec<u32> = read_vec::<i32>(bin, m.tri_loops, m.tri_count * 3)
        .into_iter()
        .map(|x| x as u32)
        .collect();
    let tri_mat: Vec<i32> = read_vec(bin, m.tri_mat, m.tri_count);

    // Per-corner vertices, then weld identical ones.
    let loopverts: Vec<Vertex> = (0..m.loop_count)
        .map(|l| {
            let v = (loop_vert[l].max(0) as usize).min(co.len() - 1);
            let n = [normals[l * 3], normals[l * 3 + 1], normals[l * 3 + 2]];
            let uv = uvs.as_ref().map(|u| [u[l * 2], u[l * 2 + 1]]).unwrap_or([0.0, 0.0]);
            Vertex { pos: co[v], normal: oct_encode(n), uv }
        })
        .collect();
    drop(co);
    let (count, remap) = meshopt::generate_vertex_remap(&loopverts, Some(&tri_loops));
    let indices = meshopt::remap_index_buffer(Some(&tri_loops), count, &remap);
    let verts = meshopt::remap_vertex_buffer(&loopverts, count, &remap);
    drop(loopverts);

    // Drop degenerate triangles (same index twice).
    let mut tris: Vec<([u32; 3], u32)> = Vec::with_capacity(m.tri_count);
    for t in 0..m.tri_count {
        let a = [indices[t * 3], indices[t * 3 + 1], indices[t * 3 + 2]];
        if a[0] != a[1] && a[1] != a[2] && a[0] != a[2] {
            tris.push((a, tri_mat[t].max(0) as u32));
        }
    }
    if tris.is_empty() {
        return vec![];
    }

    let groups = if tris.len() > args.chunk_tris {
        split_spatial(&verts, tris, args.chunk_tris)
    } else {
        vec![tris]
    };
    let n_groups = groups.len();
    groups
        .into_par_iter()
        .enumerate()
        .map(|(gi, g)| {
            let name = if n_groups > 1 { format!("{}.chunk{gi}", m.name) } else { m.name.clone() };
            build_piece(name, &verts, g, args)
        })
        .collect()
}

/// Recursive median split of triangles by centroid along the longest axis.
fn split_spatial(verts: &[Vertex], tris: Vec<([u32; 3], u32)>, max: usize) -> Vec<Vec<([u32; 3], u32)>> {
    if tris.len() <= max {
        return vec![tris];
    }
    let cent = |t: &([u32; 3], u32)| {
        let a = verts[t.0[0] as usize].pos;
        let b = verts[t.0[1] as usize].pos;
        let c = verts[t.0[2] as usize].pos;
        [a[0] + b[0] + c[0], a[1] + b[1] + c[1], a[2] + b[2] + c[2]]
    };
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for t in &tris {
        let c = cent(t);
        for k in 0..3 {
            lo[k] = lo[k].min(c[k]);
            hi[k] = hi[k].max(c[k]);
        }
    }
    let axis = (0..3).max_by(|&a, &b| (hi[a] - lo[a]).total_cmp(&(hi[b] - lo[b]))).unwrap();
    let mut tris = tris;
    let mid = tris.len() / 2;
    tris.select_nth_unstable_by(mid, |a, b| cent(a)[axis].total_cmp(&cent(b)[axis]));
    let right = tris.split_off(mid);
    let (mut l, r) = rayon::join(|| split_spatial(verts, tris, max), || split_spatial(verts, right, max));
    l.extend(r);
    l
}

fn build_piece(name: String, all_verts: &[Vertex], tris: Vec<([u32; 3], u32)>, args: &Args) -> Piece {
    // Compact the vertex set to what this piece references.
    let mut used: Vec<u32> = tris.iter().flat_map(|t| t.0).collect();
    used.sort_unstable();
    used.dedup();
    let local = |v: u32| used.binary_search(&v).unwrap() as u32;
    let verts: Vec<Vertex> = used.iter().map(|&v| all_verts[v as usize]).collect();
    let mut tris: Vec<([u32; 3], u32)> =
        tris.into_iter().map(|(t, mt)| ([local(t[0]), local(t[1]), local(t[2])], mt)).collect();
    tris.sort_by_key(|t| t.1);

    // Group by material and optimize for the post-transform vertex cache.
    let mut groups: Vec<(Vec<u32>, u32)> = Vec::new();
    for t in &tris {
        if groups.last().map(|g| g.1) != Some(t.1) {
            groups.push((Vec::new(), t.1));
        }
        groups.last_mut().unwrap().0.extend_from_slice(&t.0);
    }
    drop(tris);
    let nv = verts.len();
    for g in &mut groups {
        g.0 = meshopt::optimize_vertex_cache(&g.0, nv);
    }
    // Vertex fetch optimization over all groups at once.
    let mut all: Vec<u32> = groups.iter().flat_map(|g| g.0.iter().copied()).collect();
    let verts = meshopt::optimize_vertex_fetch(&mut all, &verts);
    let mut pos = 0;
    for g in &mut groups {
        let n = g.0.len();
        g.0.copy_from_slice(&all[pos..pos + n]);
        pos += n;
    }
    drop(all);

    let tri_total: usize = groups.iter().map(|g| g.0.len() / 3).sum();
    let mut lods = vec![(groups.clone(), 0.0f32)];
    if !args.no_lod && tri_total >= 512 {
        let adapter = meshopt::VertexDataAdapter::new(bytemuck::cast_slice(&verts), 24, 0).unwrap();
        let mut prev = tri_total * 3;
        for (ratio, max_err) in [(0.5f32, 0.01f32), (0.2, 0.03), (0.06, 0.1)] {
            let mut lod = Vec::new();
            let mut lod_err = 0.0f32;
            let mut count = 0;
            for (idx, mt) in &groups {
                let target = (((idx.len() / 3) as f32 * ratio) as usize).max(1) * 3;
                let mut err = 0.0f32;
                let opts = meshopt::SimplifyOptions::LockBorder
                    | if groups.len() > 1 { meshopt::SimplifyOptions::Sparse } else { meshopt::SimplifyOptions::None };
                let s = meshopt::simplify(idx, &adapter, target, max_err, opts, Some(&mut err));
                let s = if s.is_empty() { s } else { meshopt::optimize_vertex_cache(&s, nv) };
                lod_err = lod_err.max(err);
                count += s.len();
                if !s.is_empty() {
                    lod.push((s, *mt));
                }
            }
            if count == 0 || count as f32 > prev as f32 * 0.8 {
                break;
            }
            prev = count;
            lods.push((lod, lod_err));
        }
    }

    // BVH over LOD0 triangles.
    let positions: Vec<[f32; 3]> = verts.iter().map(|v| v.pos).collect();
    let mut flat: Vec<[u32; 3]> = Vec::with_capacity(tri_total);
    let mut fmat: Vec<u32> = Vec::with_capacity(tri_total);
    for (idx, mt) in &groups {
        for t in idx.chunks_exact(3) {
            flat.push([t[0], t[1], t[2]]);
            fmat.push(*mt);
        }
    }
    let (nodes, order) = bvh::build_triangles(&positions, &flat, 4);
    let tris: Vec<TriRef> = order
        .iter()
        .map(|&i| TriRef { v: flat[i as usize], material: fmat[i as usize] })
        .collect();
    let mut lo = [f32::MAX; 3];
    let mut hi = [f32::MIN; 3];
    for p in &positions {
        for k in 0..3 {
            lo[k] = lo[k].min(p[k]);
            hi[k] = hi[k].max(p[k]);
        }
    }
    Piece { name, vertices: verts, lods, nodes, tris, aabb: (lo, hi) }
}
