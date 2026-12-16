//! `.cvscene` — the ClaudeView scene format.
//!
//! Layout (little endian):
//! ```text
//! [Header 32 B] magic "CVSCENE\0", version u32, chunk_count u32, chunk_table_offset u64, reserved u64
//! [chunk payloads ...] (16-byte aligned)
//! [chunk table] chunk_count x ChunkEntry (40 B)
//! ```
//! Each chunk is either stored raw or as a set of independent LZ4 blocks so that
//! decompression runs in parallel across all CPU cores.
//!
//! Chunks:
//! * `META` JSON [`SceneMeta`] (materials, lights, camera, mesh table...)
//! * `VERT` [`Vertex`] array (all meshes)
//! * `INDX` u32 indices (all meshes, all LODs, relative to the mesh's first vertex)
//! * `INST` [`Instance`] array
//! * `BVHN` [`BvhNode`] array: one BLAS per mesh, absolute indices
//! * `TRIS` [`TriRef`] array: triangles in BVH order, absolute vertex indices
//! * `TEXL` raw texel bytes for all textures

pub mod bvh;

use anyhow::{bail, Context, Result};
use bytemuck::{Pod, Zeroable};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::io::Write;
use std::path::Path;

pub const MAGIC: [u8; 8] = *b"CVSCENE\0";
pub const VERSION: u32 = 1;
const BLOCK_SIZE: usize = 32 << 20; // 32 MiB LZ4 blocks

pub const CHUNK_META: [u8; 4] = *b"META";
pub const CHUNK_VERT: [u8; 4] = *b"VERT";
pub const CHUNK_INDX: [u8; 4] = *b"INDX";
pub const CHUNK_INST: [u8; 4] = *b"INST";
pub const CHUNK_BVHN: [u8; 4] = *b"BVHN";
pub const CHUNK_TRIS: [u8; 4] = *b"TRIS";
pub const CHUNK_TEXL: [u8; 4] = *b"TEXL";

// ---------------------------------------------------------------------------
// GPU-friendly POD records
// ---------------------------------------------------------------------------

/// 24-byte vertex: position, octahedral-encoded normal (snorm16x2), uv.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable, PartialEq)]
pub struct Vertex {
    pub pos: [f32; 3],
    pub normal: [i16; 2],
    pub uv: [f32; 2],
}

/// Triangle used by the path tracers. Vertex indices are absolute.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct TriRef {
    pub v: [u32; 3],
    pub material: u32,
}

/// 32-byte BVH node. `count > 0` => leaf with primitives `[left_first, left_first+count)`,
/// otherwise interior node with children `left_first` and `left_first + 1`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct BvhNode {
    pub min: [f32; 3],
    pub left_first: u32,
    pub max: [f32; 3],
    pub count: u32,
}

/// Placed copy of a mesh. `xform` is a row-major 3x4 affine matrix.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Instance {
    pub xform: [f32; 12],
    pub mesh: u32,
    /// Index into `SceneMeta::object_names`.
    pub name: u32,
    pub flags: u32,
    pub _pad: u32,
}

pub fn oct_encode(n: [f32; 3]) -> [i16; 2] {
    let l1 = n[0].abs() + n[1].abs() + n[2].abs();
    if !(l1 > 1e-20) {
        return [0, 32767];
    }
    let (mut x, mut y) = (n[0] / l1, n[1] / l1);
    if n[2] < 0.0 {
        let ox = (1.0 - y.abs()) * if x >= 0.0 { 1.0 } else { -1.0 };
        let oy = (1.0 - x.abs()) * if y >= 0.0 { 1.0 } else { -1.0 };
        x = ox;
        y = oy;
    }
    [
        (x.clamp(-1.0, 1.0) * 32767.0).round() as i16,
        (y.clamp(-1.0, 1.0) * 32767.0).round() as i16,
    ]
}

pub fn oct_decode(e: [i16; 2]) -> [f32; 3] {
    let x = (e[0] as f32 / 32767.0).max(-1.0);
    let y = (e[1] as f32 / 32767.0).max(-1.0);
    let z = 1.0 - x.abs() - y.abs();
    let t = (-z).max(0.0);
    let x = x + if x >= 0.0 { -t } else { t };
    let y = y + if y >= 0.0 { -t } else { t };
    let l = (x * x + y * y + z * z).sqrt().max(1e-20);
    [x / l, y / l, z / l]
}

// ---------------------------------------------------------------------------
// Metadata (JSON)
// ---------------------------------------------------------------------------

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct SceneMeta {
    pub generator: String,
    pub source: String,
    pub meshes: Vec<MeshMeta>,
    pub materials: Vec<Material>,
    pub textures: Vec<TextureMeta>,
    pub lights: Vec<Light>,
    pub camera: Option<Camera>,
    pub world: World,
    pub render: RenderSettings,
    pub object_names: Vec<String>,
    pub bounds_min: [f32; 3],
    pub bounds_max: [f32; 3],
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct MeshMeta {
    pub name: String,
    pub vertex_offset: u64,
    pub vertex_count: u32,
    /// LOD 0 is full detail.
    pub lods: Vec<Lod>,
    pub aabb_min: [f32; 3],
    pub aabb_max: [f32; 3],
    /// Root node of this mesh's BLAS inside the BVHN chunk.
    pub bvh_root: u32,
    pub bvh_count: u32,
    pub tri_offset: u64,
    pub tri_count: u32,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Lod {
    pub submeshes: Vec<Submesh>,
    /// Relative simplification error (0 for LOD 0).
    pub error: f32,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default)]
pub struct Submesh {
    pub index_offset: u64,
    pub index_count: u32,
    pub material: u32,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum AlphaMode {
    #[default]
    Opaque,
    Clip,
    Blend,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct Material {
    pub name: String,
    pub base_color: [f32; 4],
    pub base_texture: i32,
    pub metallic: f32,
    pub roughness: f32,
    pub emission: [f32; 3],
    pub emission_strength: f32,
    pub alpha: f32,
    pub alpha_mode: AlphaMode,
    pub transmission: f32,
    pub ior: f32,
}

impl Default for Material {
    fn default() -> Self {
        Self {
            name: "Default".into(),
            base_color: [0.8, 0.8, 0.8, 1.0],
            base_texture: -1,
            metallic: 0.0,
            roughness: 0.5,
            emission: [0.0; 3],
            emission_strength: 0.0,
            alpha: 1.0,
            alpha_mode: AlphaMode::Opaque,
            transmission: 0.0,
            ior: 1.45,
        }
    }
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TexFormat {
    /// 8-bit RGBA, color channels sRGB encoded.
    #[default]
    Rgba8Srgb,
    /// 8-bit RGBA, linear (non-color data).
    Rgba8Linear,
    /// Half float RGBA, linear (HDR environment maps).
    Rgba16F,
}

impl TexFormat {
    pub fn bytes_per_pixel(self) -> usize {
        match self {
            TexFormat::Rgba16F => 8,
            _ => 4,
        }
    }
}

/// Texel rows go bottom-to-top (Blender convention), so `uv` can be used directly.
#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct TextureMeta {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub format: TexFormat,
    /// Byte offset inside TEXL (4-byte aligned).
    pub offset: u64,
    pub size: u64,
}

#[derive(Serialize, Deserialize, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum LightKind {
    #[default]
    Point,
    Sun,
    Spot,
    Area,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Light {
    pub name: String,
    pub kind: LightKind,
    pub color: [f32; 3],
    /// Watts (point/spot/area) or W/m^2 (sun), exactly as in Blender.
    pub power: f32,
    pub position: [f32; 3],
    /// Direction the light points to (local -Z).
    pub direction: [f32; 3],
    /// Area light half extents along local X/Y in world space.
    pub axis_u: [f32; 3],
    pub axis_v: [f32; 3],
    /// Point/spot radius, or sun angular diameter (radians).
    pub radius: f32,
    pub spot_size: f32,
    pub spot_blend: f32,
}

#[derive(Serialize, Deserialize, Clone, Debug, Default)]
pub struct Camera {
    pub name: String,
    /// Column-major 4x4 world matrix (camera looks along local -Z, up is +Y).
    pub matrix: [f32; 16],
    /// Vertical field of view for the render aspect ratio (radians).
    pub fov_y: f32,
    pub near: f32,
    pub far: f32,
    pub ortho: bool,
    pub ortho_scale: f32,
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct World {
    pub color: [f32; 3],
    pub strength: f32,
    pub env_texture: i32,
    pub env_rotation_z: f32,
}

impl Default for World {
    fn default() -> Self {
        Self { color: [0.05, 0.05, 0.05], strength: 1.0, env_texture: -1, env_rotation_z: 0.0 }
    }
}

#[derive(Serialize, Deserialize, Clone, Debug)]
pub struct RenderSettings {
    pub width: u32,
    pub height: u32,
    pub samples: u32,
    pub max_bounces: u32,
    pub exposure: f32,
    pub view_transform: String,
    /// Blender view "look", e.g. "AgX - Medium High Contrast".
    #[serde(default)]
    pub look: String,
}

impl Default for RenderSettings {
    fn default() -> Self {
        Self {
            width: 1920,
            height: 1080,
            samples: 128,
            max_bounces: 8,
            exposure: 0.0,
            view_transform: "AgX".into(),
            look: String::new(),
        }
    }
}

// ---------------------------------------------------------------------------
// In-memory scene
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct Scene {
    pub meta: SceneMeta,
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub instances: Vec<Instance>,
    pub bvh_nodes: Vec<BvhNode>,
    pub tris: Vec<TriRef>,
    /// Texel bytes stored in a u32 vector to keep 4-byte alignment.
    pub texels: Vec<u32>,
}

impl Scene {
    pub fn texel_bytes(&self) -> &[u8] {
        bytemuck::cast_slice(&self.texels)
    }

    pub fn instance_name(&self, i: usize) -> &str {
        self.meta
            .object_names
            .get(self.instances[i].name as usize)
            .map(|s| s.as_str())
            .unwrap_or("?")
    }

    pub fn total_triangles(&self) -> u64 {
        self.instances
            .iter()
            .map(|i| self.meta.meshes[i.mesh as usize].tri_count as u64)
            .sum()
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let meta = serde_json::to_vec(&self.meta)?;
        let chunks: Vec<([u8; 4], &[u8])> = vec![
            (CHUNK_META, &meta),
            (CHUNK_VERT, bytemuck::cast_slice(&self.vertices)),
            (CHUNK_INDX, bytemuck::cast_slice(&self.indices)),
            (CHUNK_INST, bytemuck::cast_slice(&self.instances)),
            (CHUNK_BVHN, bytemuck::cast_slice(&self.bvh_nodes)),
            (CHUNK_TRIS, bytemuck::cast_slice(&self.tris)),
            (CHUNK_TEXL, bytemuck::cast_slice(&self.texels)),
        ];
        write_chunks(path, &chunks, true)
    }

    pub fn load(path: &Path) -> Result<Scene> {
        let file = std::fs::File::open(path).with_context(|| format!("open {}", path.display()))?;
        let map = unsafe { memmap2::Mmap::map(&file)? };
        let data: &[u8] = &map;
        if data.len() < 32 || data[0..8] != MAGIC {
            bail!("{} is not a .cvscene file", path.display());
        }
        let version = u32::from_le_bytes(data[8..12].try_into().unwrap());
        if version != VERSION {
            bail!("unsupported .cvscene version {version}");
        }
        let count = u32::from_le_bytes(data[12..16].try_into().unwrap()) as usize;
        let table = u64::from_le_bytes(data[16..24].try_into().unwrap()) as usize;
        let mut entries = Vec::new();
        for i in 0..count {
            let e = &data[table + i * 40..table + (i + 1) * 40];
            entries.push(ChunkEntry {
                id: e[0..4].try_into().unwrap(),
                compression: u32::from_le_bytes(e[4..8].try_into().unwrap()),
                offset: u64::from_le_bytes(e[8..16].try_into().unwrap()),
                stored: u64::from_le_bytes(e[16..24].try_into().unwrap()),
                raw: u64::from_le_bytes(e[24..32].try_into().unwrap()),
            });
        }
        let find = |id: [u8; 4]| entries.iter().find(|e| e.id == id);

        fn read_into<T: Pod>(data: &[u8], e: Option<&ChunkEntry>) -> Result<Vec<T>> {
            let Some(e) = e else { return Ok(Vec::new()) };
            let n = e.raw as usize / std::mem::size_of::<T>();
            let mut out = vec![T::zeroed(); n];
            decode_chunk(data, e, bytemuck::cast_slice_mut(&mut out))?;
            Ok(out)
        }

        let meta_bytes: Vec<u8> = read_into(data, find(CHUNK_META))?;
        let meta: SceneMeta = serde_json::from_slice(&meta_bytes).context("parse META")?;
        // Big chunks decode in parallel with each other (and internally per block).
        let ((vertices, indices), ((instances, bvh_nodes), (tris, texels))) = rayon::join(
            || rayon::join(|| read_into(data, find(CHUNK_VERT)), || read_into(data, find(CHUNK_INDX))),
            || {
                rayon::join(
                    || rayon::join(|| read_into(data, find(CHUNK_INST)), || read_into(data, find(CHUNK_BVHN))),
                    || rayon::join(|| read_into(data, find(CHUNK_TRIS)), || read_into(data, find(CHUNK_TEXL))),
                )
            },
        );
        Ok(Scene {
            meta,
            vertices: vertices?,
            indices: indices?,
            instances: instances?,
            bvh_nodes: bvh_nodes?,
            tris: tris?,
            texels: texels?,
        })
    }
}

struct ChunkEntry {
    id: [u8; 4],
    compression: u32,
    offset: u64,
    stored: u64,
    raw: u64,
}

fn decode_chunk(data: &[u8], e: &ChunkEntry, out: &mut [u8]) -> Result<()> {
    let src = &data[e.offset as usize..(e.offset + e.stored) as usize];
    match e.compression {
        0 => out.copy_from_slice(&src[..out.len()]),
        1 => {
            // [u32 nblocks] [u64 comp_size]*n then blocks; every block but the last is BLOCK_SIZE raw.
            let n = u32::from_le_bytes(src[0..4].try_into().unwrap()) as usize;
            let mut offs = Vec::with_capacity(n);
            let mut pos = 4 + n * 8;
            for i in 0..n {
                let s = u64::from_le_bytes(src[4 + i * 8..12 + i * 8].try_into().unwrap()) as usize;
                offs.push((pos, s));
                pos += s;
            }
            out.par_chunks_mut(BLOCK_SIZE).zip(offs.par_iter()).try_for_each(|(dst, &(o, s))| {
                let got = lz4_flex::block::decompress_into(&src[o..o + s], dst)
                    .map_err(|err| anyhow::anyhow!("lz4: {err}"))?;
                if got != dst.len() {
                    bail!("lz4 block size mismatch");
                }
                Ok(())
            })?;
        }
        c => bail!("unknown compression {c}"),
    }
    Ok(())
}

fn write_chunks(path: &Path, chunks: &[([u8; 4], &[u8])], compress: bool) -> Result<()> {
    let tmp = path.with_extension("cvscene.tmp");
    let mut f = std::io::BufWriter::with_capacity(8 << 20, std::fs::File::create(&tmp)?);
    let mut pos: u64 = 32;
    f.write_all(&[0u8; 32])?;
    let mut table = Vec::new();
    for (id, bytes) in chunks {
        let pad = (16 - (pos % 16)) % 16;
        f.write_all(&vec![0u8; pad as usize])?;
        pos += pad;
        let (comp, payload): (u32, Vec<u8>) = if compress && bytes.len() > 4096 {
            let blocks: Vec<Vec<u8>> =
                bytes.par_chunks(BLOCK_SIZE).map(lz4_flex::block::compress).collect();
            let mut p = Vec::with_capacity(4 + blocks.len() * 8 + blocks.iter().map(|b| b.len()).sum::<usize>());
            p.extend_from_slice(&(blocks.len() as u32).to_le_bytes());
            for b in &blocks {
                p.extend_from_slice(&(b.len() as u64).to_le_bytes());
            }
            for b in &blocks {
                p.extend_from_slice(b);
            }
            if p.len() < bytes.len() {
                (1, p)
            } else {
                (0, bytes.to_vec())
            }
        } else {
            (0, bytes.to_vec())
        };
        f.write_all(&payload)?;
        table.push((*id, comp, pos, payload.len() as u64, bytes.len() as u64));
        pos += payload.len() as u64;
    }
    let table_off = pos;
    for (id, comp, off, stored, raw) in &table {
        f.write_all(id)?;
        f.write_all(&comp.to_le_bytes())?;
        f.write_all(&off.to_le_bytes())?;
        f.write_all(&stored.to_le_bytes())?;
        f.write_all(&raw.to_le_bytes())?;
        f.write_all(&[0u8; 8])?;
    }
    let mut f = f.into_inner().map_err(|e| anyhow::anyhow!("{e}"))?;
    use std::io::Seek;
    f.seek(std::io::SeekFrom::Start(0))?;
    let mut header = Vec::with_capacity(32);
    header.extend_from_slice(&MAGIC);
    header.extend_from_slice(&VERSION.to_le_bytes());
    header.extend_from_slice(&(table.len() as u32).to_le_bytes());
    header.extend_from_slice(&table_off.to_le_bytes());
    header.extend_from_slice(&[0u8; 8]);
    f.write_all(&header)?;
    f.sync_all()?;
    drop(f);
    std::fs::rename(&tmp, path)?;
    Ok(())
}

/// Transform a point by a row-major 3x4 matrix.
pub fn xform_point(m: &[f32; 12], p: [f32; 3]) -> [f32; 3] {
    [
        m[0] * p[0] + m[1] * p[1] + m[2] * p[2] + m[3],
        m[4] * p[0] + m[5] * p[1] + m[6] * p[2] + m[7],
        m[8] * p[0] + m[9] * p[1] + m[10] * p[2] + m[11],
    ]
}

/// World-space AABB of a transformed box.
pub fn xform_aabb(m: &[f32; 12], mn: [f32; 3], mx: [f32; 3]) -> ([f32; 3], [f32; 3]) {
    let mut omin = [m[3], m[7], m[11]];
    let mut omax = omin;
    for r in 0..3 {
        for c in 0..3 {
            let a = m[r * 4 + c] * mn[c];
            let b = m[r * 4 + c] * mx[c];
            omin[r] += a.min(b);
            omax[r] += a.max(b);
        }
    }
    (omin, omax)
}
