//! Vulkan viewport renderer.
//!
//! Performance features:
//! * one vertex/index buffer for the whole scene, one `vkCmdDrawIndexedIndirect`
//!   (multi-draw) per pass;
//! * parallel per-instance frustum culling + small-object culling (rayon);
//! * automatic LOD selection by projected simplification error (pixels);
//! * instances of the same mesh/LOD are batched into one instanced draw;
//! * reversed-Z infinite projection (no z-fighting in huge city scenes), 4x MSAA;
//! * bindless textures with mipmaps; draw lists are only rebuilt when the view changes.

use crate::camera::OrbitCamera;
use crate::vk::{barrier, Buffer, Ctx, Image};
use anyhow::Result;
use ash::vk;
use bytemuck::{Pod, Zeroable};
use cvformat::{Scene, TexFormat};
use glam::{Mat4, Vec3, Vec4};
use gpu_allocator::MemoryLocation;
use rayon::prelude::*;
use std::sync::Arc;

const SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/viewport.spv"));
pub const FRAMES: usize = 2;
const MAX_TEXTURES: u32 = 4096;
pub const COLOR_FMT: vk::Format = vk::Format::R8G8B8A8_SRGB;
const DEPTH_FMT: vk::Format = vk::Format::D32_SFLOAT;
const SAMPLES: vk::SampleCountFlags = vk::SampleCountFlags::TYPE_4;
pub const BG: [f32; 4] = [0.047, 0.047, 0.047, 1.0];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Shading {
    Wire,
    Solid,
    Material,
    /// Live path-traced viewport (drawn by the UI on top; the raster pass is skipped).
    Rendered,
}

impl Shading {
    pub fn parse(s: &str) -> Shading {
        match s.to_ascii_lowercase().as_str() {
            "wire" | "wireframe" => Shading::Wire,
            "material" | "mat" | "textured" => Shading::Material,
            "rendered" | "render" => Shading::Rendered,
            _ => Shading::Solid,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ViewSettings {
    pub shading: Shading,
    pub wire_overlay: bool,
    pub textures_in_solid: bool,
    pub show_grid: bool,
    /// Max allowed LOD error in pixels (higher = coarser LODs, faster).
    pub lod_error_px: f32,
    /// Objects smaller than this on screen (radius, pixels) are skipped.
    pub cull_px: f32,
    pub selected: Option<u32>,
}

impl Default for ViewSettings {
    fn default() -> Self {
        ViewSettings {
            shading: Shading::Solid,
            wire_overlay: false,
            textures_in_solid: false,
            show_grid: true,
            lod_error_px: 1.0,
            cull_px: 0.6,
            selected: None,
        }
    }
}

#[derive(Default, Clone, Copy, Debug)]
pub struct Stats {
    pub visible: usize,
    pub triangles: u64,
    pub draws: usize,
    pub cull_ms: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Globals {
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    cam_pos: [f32; 4],
    light_dir: [f32; 4],
    params: [u32; 4],
    viewport: [f32; 4],
    world: [f32; 4],
}

struct LodInfo {
    err: f32,
    subs: Vec<(u32, u32, u32)>,
}

struct MeshInfo {
    vertex_offset: i32,
    diag: f32,
    lods: Vec<LodInfo>,
}

struct GpuScene {
    scene: Arc<Scene>,
    vbuf: Buffer,
    ibuf: Buffer,
    xforms: Buffer,
    mats: Buffer,
    textures: Vec<Image>,
    inst_sphere: Vec<[f32; 4]>,
    inst_scale: Vec<f32>,
    meshes: Vec<MeshInfo>,
    sun_dir: Option<Vec3>,
}

struct Frame {
    globals: Buffer,
    items: Option<Buffer>,
    indirect: Option<Buffer>,
    set: vk::DescriptorSet,
}

struct Targets {
    color_ms: Image,
    depth_ms: Image,
    resolve: Image,
    extent: vk::Extent2D,
}

pub struct Viewport {
    dsl: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    layout: vk::PipelineLayout,
    pipe_fill: vk::Pipeline,
    pipe_wire: Option<vk::Pipeline>,
    pipe_grid: vk::Pipeline,
    sampler: vk::Sampler,
    dummy_tex: Image,
    dummy_buf: Buffer,
    frames: Vec<Frame>,
    targets: Option<Targets>,
    scene: Option<GpuScene>,
    cmds: Vec<vk::DrawIndexedIndirectCommand>,
    items: Vec<[u32; 2]>,
    cache_key: Vec<f32>,
    pub stats: Stats,
    hl_cmd: vk::CommandBuffer,
    hl_fence: vk::Fence,
    readback: Option<Buffer>,
}

impl Viewport {
    pub fn new(ctx: &Ctx) -> Result<Viewport> {
        let dev = &ctx.device;
        unsafe {
            let st = vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT;
            let bindings = [
                vk::DescriptorSetLayoutBinding::default().binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).descriptor_count(1).stage_flags(st),
                vk::DescriptorSetLayoutBinding::default().binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(st),
                vk::DescriptorSetLayoutBinding::default().binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(st),
                vk::DescriptorSetLayoutBinding::default().binding(3).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1).stage_flags(st),
                vk::DescriptorSetLayoutBinding::default().binding(4).descriptor_type(vk::DescriptorType::SAMPLER).descriptor_count(1).stage_flags(st),
                vk::DescriptorSetLayoutBinding::default().binding(5).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).descriptor_count(MAX_TEXTURES).stage_flags(st),
            ];
            let flags = [
                vk::DescriptorBindingFlags::empty(),
                vk::DescriptorBindingFlags::empty(),
                vk::DescriptorBindingFlags::empty(),
                vk::DescriptorBindingFlags::empty(),
                vk::DescriptorBindingFlags::empty(),
                vk::DescriptorBindingFlags::PARTIALLY_BOUND,
            ];
            let mut bf = vk::DescriptorSetLayoutBindingFlagsCreateInfo::default().binding_flags(&flags);
            let dsl = dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings).push_next(&mut bf), None)?;
            let n = FRAMES as u32;
            let sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER, descriptor_count: n },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 3 * n },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLER, descriptor_count: n },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: MAX_TEXTURES * n },
            ];
            let pool = dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(n).pool_sizes(&sizes), None)?;
            let dsls = [dsl];
            let layout = dev.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls), None)?;

            let words: Vec<u32> = SPV.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let module = ctx.shader_module(&words)?;
            let pipe_fill = make_pipeline(ctx, layout, module, c"vs_mesh", c"fs_mesh", PipeKind::Fill)?;
            let pipe_wire = if ctx.wireframe { Some(make_pipeline(ctx, layout, module, c"vs_mesh", c"fs_wire", PipeKind::Wire)?) } else { None };
            let pipe_grid = make_pipeline(ctx, layout, module, c"vs_grid", c"fs_grid", PipeKind::Grid)?;
            dev.destroy_shader_module(module, None);

            let aniso = 8.0f32.min(ctx.limits.max_sampler_anisotropy);
            let sampler = dev.create_sampler(
                &vk::SamplerCreateInfo::default()
                    .mag_filter(vk::Filter::LINEAR)
                    .min_filter(vk::Filter::LINEAR)
                    .mipmap_mode(vk::SamplerMipmapMode::LINEAR)
                    .address_mode_u(vk::SamplerAddressMode::REPEAT)
                    .address_mode_v(vk::SamplerAddressMode::REPEAT)
                    .address_mode_w(vk::SamplerAddressMode::REPEAT)
                    .anisotropy_enable(aniso > 1.0)
                    .max_anisotropy(aniso)
                    .max_lod(vk::LOD_CLAMP_NONE),
                None,
            )?;
            let dummy_tex = upload_texture(ctx, &[(1, 1, TexFormat::Rgba8Srgb, vec![255u8; 4])])?.pop().unwrap();
            let dummy_buf = ctx.upload_buffer(&[0u8; 256], vk::BufferUsageFlags::STORAGE_BUFFER, "dummy")?;

            let sets = dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[dsl; FRAMES]))?;
            let mut frames = Vec::new();
            for set in sets {
                let globals = ctx.create_buffer(
                    std::mem::size_of::<Globals>() as u64,
                    vk::BufferUsageFlags::UNIFORM_BUFFER,
                    MemoryLocation::CpuToGpu,
                    "globals",
                )?;
                frames.push(Frame { globals, items: None, indirect: None, set });
            }
            let hl_cmd = dev.allocate_command_buffers(&vk::CommandBufferAllocateInfo::default().command_pool(ctx.pool).command_buffer_count(1))?[0];
            let hl_fence = dev.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let mut vp = Viewport {
                dsl,
                pool,
                layout,
                pipe_fill,
                pipe_wire,
                pipe_grid,
                sampler,
                dummy_tex,
                dummy_buf,
                frames,
                targets: None,
                scene: None,
                cmds: Vec::new(),
                items: Vec::new(),
                cache_key: Vec::new(),
                stats: Stats::default(),
                hl_cmd,
                hl_fence,
                readback: None,
            };
            vp.write_descriptors(ctx);
            Ok(vp)
        }
    }

    fn write_descriptors(&mut self, ctx: &Ctx) {
        let s = self.scene.as_ref();
        let xf = s.map(|s| s.xforms.buf).unwrap_or(self.dummy_buf.buf);
        let mt = s.map(|s| s.mats.buf).unwrap_or(self.dummy_buf.buf);
        let mut images: Vec<vk::DescriptorImageInfo> = s
            .map(|s| s.textures.iter().take(MAX_TEXTURES as usize).map(|t| vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: t.view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }).collect())
            .unwrap_or_default();
        if images.is_empty() {
            images.push(vk::DescriptorImageInfo {
                sampler: vk::Sampler::null(),
                image_view: self.dummy_tex.view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            });
        }
        for f in &self.frames {
            let g = [vk::DescriptorBufferInfo { buffer: f.globals.buf, offset: 0, range: vk::WHOLE_SIZE }];
            let it = [vk::DescriptorBufferInfo { buffer: f.items.as_ref().map(|b| b.buf).unwrap_or(self.dummy_buf.buf), offset: 0, range: vk::WHOLE_SIZE }];
            let x = [vk::DescriptorBufferInfo { buffer: xf, offset: 0, range: vk::WHOLE_SIZE }];
            let m = [vk::DescriptorBufferInfo { buffer: mt, offset: 0, range: vk::WHOLE_SIZE }];
            let smp = [vk::DescriptorImageInfo { sampler: self.sampler, image_view: vk::ImageView::null(), image_layout: vk::ImageLayout::UNDEFINED }];
            let writes = [
                vk::WriteDescriptorSet::default().dst_set(f.set).dst_binding(0).descriptor_type(vk::DescriptorType::UNIFORM_BUFFER).buffer_info(&g),
                vk::WriteDescriptorSet::default().dst_set(f.set).dst_binding(1).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&it),
                vk::WriteDescriptorSet::default().dst_set(f.set).dst_binding(2).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&x),
                vk::WriteDescriptorSet::default().dst_set(f.set).dst_binding(3).descriptor_type(vk::DescriptorType::STORAGE_BUFFER).buffer_info(&m),
                vk::WriteDescriptorSet::default().dst_set(f.set).dst_binding(4).descriptor_type(vk::DescriptorType::SAMPLER).image_info(&smp),
                vk::WriteDescriptorSet::default().dst_set(f.set).dst_binding(5).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&images),
            ];
            unsafe { ctx.device.update_descriptor_sets(&writes, &[]) };
        }
    }

    /// Uploads a scene. The caller must make sure no submitted frame still uses the viewport.
    pub fn load_scene(&mut self, ctx: &Ctx, scene: Arc<Scene>) -> Result<()> {
        self.unload_scene(ctx);
        let s = &scene;
        let vb = vk::BufferUsageFlags::VERTEX_BUFFER;
        let vbuf = ctx.upload_buffer(bytemuck::cast_slice(&s.vertices), vb, "vertices")?;
        let ibuf = ctx.upload_buffer(bytemuck::cast_slice(&s.indices), vk::BufferUsageFlags::INDEX_BUFFER, "indices")?;
        let xf: Vec<[f32; 12]> = s.instances.iter().map(|i| i.xform).collect();
        let xforms = ctx.upload_buffer(crate::pt::nonempty(&xf), vk::BufferUsageFlags::STORAGE_BUFFER, "xforms")?;
        let mats = ctx.upload_buffer(crate::pt::nonempty(&crate::pt::gpu_materials(s)), vk::BufferUsageFlags::STORAGE_BUFFER, "materials")?;

        // Textures (batched uploads with GPU mip generation).
        let texels = s.texel_bytes();
        let mut textures = Vec::new();
        let mut batch = Vec::new();
        let mut batch_bytes = 0usize;
        for t in s.meta.textures.iter().take(MAX_TEXTURES as usize) {
            let bytes = texels[t.offset as usize..(t.offset + t.size) as usize].to_vec();
            batch_bytes += bytes.len();
            batch.push((t.width.max(1), t.height.max(1), t.format, bytes));
            if batch_bytes > 128 << 20 {
                textures.extend(upload_texture(ctx, &batch)?);
                batch.clear();
                batch_bytes = 0;
            }
        }
        if !batch.is_empty() {
            textures.extend(upload_texture(ctx, &batch)?);
        }

        let meshes: Vec<MeshInfo> = s
            .meta
            .meshes
            .iter()
            .map(|m| {
                let diag = (Vec3::from(m.aabb_max) - Vec3::from(m.aabb_min)).length();
                MeshInfo {
                    vertex_offset: m.vertex_offset as i32,
                    diag,
                    lods: m
                        .lods
                        .iter()
                        .map(|l| LodInfo {
                            err: l.error,
                            subs: l.submeshes.iter().map(|sm| (sm.index_offset as u32, sm.index_count, sm.material)).collect(),
                        })
                        .collect(),
                }
            })
            .collect();
        let (inst_sphere, inst_scale): (Vec<[f32; 4]>, Vec<f32>) = s
            .instances
            .par_iter()
            .map(|i| {
                let m = &s.meta.meshes[i.mesh as usize];
                let lc = (Vec3::from(m.aabb_min) + Vec3::from(m.aabb_max)) * 0.5;
                let lr = ((Vec3::from(m.aabb_max) - Vec3::from(m.aabb_min)) * 0.5).length().max(1e-6);
                let x = &i.xform;
                let c = cvformat::xform_point(x, lc.into());
                let sx = Vec3::new(x[0], x[4], x[8]).length();
                let sy = Vec3::new(x[1], x[5], x[9]).length();
                let sz = Vec3::new(x[2], x[6], x[10]).length();
                let sc = sx.max(sy).max(sz);
                ([c[0], c[1], c[2], lr * sc], sc)
            })
            .unzip();
        let max_items: usize = s
            .instances
            .iter()
            .map(|i| s.meta.meshes[i.mesh as usize].lods.iter().map(|l| l.submeshes.len()).max().unwrap_or(0))
            .sum::<usize>()
            .max(1);
        let sun_dir = s.meta.lights.iter().find(|l| l.kind == cvformat::LightKind::Sun).map(|l| -Vec3::from(l.direction));

        for f in &mut self.frames {
            f.items = Some(ctx.create_buffer((max_items * 8) as u64, vk::BufferUsageFlags::STORAGE_BUFFER, MemoryLocation::CpuToGpu, "items")?);
            f.indirect = Some(ctx.create_buffer((max_items * 20) as u64, vk::BufferUsageFlags::INDIRECT_BUFFER, MemoryLocation::CpuToGpu, "indirect")?);
        }
        self.scene = Some(GpuScene { scene, vbuf, ibuf, xforms, mats, textures, inst_sphere, inst_scale, meshes, sun_dir });
        self.cache_key.clear();
        self.write_descriptors(ctx);
        Ok(())
    }

    pub fn unload_scene(&mut self, ctx: &Ctx) {
        if let Some(mut s) = self.scene.take() {
            s.vbuf.destroy(ctx);
            s.ibuf.destroy(ctx);
            s.xforms.destroy(ctx);
            s.mats.destroy(ctx);
            for t in &mut s.textures {
                t.destroy(ctx);
            }
        }
        for f in &mut self.frames {
            if let Some(mut b) = f.items.take() {
                b.destroy(ctx);
            }
            if let Some(mut b) = f.indirect.take() {
                b.destroy(ctx);
            }
        }
        self.cmds.clear();
        self.items.clear();
        self.write_descriptors(ctx);
    }

    /// (Re)creates render targets. The caller must make sure no submitted frame still uses them.
    pub fn ensure_targets(&mut self, ctx: &Ctx, w: u32, h: u32) -> Result<()> {
        let extent = vk::Extent2D { width: w.max(1), height: h.max(1) };
        if self.targets.as_ref().map(|t| t.extent == extent).unwrap_or(false) {
            return Ok(());
        }
        if let Some(mut t) = self.targets.take() {
            t.color_ms.destroy(ctx);
            t.depth_ms.destroy(ctx);
            t.resolve.destroy(ctx);
        }
        let color_ms = ctx.create_image(extent, COLOR_FMT, vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT, SAMPLES, 1, "color_ms")?;
        let depth_ms = ctx.create_image(extent, DEPTH_FMT, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT, SAMPLES, 1, "depth_ms")?;
        let resolve = ctx.create_image(
            extent,
            COLOR_FMT,
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            vk::SampleCountFlags::TYPE_1,
            1,
            "resolve",
        )?;
        self.targets = Some(Targets { color_ms, depth_ms, resolve, extent });
        Ok(())
    }

    pub fn resolve_image(&self) -> Option<(vk::Image, vk::Extent2D)> {
        self.targets.as_ref().map(|t| (t.resolve.image, t.extent))
    }

    fn cull(&mut self, cam: &OrbitCamera, aspect: f32, vp_h: f32, set: &ViewSettings) {
        let Some(s) = &self.scene else { return };
        let vpm = cam.view_proj(aspect);
        let key: Vec<f32> = vpm
            .to_cols_array()
            .into_iter()
            .chain([vp_h, set.lod_error_px, set.cull_px])
            .collect();
        if key == self.cache_key {
            return;
        }
        self.cache_key = key;
        let t0 = std::time::Instant::now();
        let row = |i: usize| Vec4::new(vpm.x_axis[i], vpm.y_axis[i], vpm.z_axis[i], vpm.w_axis[i]);
        let (r0, r1, r2, r3) = (row(0), row(1), row(2), row(3));
        let planes: Vec<Vec4> = [r3 + r0, r3 - r0, r3 + r1, r3 - r1, r3 - r2]
            .into_iter()
            .map(|p| p / p.truncate().length().max(1e-20))
            .collect();
        let eye = cam.eye();
        let ortho = cam.ortho;
        let proj_scale = vp_h / (2.0 * if ortho { cam.half_height() } else { (cam.fov_y * 0.5).tan() });
        let near = cam.near;
        let (cull_px, lod_px) = (set.cull_px, set.lod_error_px.max(0.01));
        let selected = set.selected;
        let scene = &s.scene;
        let mut keys: Vec<u64> = (0..scene.instances.len())
            .into_par_iter()
            .filter_map(|i| {
                let sp = s.inst_sphere[i];
                let c = Vec3::new(sp[0], sp[1], sp[2]);
                let r = sp[3];
                for p in &planes {
                    if p.truncate().dot(c) + p.w < -r {
                        return None;
                    }
                }
                let dist = if ortho { 1.0 } else { ((c - eye).length() - r).max(near) };
                let px_r = r * proj_scale / dist;
                if px_r < cull_px && selected != Some(i as u32) {
                    return None;
                }
                let mi = scene.instances[i].mesh as usize;
                let info = &s.meshes[mi];
                let mut lod = 0;
                let k = info.diag * s.inst_scale[i] * proj_scale / dist;
                for l in (1..info.lods.len()).rev() {
                    if info.lods[l].err * k <= lod_px {
                        lod = l;
                        break;
                    }
                }
                Some(((mi as u64) << 34) | ((lod as u64) << 32) | i as u64)
            })
            .collect();
        keys.par_sort_unstable();
        self.cmds.clear();
        self.items.clear();
        let mut tris = 0u64;
        let mut i = 0;
        while i < keys.len() {
            let k = keys[i] >> 32;
            let mut j = i;
            while j < keys.len() && keys[j] >> 32 == k {
                j += 1;
            }
            let mi = (k >> 2) as usize;
            let lod = (k & 3) as usize;
            let info = &s.meshes[mi];
            let count = (j - i) as u32;
            for &(first, n, mat) in &info.lods[lod].subs {
                self.cmds.push(vk::DrawIndexedIndirectCommand {
                    index_count: n,
                    instance_count: count,
                    first_index: first,
                    vertex_offset: info.vertex_offset,
                    first_instance: self.items.len() as u32,
                });
                for &key in &keys[i..j] {
                    self.items.push([(key & 0xffff_ffff) as u32, mat]);
                }
                tris += n as u64 / 3 * count as u64;
            }
            i = j;
        }
        self.stats = Stats { visible: keys.len(), triangles: tris, draws: self.cmds.len(), cull_ms: t0.elapsed().as_secs_f32() * 1000.0 };
    }

    /// Records the viewport into its offscreen targets. Afterwards the resolve image
    /// is in TRANSFER_SRC_OPTIMAL layout. `rect` = x, y, w, h in pixels.
    pub fn record(&mut self, ctx: &Ctx, cmd: vk::CommandBuffer, frame: usize, cam: &OrbitCamera, set: &ViewSettings, rect: [f32; 4]) {
        let dev = &ctx.device;
        let Some(t) = &self.targets else { return };
        let extent = t.extent;
        let (rx, ry, rw, rh) = (rect[0], rect[1], rect[2].max(1.0), rect[3].max(1.0));
        let aspect = rw / rh;
        self.cull(cam, aspect, rh, set);

        let t = self.targets.as_ref().unwrap();
        let f = &mut self.frames[frame];
        let vpm: Mat4 = cam.view_proj(aspect);
        let light = self.scene.as_ref().and_then(|s| s.sun_dir).unwrap_or_else(|| Vec3::new(0.4, -0.5, 0.75).normalize());
        let world = self.scene.as_ref().map(|s| s.scene.meta.world.color).unwrap_or([0.05; 3]);
        let shading = match set.shading {
            Shading::Solid => 0,
            Shading::Material | Shading::Rendered => 1,
            Shading::Wire => 2,
        };
        let eye = cam.eye();
        let g = Globals {
            view_proj: vpm.to_cols_array_2d(),
            inv_view_proj: vpm.inverse().to_cols_array_2d(),
            cam_pos: [eye.x, eye.y, eye.z, if cam.ortho { 1.0 } else { 0.0 }],
            light_dir: [light.x, light.y, light.z, 0.0],
            params: [shading, set.selected.unwrap_or(u32::MAX), set.textures_in_solid as u32, 0],
            viewport: [rx, ry, rw, rh],
            world: [world[0], world[1], world[2], 1.0],
        };
        f.globals.mapped()[..std::mem::size_of::<Globals>()].copy_from_slice(bytemuck::bytes_of(&g));
        let ndraw = self.cmds.len();
        if let (Some(ib), Some(cb)) = (f.items.as_mut(), f.indirect.as_mut()) {
            let ibytes: &[u8] = bytemuck::cast_slice(&self.items);
            ib.mapped()[..ibytes.len()].copy_from_slice(ibytes);
            let cbytes: &[u8] = unsafe { std::slice::from_raw_parts(self.cmds.as_ptr() as *const u8, ndraw * 20) };
            cb.mapped()[..cbytes.len()].copy_from_slice(cbytes);
        }

        let color = vk::ImageAspectFlags::COLOR;
        let att = (vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE);
        let datt = (
            vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ,
        );
        let top = (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE);
        barrier(dev, cmd, t.color_ms.image, color, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, top, att, (0, 1));
        barrier(dev, cmd, t.resolve.image, color, vk::ImageLayout::UNDEFINED, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL, (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ), att, (0, 1));
        barrier(dev, cmd, t.depth_ms.image, vk::ImageAspectFlags::DEPTH, vk::ImageLayout::UNDEFINED, vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL, datt, datt, (0, 1));

        let catt = [vk::RenderingAttachmentInfo::default()
            .image_view(t.color_ms.view)
            .image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .resolve_mode(vk::ResolveModeFlags::AVERAGE)
            .resolve_image_view(t.resolve.view)
            .resolve_image_layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: BG } })];
        let dattach = vk::RenderingAttachmentInfo::default()
            .image_view(t.depth_ms.view)
            .image_layout(vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 0.0, stencil: 0 } });
        let ri = vk::RenderingInfo::default()
            .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent })
            .layer_count(1)
            .color_attachments(&catt)
            .depth_attachment(&dattach);
        unsafe {
            dev.cmd_begin_rendering(cmd, &ri);
            dev.cmd_set_viewport(cmd, 0, &[vk::Viewport { x: rx, y: ry, width: rw, height: rh, min_depth: 0.0, max_depth: 1.0 }]);
            let sx = (rx.max(0.0) as i32).min(extent.width as i32);
            let sy = (ry.max(0.0) as i32).min(extent.height as i32);
            dev.cmd_set_scissor(
                cmd,
                0,
                &[vk::Rect2D {
                    offset: vk::Offset2D { x: sx, y: sy },
                    extent: vk::Extent2D {
                        width: (rw as u32).min(extent.width - sx as u32),
                        height: (rh as u32).min(extent.height - sy as u32),
                    },
                }],
            );
            dev.cmd_bind_descriptor_sets(cmd, vk::PipelineBindPoint::GRAPHICS, self.layout, 0, &[f.set], &[]);
            let raster = set.shading != Shading::Rendered;
            if let (Some(s), Some(ind)) = (&self.scene, &f.indirect) {
                if ndraw > 0 && raster {
                    dev.cmd_bind_vertex_buffers(cmd, 0, &[s.vbuf.buf], &[0]);
                    dev.cmd_bind_index_buffer(cmd, s.ibuf.buf, 0, vk::IndexType::UINT32);
                    let mut passes = Vec::new();
                    if set.shading != Shading::Wire {
                        passes.push(self.pipe_fill);
                    }
                    if set.shading == Shading::Wire || set.wire_overlay {
                        passes.push(self.pipe_wire.unwrap_or(self.pipe_fill));
                    }
                    for p in passes {
                        dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, p);
                        if ctx.multi_draw_indirect {
                            dev.cmd_draw_indexed_indirect(cmd, ind.buf, 0, ndraw as u32, 20);
                        } else {
                            for d in 0..ndraw {
                                dev.cmd_draw_indexed_indirect(cmd, ind.buf, (d * 20) as u64, 1, 20);
                            }
                        }
                    }
                }
            }
            if set.show_grid && raster {
                dev.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::GRAPHICS, self.pipe_grid);
                dev.cmd_draw(cmd, 3, 1, 0, 0);
            }
            dev.cmd_end_rendering(cmd);
        }
        barrier(
            dev,
            cmd,
            t.resolve.image,
            color,
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            att,
            (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ),
            (0, 1),
        );
    }

    /// Headless: render one frame and read it back as RGBA8 (sRGB).
    pub fn render_offscreen(&mut self, ctx: &Ctx, cam: &OrbitCamera, set: &ViewSettings, w: u32, h: u32) -> Result<(Vec<u8>, Stats)> {
        self.ensure_targets(ctx, w, h)?;
        let bytes = (w * h * 4) as u64;
        if self.readback.as_ref().map(|b| b.size < bytes).unwrap_or(true) {
            if let Some(mut b) = self.readback.take() {
                b.destroy(ctx);
            }
            self.readback = Some(ctx.create_buffer(bytes, vk::BufferUsageFlags::TRANSFER_DST, MemoryLocation::GpuToCpu, "readback")?);
        }
        let dev = ctx.device.clone();
        let cmd = self.hl_cmd;
        unsafe {
            dev.reset_command_buffer(cmd, vk::CommandBufferResetFlags::empty())?;
            dev.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
        }
        self.record(ctx, cmd, 0, cam, set, [0.0, 0.0, w as f32, h as f32]);
        let (img, _) = self.resolve_image().unwrap();
        let rb = self.readback.as_ref().unwrap().buf;
        unsafe {
            dev.cmd_copy_image_to_buffer(
                cmd,
                img,
                vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                rb,
                &[vk::BufferImageCopy {
                    buffer_offset: 0,
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers { aspect_mask: vk::ImageAspectFlags::COLOR, mip_level: 0, base_array_layer: 0, layer_count: 1 },
                    image_offset: vk::Offset3D::default(),
                    image_extent: vk::Extent3D { width: w, height: h, depth: 1 },
                }],
            );
            dev.end_command_buffer(cmd)?;
            let cmds = [cmd];
            dev.queue_submit(ctx.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], self.hl_fence)?;
            dev.wait_for_fences(&[self.hl_fence], true, u64::MAX)?;
            dev.reset_fences(&[self.hl_fence])?;
        }
        let px = self.readback.as_mut().unwrap().mapped()[..bytes as usize].to_vec();
        Ok((px, self.stats))
    }

    pub fn destroy(&mut self, ctx: &Ctx) {
        unsafe { let _ = ctx.device.device_wait_idle(); }
        self.unload_scene(ctx);
        if let Some(mut t) = self.targets.take() {
            t.color_ms.destroy(ctx);
            t.depth_ms.destroy(ctx);
            t.resolve.destroy(ctx);
        }
        if let Some(mut b) = self.readback.take() {
            b.destroy(ctx);
        }
        for f in &mut self.frames {
            f.globals.destroy(ctx);
        }
        self.dummy_tex.destroy(ctx);
        self.dummy_buf.destroy(ctx);
        unsafe {
            let d = &ctx.device;
            d.destroy_fence(self.hl_fence, None);
            d.destroy_sampler(self.sampler, None);
            d.destroy_pipeline(self.pipe_fill, None);
            if let Some(p) = self.pipe_wire {
                d.destroy_pipeline(p, None);
            }
            d.destroy_pipeline(self.pipe_grid, None);
            d.destroy_pipeline_layout(self.layout, None);
            d.destroy_descriptor_pool(self.pool, None);
            d.destroy_descriptor_set_layout(self.dsl, None);
        }
    }
}

#[derive(PartialEq)]
enum PipeKind {
    Fill,
    Wire,
    Grid,
}

fn make_pipeline(ctx: &Ctx, layout: vk::PipelineLayout, module: vk::ShaderModule, vs: &std::ffi::CStr, fs: &std::ffi::CStr, kind: PipeKind) -> Result<vk::Pipeline> {
    let stages = [
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(module).name(vs),
        vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(module).name(fs),
    ];
    let bindings = [vk::VertexInputBindingDescription { binding: 0, stride: 24, input_rate: vk::VertexInputRate::VERTEX }];
    let attrs = [
        vk::VertexInputAttributeDescription { location: 0, binding: 0, format: vk::Format::R32G32B32_SFLOAT, offset: 0 },
        vk::VertexInputAttributeDescription { location: 1, binding: 0, format: vk::Format::R16G16_SNORM, offset: 12 },
        vk::VertexInputAttributeDescription { location: 2, binding: 0, format: vk::Format::R32G32_SFLOAT, offset: 16 },
    ];
    let vin = if kind == PipeKind::Grid {
        vk::PipelineVertexInputStateCreateInfo::default()
    } else {
        vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&bindings).vertex_attribute_descriptions(&attrs)
    };
    let ia = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let vps = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
    let rs = vk::PipelineRasterizationStateCreateInfo::default()
        .polygon_mode(if kind == PipeKind::Wire { vk::PolygonMode::LINE } else { vk::PolygonMode::FILL })
        .cull_mode(vk::CullModeFlags::NONE)
        .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
        .line_width(1.0)
        .depth_bias_enable(kind == PipeKind::Wire)
        .depth_bias_constant_factor(1.0)
        .depth_bias_slope_factor(1.0);
    let ms = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(SAMPLES);
    let ds = vk::PipelineDepthStencilStateCreateInfo::default()
        .depth_test_enable(true)
        .depth_write_enable(kind == PipeKind::Fill)
        .depth_compare_op(vk::CompareOp::GREATER_OR_EQUAL);
    let blend = [if kind == PipeKind::Grid {
        vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA)
    } else {
        vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)
    }];
    let cb = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend);
    let dyns = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
    let dy = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dyns);
    let fmts = [COLOR_FMT];
    let mut rinfo = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&fmts).depth_attachment_format(DEPTH_FMT);
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vin)
        .input_assembly_state(&ia)
        .viewport_state(&vps)
        .rasterization_state(&rs)
        .multisample_state(&ms)
        .depth_stencil_state(&ds)
        .color_blend_state(&cb)
        .dynamic_state(&dy)
        .layout(layout)
        .push_next(&mut rinfo);
    let p = unsafe { ctx.device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) }.map_err(|(_, e)| e)?;
    Ok(p[0])
}

/// Uploads a batch of textures with full mip chains generated on the GPU.
fn upload_texture(ctx: &Ctx, batch: &[(u32, u32, TexFormat, Vec<u8>)]) -> Result<Vec<Image>> {
    let total: usize = batch.iter().map(|b| b.3.len()).sum();
    let mut staging = ctx.create_buffer(total as u64, vk::BufferUsageFlags::TRANSFER_SRC, MemoryLocation::CpuToGpu, "tex staging")?;
    let mut images = Vec::new();
    let mut offsets = Vec::new();
    let mut off = 0usize;
    {
        let m = staging.mapped();
        for (_, _, _, bytes) in batch {
            m[off..off + bytes.len()].copy_from_slice(bytes);
            offsets.push(off as u64);
            off += bytes.len();
        }
    }
    for (w, h, fmt, _) in batch {
        let format = match fmt {
            TexFormat::Rgba8Srgb => vk::Format::R8G8B8A8_SRGB,
            TexFormat::Rgba8Linear => vk::Format::R8G8B8A8_UNORM,
            TexFormat::Rgba16F => vk::Format::R16G16B16A16_SFLOAT,
        };
        let mips = 32 - (*w.max(h)).leading_zeros();
        images.push(ctx.create_image(
            vk::Extent2D { width: *w, height: *h },
            format,
            vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::TRANSFER_SRC,
            vk::SampleCountFlags::TYPE_1,
            mips,
            "texture",
        )?);
    }
    let dev = &ctx.device;
    ctx.one_shot(|cmd| {
        let color = vk::ImageAspectFlags::COLOR;
        let xfer_w = (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE);
        let xfer_r = (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ);
        for (k, img) in images.iter().enumerate() {
            let (w, h) = (img.extent.width, img.extent.height);
            barrier(dev, cmd, img.image, color, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                (vk::PipelineStageFlags2::TOP_OF_PIPE, vk::AccessFlags2::NONE), xfer_w, (0, img.mips));
            unsafe {
                dev.cmd_copy_buffer_to_image(cmd, staging.buf, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[vk::BufferImageCopy {
                    buffer_offset: offsets[k],
                    buffer_row_length: 0,
                    buffer_image_height: 0,
                    image_subresource: vk::ImageSubresourceLayers { aspect_mask: color, mip_level: 0, base_array_layer: 0, layer_count: 1 },
                    image_offset: vk::Offset3D::default(),
                    image_extent: vk::Extent3D { width: w, height: h, depth: 1 },
                }]);
            }
            let (mut mw, mut mh) = (w as i32, h as i32);
            for level in 1..img.mips {
                barrier(dev, cmd, img.image, color, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, xfer_w, xfer_r, (level - 1, 1));
                let (nw, nh) = ((mw / 2).max(1), (mh / 2).max(1));
                let blit = vk::ImageBlit {
                    src_subresource: vk::ImageSubresourceLayers { aspect_mask: color, mip_level: level - 1, base_array_layer: 0, layer_count: 1 },
                    src_offsets: [vk::Offset3D::default(), vk::Offset3D { x: mw, y: mh, z: 1 }],
                    dst_subresource: vk::ImageSubresourceLayers { aspect_mask: color, mip_level: level, base_array_layer: 0, layer_count: 1 },
                    dst_offsets: [vk::Offset3D::default(), vk::Offset3D { x: nw, y: nh, z: 1 }],
                };
                unsafe {
                    dev.cmd_blit_image(cmd, img.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, img.image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &[blit], vk::Filter::LINEAR);
                }
                barrier(dev, cmd, img.image, color, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, xfer_r,
                    (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ), (level - 1, 1));
                mw = nw;
                mh = nh;
            }
            barrier(dev, cmd, img.image, color, vk::ImageLayout::TRANSFER_DST_OPTIMAL, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL, xfer_w,
                (vk::PipelineStageFlags2::FRAGMENT_SHADER, vk::AccessFlags2::SHADER_SAMPLED_READ), (img.mips - 1, 1));
        }
    })?;
    staging.destroy(ctx);
    Ok(images)
}
