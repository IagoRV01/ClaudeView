//! Vulkan compute backend for the path tracer (one VkDevice per GPU, headless).

use super::{nonempty, worker_loop, Push, Shared, TileRenderer, TraceData};
use crate::vk::{memory_barrier, Buffer, Ctx};
use anyhow::Result;
use ash::vk;
use gpu_allocator::MemoryLocation;

const SPV: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/pathtrace.spv"));

pub struct VkTracer {
    ctx: Ctx,
    bufs: Vec<Buffer>,
    accum: Buffer,
    aux: Buffer,
    readback: Buffer,
    dsl: vk::DescriptorSetLayout,
    pool: vk::DescriptorPool,
    set: vk::DescriptorSet,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    cmd: vk::CommandBuffer,
    fence: vk::Fence,
    label: String,
}

pub fn run_worker(shared: &Shared, gpu: usize) -> Result<()> {
    let mut t = VkTracer::new(gpu, &shared.data, shared.cfg.tile)?;
    worker_loop(shared, &mut t)
}

impl VkTracer {
    pub fn new(gpu: usize, d: &TraceData, tile: u32) -> Result<VkTracer> {
        let (ctx, _) = Ctx::new(Some(gpu), &[], None)?;
        let s = &d.scene;
        let st = vk::BufferUsageFlags::STORAGE_BUFFER;
        let mut bufs = Vec::new();
        let mut params = ctx.create_buffer(128, vk::BufferUsageFlags::UNIFORM_BUFFER, MemoryLocation::CpuToGpu, "pt params")?;
        params.mapped()[..128].copy_from_slice(bytemuck::bytes_of(&d.params));
        bufs.push(params);
        for (name, data) in [
            ("verts", nonempty(&s.vertices)),
            ("tris", nonempty(&s.tris)),
            ("blas", nonempty(&s.bvh_nodes)),
            ("tlas", nonempty(&d.tlas)),
            ("tlas_prims", nonempty(&d.tlas_prims)),
            ("insts", nonempty(&d.insts)),
            ("mats", nonempty(&d.mats)),
            ("texs", nonempty(&d.texs)),
            ("texels", nonempty(&s.texels)),
            ("lights", nonempty(&d.lights)),
            ("light_nodes", nonempty(&d.light_nodes)),
            ("light_power", nonempty(&d.light_power)),
        ] {
            bufs.push(ctx.upload_buffer(data, st, name)?);
        }
        let tile_bytes = (tile as u64 * tile as u64) * 16;
        let accum = ctx.create_buffer(
            tile_bytes,
            st | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuOnly,
            "accum",
        )?;
        let aux = ctx.create_buffer(
            tile_bytes * 2,
            st | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuOnly,
            "aux",
        )?;
        let readback =
            ctx.create_buffer(tile_bytes * 3, vk::BufferUsageFlags::TRANSFER_DST, MemoryLocation::GpuToCpu, "readback")?;

        let dev = &ctx.device;
        let bindings: Vec<vk::DescriptorSetLayoutBinding> = (0..15)
            .map(|i| {
                vk::DescriptorSetLayoutBinding::default()
                    .binding(i)
                    .descriptor_type(if i == 0 { vk::DescriptorType::UNIFORM_BUFFER } else { vk::DescriptorType::STORAGE_BUFFER })
                    .descriptor_count(1)
                    .stage_flags(vk::ShaderStageFlags::COMPUTE)
            })
            .collect();
        unsafe {
            let dsl = dev.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)?;
            let sizes = [
                vk::DescriptorPoolSize { ty: vk::DescriptorType::UNIFORM_BUFFER, descriptor_count: 1 },
                vk::DescriptorPoolSize { ty: vk::DescriptorType::STORAGE_BUFFER, descriptor_count: 14 },
            ];
            let pool = dev.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None)?;
            let dsls = [dsl];
            let set = dev.allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&dsls))?[0];
            // Binding order: 0 params, 1..=10 scene data, 11 accum, 12 light nodes, 13 light power.
            let info = |b: vk::Buffer| [vk::DescriptorBufferInfo { buffer: b, offset: 0, range: vk::WHOLE_SIZE }];
            let mut infos: Vec<[vk::DescriptorBufferInfo; 1]> = bufs[..11].iter().map(|b| info(b.buf)).collect();
            infos.push(info(accum.buf));
            infos.push(info(bufs[11].buf));
            infos.push(info(bufs[12].buf));
            infos.push(info(aux.buf));
            let writes: Vec<vk::WriteDescriptorSet> = infos
                .iter()
                .enumerate()
                .map(|(i, info)| {
                    vk::WriteDescriptorSet::default()
                        .dst_set(set)
                        .dst_binding(i as u32)
                        .descriptor_type(if i == 0 { vk::DescriptorType::UNIFORM_BUFFER } else { vk::DescriptorType::STORAGE_BUFFER })
                        .buffer_info(info)
                })
                .collect();
            dev.update_descriptor_sets(&writes, &[]);
            let pcr = [vk::PushConstantRange { stage_flags: vk::ShaderStageFlags::COMPUTE, offset: 0, size: 32 }];
            let layout = dev.create_pipeline_layout(
                &vk::PipelineLayoutCreateInfo::default().set_layouts(&dsls).push_constant_ranges(&pcr),
                None,
            )?;
            let words: Vec<u32> = SPV.chunks_exact(4).map(|c| u32::from_le_bytes(c.try_into().unwrap())).collect();
            let module = ctx.shader_module(&words)?;
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(module)
                .name(c"main");
            let pipeline = dev
                .create_compute_pipelines(vk::PipelineCache::null(), &[vk::ComputePipelineCreateInfo::default().stage(stage).layout(layout)], None)
                .map_err(|(_, e)| e)?[0];
            dev.destroy_shader_module(module, None);
            let cmd = dev.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(ctx.pool).command_buffer_count(1),
            )?[0];
            let fence = dev.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let label = format!("Vulkan GPU {} ({})", ctx.info.index, ctx.info.name);
            Ok(VkTracer { ctx, bufs, accum, aux, readback, dsl, pool, set, layout, pipeline, cmd, fence, label })
        }
    }
}

impl TileRenderer for VkTracer {
    fn render_batch(&mut self, tile: [u32; 4], start: u32, count: u32, reset: bool) -> Result<(&[[f32; 4]], &[[f32; 4]])> {
        let dev = &self.ctx.device;
        let n = (tile[2] * tile[3]) as usize;
        let bytes = (n * 16) as u64;
        unsafe {
            dev.reset_command_buffer(self.cmd, vk::CommandBufferResetFlags::empty())?;
            dev.begin_command_buffer(self.cmd, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))?;
            if reset {
                dev.cmd_fill_buffer(self.cmd, self.accum.buf, 0, vk::WHOLE_SIZE, 0);
                dev.cmd_fill_buffer(self.cmd, self.aux.buf, 0, vk::WHOLE_SIZE, 0);
                memory_barrier(
                    dev,
                    self.cmd,
                    (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE),
                    (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE),
                );
            }
            dev.cmd_bind_pipeline(self.cmd, vk::PipelineBindPoint::COMPUTE, self.pipeline);
            dev.cmd_bind_descriptor_sets(self.cmd, vk::PipelineBindPoint::COMPUTE, self.layout, 0, &[self.set], &[]);
            let push = Push { tile, smp: [start, count, 0, 0] };
            dev.cmd_push_constants(self.cmd, self.layout, vk::ShaderStageFlags::COMPUTE, 0, bytemuck::bytes_of(&push));
            dev.cmd_dispatch(self.cmd, tile[2].div_ceil(8), tile[3].div_ceil(8), 1);
            memory_barrier(
                dev,
                self.cmd,
                (vk::PipelineStageFlags2::COMPUTE_SHADER, vk::AccessFlags2::SHADER_STORAGE_WRITE),
                (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_READ),
            );
            dev.cmd_copy_buffer(self.cmd, self.accum.buf, self.readback.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: 0, size: bytes }]);
            dev.cmd_copy_buffer(self.cmd, self.aux.buf, self.readback.buf, &[vk::BufferCopy { src_offset: 0, dst_offset: bytes, size: bytes * 2 }]);
            memory_barrier(
                dev,
                self.cmd,
                (vk::PipelineStageFlags2::TRANSFER, vk::AccessFlags2::TRANSFER_WRITE),
                (vk::PipelineStageFlags2::HOST, vk::AccessFlags2::HOST_READ),
            );
            dev.end_command_buffer(self.cmd)?;
            let cmds = [self.cmd];
            dev.queue_submit(self.ctx.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], self.fence)?;
            dev.wait_for_fences(&[self.fence], true, u64::MAX)?;
            dev.reset_fences(&[self.fence])?;
        }
        let data: &[[f32; 4]] = bytemuck::cast_slice(&self.readback.mapped()[..n * 48]);
        Ok(data.split_at(n))
    }

    fn label(&self) -> String {
        self.label.clone()
    }

    fn set_params(&mut self, p: &super::GpuParams) {
        // Safe: render_batch always waits for its fence, so the GPU is not reading it.
        self.bufs[0].mapped()[..128].copy_from_slice(bytemuck::bytes_of(p));
    }
}

impl Drop for VkTracer {
    fn drop(&mut self) {
        unsafe {
            let dev = &self.ctx.device;
            let _ = dev.device_wait_idle();
            dev.destroy_fence(self.fence, None);
            dev.destroy_pipeline(self.pipeline, None);
            dev.destroy_pipeline_layout(self.layout, None);
            dev.destroy_descriptor_pool(self.pool, None);
            dev.destroy_descriptor_set_layout(self.dsl, None);
        }
        let ctx = &self.ctx;
        for b in &mut self.bufs {
            b.destroy(ctx);
        }
        self.accum.destroy(ctx);
        self.readback.destroy(ctx);
        self.aux.destroy(ctx);
        self.ctx.destroy();
    }
}
