//! Minimal Vulkan 1.3 context + resource helpers shared by the viewport and the
//! Vulkan path tracer. GPUs are ordered by PCI bus id so that GPU indices match
//! `nvidia-smi` and the CUDA backend.

use anyhow::{anyhow, bail, Context, Result};
use ash::vk;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc};
use gpu_allocator::MemoryLocation;
use std::ffi::{c_char, CStr};
use std::mem::ManuallyDrop;
use std::sync::{Arc, Mutex};

#[derive(Clone, Debug)]
pub struct GpuInfo {
    pub index: usize,
    pub name: String,
    pub vram: u64,
    pub pci_bus: u32,
}

pub struct Ctx {
    pub entry: ash::Entry,
    pub instance: ash::Instance,
    pub pdev: vk::PhysicalDevice,
    pub device: ash::Device,
    pub queue: vk::Queue,
    pub qfamily: u32,
    pub allocator: ManuallyDrop<Arc<Mutex<Allocator>>>,
    pub pool: vk::CommandPool,
    pub info: GpuInfo,
    pub limits: vk::PhysicalDeviceLimits,
    pub multi_draw_indirect: bool,
    pub wireframe: bool,
}

unsafe impl Send for Ctx {}
unsafe impl Sync for Ctx {}

pub fn create_instance(entry: &ash::Entry, extra_exts: &[*const c_char]) -> Result<ash::Instance> {
    let app = vk::ApplicationInfo::default()
        .application_name(c"ClaudeView")
        .engine_name(c"ClaudeView")
        .api_version(vk::API_VERSION_1_3);
    let mut exts: Vec<*const c_char> = extra_exts.to_vec();
    let available = unsafe { entry.enumerate_instance_extension_properties(None)? };
    let has = |n: &CStr| available.iter().any(|e| e.extension_name_as_c_str().ok() == Some(n));
    if has(c"VK_KHR_get_physical_device_properties2") {
        exts.push(c"VK_KHR_get_physical_device_properties2".as_ptr());
    }
    let mut layers = Vec::new();
    if std::env::var_os("CV_VALIDATION").is_some() {
        layers.push(c"VK_LAYER_KHRONOS_validation".as_ptr());
    }
    let info = vk::InstanceCreateInfo::default()
        .application_info(&app)
        .enabled_extension_names(&exts)
        .enabled_layer_names(&layers);
    Ok(unsafe { entry.create_instance(&info, None) }.context("vkCreateInstance")?)
}

/// All Vulkan GPUs, sorted by PCI bus (same order as nvidia-smi).
pub fn enumerate(instance: &ash::Instance) -> Result<Vec<(vk::PhysicalDevice, GpuInfo)>> {
    let pdevs = unsafe { instance.enumerate_physical_devices()? };
    let mut out = Vec::new();
    for pd in pdevs {
        let props = unsafe { instance.get_physical_device_properties(pd) };
        if props.device_type == vk::PhysicalDeviceType::CPU || props.api_version < vk::API_VERSION_1_3 {
            continue;
        }
        let exts = unsafe { instance.enumerate_device_extension_properties(pd)? };
        let has_pci = exts.iter().any(|e| e.extension_name_as_c_str().ok() == Some(c"VK_EXT_pci_bus_info"));
        let mut pci = vk::PhysicalDevicePCIBusInfoPropertiesEXT::default();
        let mut p2 = vk::PhysicalDeviceProperties2::default();
        if has_pci {
            p2 = p2.push_next(&mut pci);
        }
        unsafe { instance.get_physical_device_properties2(pd, &mut p2) };
        let mem = unsafe { instance.get_physical_device_memory_properties(pd) };
        let vram = mem.memory_heaps[..mem.memory_heap_count as usize]
            .iter()
            .filter(|h| h.flags.contains(vk::MemoryHeapFlags::DEVICE_LOCAL))
            .map(|h| h.size)
            .max()
            .unwrap_or(0);
        let name = props.device_name_as_c_str().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
        let bus = if has_pci { pci.pci_domain << 16 | pci.pci_bus << 8 | pci.pci_device } else { u32::MAX };
        out.push((pd, GpuInfo { index: 0, name, vram, pci_bus: bus }));
    }
    out.sort_by_key(|(_, g)| g.pci_bus);
    for (i, (_, g)) in out.iter_mut().enumerate() {
        g.index = i;
    }
    Ok(out)
}

pub fn list_gpus() -> Result<Vec<GpuInfo>> {
    let entry = unsafe { ash::Entry::load()? };
    let instance = create_instance(&entry, &[])?;
    let r = enumerate(&instance).map(|v| v.into_iter().map(|(_, g)| g).collect());
    unsafe { instance.destroy_instance(None) };
    r
}

/// `None` = auto (GPU with the most VRAM).
pub fn pick_gpu(list: &[(vk::PhysicalDevice, GpuInfo)], want: Option<usize>) -> Result<usize> {
    if list.is_empty() {
        bail!("no Vulkan 1.3 GPU found");
    }
    match want {
        Some(i) if i < list.len() => Ok(i),
        Some(i) => bail!("GPU {i} does not exist ({} GPUs found)", list.len()),
        None => Ok(list.iter().enumerate().max_by_key(|(i, (_, g))| (g.vram, usize::MAX - i)).unwrap().0),
    }
}

impl Ctx {
    /// `surface_exts`: instance extensions required for presenting (empty = headless).
    /// `present_check`: optional callback deciding whether a queue family can present.
    pub fn new(
        gpu: Option<usize>,
        surface_exts: &[*const c_char],
        present_check: Option<&dyn Fn(&ash::Entry, &ash::Instance, vk::PhysicalDevice, u32) -> bool>,
    ) -> Result<(Ctx, impl FnOnce(&Ctx))> {
        let entry = unsafe { ash::Entry::load().context("Vulkan loader not found (vulkan-1.dll)")? };
        let instance = create_instance(&entry, surface_exts)?;
        let list = enumerate(&instance)?;
        let idx = pick_gpu(&list, gpu)?;
        let (pdev, info) = list[idx].clone();
        let props = unsafe { instance.get_physical_device_properties(pdev) };

        let qprops = unsafe { instance.get_physical_device_queue_family_properties(pdev) };
        let qfamily = qprops
            .iter()
            .enumerate()
            .position(|(i, q)| {
                q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE)
                    && present_check.map(|f| f(&entry, &instance, pdev, i as u32)).unwrap_or(true)
            })
            .ok_or_else(|| anyhow!("no graphics+compute queue"))? as u32;

        // Query & enable features.
        let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
        let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
        let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f12).push_next(&mut f13);
        unsafe { instance.get_physical_device_features2(pdev, &mut f2) };
        let base = f2.features;
        if f13.dynamic_rendering == 0 || f13.synchronization2 == 0 {
            bail!("GPU lacks dynamicRendering/synchronization2");
        }
        let features = vk::PhysicalDeviceFeatures::default()
            .multi_draw_indirect(base.multi_draw_indirect != 0)
            .draw_indirect_first_instance(base.draw_indirect_first_instance != 0)
            .fill_mode_non_solid(base.fill_mode_non_solid != 0)
            .sampler_anisotropy(base.sampler_anisotropy != 0)
            .shader_int16(base.shader_int16 != 0);
        let mut e12 = vk::PhysicalDeviceVulkan12Features::default()
            .descriptor_indexing(f12.descriptor_indexing != 0)
            .runtime_descriptor_array(f12.runtime_descriptor_array != 0)
            .shader_sampled_image_array_non_uniform_indexing(f12.shader_sampled_image_array_non_uniform_indexing != 0)
            .descriptor_binding_partially_bound(f12.descriptor_binding_partially_bound != 0)
            .descriptor_binding_variable_descriptor_count(f12.descriptor_binding_variable_descriptor_count != 0)
            .storage_buffer8_bit_access(f12.storage_buffer8_bit_access != 0)
            .scalar_block_layout(f12.scalar_block_layout != 0);
        let mut e11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut q11 = vk::PhysicalDeviceVulkan11Features::default();
        let mut fq = vk::PhysicalDeviceFeatures2::default().push_next(&mut q11);
        unsafe { instance.get_physical_device_features2(pdev, &mut fq) };
        e11 = e11
            .storage_buffer16_bit_access(q11.storage_buffer16_bit_access != 0)
            .uniform_and_storage_buffer16_bit_access(q11.uniform_and_storage_buffer16_bit_access != 0)
            .shader_draw_parameters(q11.shader_draw_parameters != 0);
        let mut e13 = vk::PhysicalDeviceVulkan13Features::default()
            .dynamic_rendering(true)
            .synchronization2(true)
            .maintenance4(f13.maintenance4 != 0);
        let mut dev_exts: Vec<*const c_char> = Vec::new();
        if !surface_exts.is_empty() {
            dev_exts.push(ash::khr::swapchain::NAME.as_ptr());
        }
        let prio = [1.0f32];
        let qinfo = [vk::DeviceQueueCreateInfo::default().queue_family_index(qfamily).queue_priorities(&prio)];
        let dinfo = vk::DeviceCreateInfo::default()
            .queue_create_infos(&qinfo)
            .enabled_extension_names(&dev_exts)
            .enabled_features(&features)
            .push_next(&mut e11)
            .push_next(&mut e12)
            .push_next(&mut e13);
        let device = unsafe { instance.create_device(pdev, &dinfo, None) }.context("vkCreateDevice")?;
        let queue = unsafe { device.get_device_queue(qfamily, 0) };
        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: instance.clone(),
            device: device.clone(),
            physical_device: pdev,
            debug_settings: Default::default(),
            buffer_device_address: false,
            allocation_sizes: Default::default(),
        })
        .map_err(|e| anyhow!("gpu-allocator: {e}"))?;
        let pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(qfamily)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )?
        };
        let ctx = Ctx {
            entry,
            instance,
            pdev,
            device,
            queue,
            qfamily,
            allocator: ManuallyDrop::new(Arc::new(Mutex::new(allocator))),
            pool,
            info,
            limits: props.limits,
            multi_draw_indirect: base.multi_draw_indirect != 0,
            wireframe: base.fill_mode_non_solid != 0,
        };
        Ok((ctx, |_c: &Ctx| {}))
    }

    pub fn create_buffer(&self, size: u64, usage: vk::BufferUsageFlags, loc: MemoryLocation, name: &str) -> Result<Buffer> {
        let size = size.max(16);
        let buf = unsafe {
            self.device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)?
        };
        let req = unsafe { self.device.get_buffer_memory_requirements(buf) };
        let alloc = self
            .allocator
            .lock()
            .unwrap()
            .allocate(&AllocationCreateDesc {
                name,
                requirements: req,
                location: loc,
                linear: true,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|e| anyhow!("allocate {name} ({} MB): {e}", size >> 20))?;
        unsafe { self.device.bind_buffer_memory(buf, alloc.memory(), alloc.offset())? };
        Ok(Buffer { buf, alloc: Some(alloc), size })
    }

    /// Device-local buffer filled through a chunked staging buffer.
    pub fn upload_buffer(&self, data: &[u8], usage: vk::BufferUsageFlags, name: &str) -> Result<Buffer> {
        let dst = self.create_buffer(
            data.len() as u64,
            usage | vk::BufferUsageFlags::TRANSFER_DST,
            MemoryLocation::GpuOnly,
            name,
        )?;
        if data.is_empty() {
            return Ok(dst);
        }
        const CHUNK: usize = 64 << 20;
        let mut staging = self.create_buffer(
            (data.len().min(CHUNK)) as u64,
            vk::BufferUsageFlags::TRANSFER_SRC,
            MemoryLocation::CpuToGpu,
            "staging",
        )?;
        for (i, part) in data.chunks(CHUNK).enumerate() {
            staging.mapped()[..part.len()].copy_from_slice(part);
            let off = (i * CHUNK) as u64;
            self.one_shot(|cmd| unsafe {
                self.device.cmd_copy_buffer(
                    cmd,
                    staging.buf,
                    dst.buf,
                    &[vk::BufferCopy { src_offset: 0, dst_offset: off, size: part.len() as u64 }],
                );
            })?;
        }
        staging.destroy(self);
        Ok(dst)
    }

    pub fn one_shot(&self, f: impl FnOnce(vk::CommandBuffer)) -> Result<()> {
        unsafe {
            let cmd = self.device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(self.pool).command_buffer_count(1),
            )?[0];
            self.device.begin_command_buffer(
                cmd,
                &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )?;
            f(cmd);
            self.device.end_command_buffer(cmd)?;
            let fence = self.device.create_fence(&vk::FenceCreateInfo::default(), None)?;
            let cmds = [cmd];
            self.device.queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cmds)], fence)?;
            self.device.wait_for_fences(&[fence], true, u64::MAX)?;
            self.device.destroy_fence(fence, None);
            self.device.free_command_buffers(self.pool, &cmds);
        }
        Ok(())
    }

    pub fn create_image(
        &self,
        extent: vk::Extent2D,
        format: vk::Format,
        usage: vk::ImageUsageFlags,
        samples: vk::SampleCountFlags,
        mips: u32,
        name: &str,
    ) -> Result<Image> {
        let aspect = if format == vk::Format::D32_SFLOAT { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR };
        let image = unsafe {
            self.device.create_image(
                &vk::ImageCreateInfo::default()
                    .image_type(vk::ImageType::TYPE_2D)
                    .format(format)
                    .extent(vk::Extent3D { width: extent.width, height: extent.height, depth: 1 })
                    .mip_levels(mips)
                    .array_layers(1)
                    .samples(samples)
                    .tiling(vk::ImageTiling::OPTIMAL)
                    .usage(usage),
                None,
            )?
        };
        let req = unsafe { self.device.get_image_memory_requirements(image) };
        let alloc = self
            .allocator
            .lock()
            .unwrap()
            .allocate(&AllocationCreateDesc {
                name,
                requirements: req,
                location: MemoryLocation::GpuOnly,
                linear: false,
                allocation_scheme: AllocationScheme::GpuAllocatorManaged,
            })
            .map_err(|e| anyhow!("allocate image {name}: {e}"))?;
        unsafe { self.device.bind_image_memory(image, alloc.memory(), alloc.offset())? };
        let view = unsafe {
            self.device.create_image_view(
                &vk::ImageViewCreateInfo::default()
                    .image(image)
                    .view_type(vk::ImageViewType::TYPE_2D)
                    .format(format)
                    .subresource_range(vk::ImageSubresourceRange {
                        aspect_mask: aspect,
                        base_mip_level: 0,
                        level_count: mips,
                        base_array_layer: 0,
                        layer_count: 1,
                    }),
                None,
            )?
        };
        Ok(Image { image, view, alloc: Some(alloc), extent, format, mips })
    }

    pub fn shader_module(&self, words: &[u32]) -> Result<vk::ShaderModule> {
        Ok(unsafe { self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(words), None)? })
    }

    pub fn free_alloc(&self, a: Allocation) {
        let _ = self.allocator.lock().unwrap().free(a);
    }

    pub fn destroy(&mut self) {
        unsafe {
            let _ = self.device.device_wait_idle();
            self.device.destroy_command_pool(self.pool, None);
            ManuallyDrop::drop(&mut self.allocator);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

pub struct Buffer {
    pub buf: vk::Buffer,
    pub alloc: Option<Allocation>,
    pub size: u64,
}

impl Buffer {
    pub fn mapped(&mut self) -> &mut [u8] {
        self.alloc.as_mut().unwrap().mapped_slice_mut().expect("buffer not host visible")
    }
    pub fn destroy(&mut self, ctx: &Ctx) {
        unsafe { ctx.device.destroy_buffer(self.buf, None) };
        if let Some(a) = self.alloc.take() {
            ctx.free_alloc(a);
        }
        self.buf = vk::Buffer::null();
    }
}

pub struct Image {
    pub image: vk::Image,
    pub view: vk::ImageView,
    pub alloc: Option<Allocation>,
    pub extent: vk::Extent2D,
    #[allow(dead_code)]
    pub format: vk::Format,
    pub mips: u32,
}

impl Image {
    pub fn destroy(&mut self, ctx: &Ctx) {
        unsafe {
            ctx.device.destroy_image_view(self.view, None);
            ctx.device.destroy_image(self.image, None);
        }
        if let Some(a) = self.alloc.take() {
            ctx.free_alloc(a);
        }
    }
}

pub fn barrier(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    image: vk::Image,
    aspect: vk::ImageAspectFlags,
    old: vk::ImageLayout,
    new: vk::ImageLayout,
    src: (vk::PipelineStageFlags2, vk::AccessFlags2),
    dst: (vk::PipelineStageFlags2, vk::AccessFlags2),
    mips: (u32, u32),
) {
    let b = [vk::ImageMemoryBarrier2::default()
        .src_stage_mask(src.0)
        .src_access_mask(src.1)
        .dst_stage_mask(dst.0)
        .dst_access_mask(dst.1)
        .old_layout(old)
        .new_layout(new)
        .image(image)
        .subresource_range(vk::ImageSubresourceRange {
            aspect_mask: aspect,
            base_mip_level: mips.0,
            level_count: mips.1,
            base_array_layer: 0,
            layer_count: 1,
        })];
    unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&b)) };
}

pub fn memory_barrier(
    device: &ash::Device,
    cmd: vk::CommandBuffer,
    src: (vk::PipelineStageFlags2, vk::AccessFlags2),
    dst: (vk::PipelineStageFlags2, vk::AccessFlags2),
) {
    let b = [vk::MemoryBarrier2::default()
        .src_stage_mask(src.0)
        .src_access_mask(src.1)
        .dst_stage_mask(dst.0)
        .dst_access_mask(dst.1)];
    unsafe { device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&b)) };
}
