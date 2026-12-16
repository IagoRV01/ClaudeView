//! CUDA backend for the path tracer. Loads the embedded PTX through the driver JIT.

use super::cuda_ffi::{check, cuda, devices, CuContext, CuDevice, CuDevicePtr, CuFunction, CuModule};
use super::{nonempty, worker_loop, GpuParams, Shared, TileRenderer, TraceData};
use anyhow::{bail, Result};
use std::ffi::c_void;

const PTX: &str = include_str!("../../cuda/pathtrace.ptx");

#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct KParams {
    p: GpuParams,
    ptrs: [u64; 14],
    tile: [u32; 4],
    smp: [u32; 4],
}

pub struct CudaTracer {
    dev: CuDevice,
    ctx: CuContext,
    module: CuModule,
    func: CuFunction,
    bufs: Vec<CuDevicePtr>,
    accum: CuDevicePtr,
    aux: CuDevicePtr,
    host: Vec<[f32; 4]>,
    params: GpuParams,
    label: String,
}

pub fn run_worker(shared: &Shared, gpu: usize) -> Result<()> {
    let mut t = CudaTracer::new(gpu, &shared.data, shared.cfg.tile)?;
    worker_loop(shared, &mut t)
}

impl CudaTracer {
    pub fn new(gpu: usize, d: &TraceData, tile: u32) -> Result<CudaTracer> {
        let c = cuda()?;
        let list = devices()?;
        let Some(info) = list.get(gpu) else {
            bail!("CUDA GPU {gpu} does not exist ({} found)", list.len())
        };
        let dev = info.ordinal;
        let mut ctx = std::ptr::null_mut();
        unsafe {
            check((c.cuDevicePrimaryCtxRetain)(&mut ctx, dev), "cuDevicePrimaryCtxRetain")?;
            check((c.cuCtxSetCurrent)(ctx), "cuCtxSetCurrent")?;
        }
        let mut t = CudaTracer {
            dev,
            ctx,
            module: std::ptr::null_mut(),
            func: std::ptr::null_mut(),
            bufs: Vec::new(),
            accum: 0,
            aux: 0,
            host: vec![[0.0; 4]; (tile * tile * 3) as usize],
            params: d.params,
            label: format!("CUDA GPU {gpu} ({})", info.name),
        };
        let ptx = format!("{PTX}\0");
        unsafe {
            check(
                (c.cuModuleLoadDataEx)(&mut t.module, ptx.as_ptr() as *const c_void, 0, std::ptr::null_mut(), std::ptr::null_mut()),
                "cuModuleLoadDataEx (PTX JIT)",
            )?;
            check((c.cuModuleGetFunction)(&mut t.func, t.module, c"pathtrace".as_ptr()), "cuModuleGetFunction")?;
        }
        let s = &d.scene;
        for data in [
            nonempty(&s.vertices),
            nonempty(&s.tris),
            nonempty(&s.bvh_nodes),
            nonempty(&d.tlas),
            nonempty(&d.tlas_prims),
            nonempty(&d.insts),
            nonempty(&d.mats),
            nonempty(&d.texs),
            nonempty(&s.texels),
            nonempty(&d.lights),
            nonempty(&d.light_nodes),
            nonempty(&d.light_power),
        ] {
            let p = t.alloc(data.len())?;
            t.bufs.push(p);
            unsafe { check((c.cuMemcpyHtoD_v2)(p, data.as_ptr() as *const c_void, data.len()), "cuMemcpyHtoD")? };
        }
        t.accum = t.alloc((tile * tile * 16) as usize)?;
        t.aux = t.alloc((tile * tile * 32) as usize)?;
        Ok(t)
    }

    fn alloc(&mut self, bytes: usize) -> Result<CuDevicePtr> {
        let c = cuda()?;
        let mut p = 0;
        unsafe { check((c.cuMemAlloc_v2)(&mut p, bytes.max(16)), &format!("cuMemAlloc ({} MB)", bytes >> 20))? };
        Ok(p)
    }
}

impl TileRenderer for CudaTracer {
    fn render_batch(&mut self, tile: [u32; 4], start: u32, count: u32, reset: bool) -> Result<(&[[f32; 4]], &[[f32; 4]])> {
        let c = cuda()?;
        let n = (tile[2] * tile[3]) as usize;
        unsafe {
            check((c.cuCtxSetCurrent)(self.ctx), "cuCtxSetCurrent")?;
            if reset {
                check((c.cuMemsetD8_v2)(self.accum, 0, n * 16), "cuMemsetD8")?;
                check((c.cuMemsetD8_v2)(self.aux, 0, n * 32), "cuMemsetD8")?;
            }
            let mut ptrs = [0u64; 14];
            ptrs[..10].copy_from_slice(&self.bufs[..10]);
            ptrs[10] = self.accum;
            ptrs[11] = self.bufs[10];
            ptrs[12] = self.bufs[11];
            ptrs[13] = self.aux;
            let mut kp = KParams { p: self.params, ptrs, tile, smp: [start, count, 0, 0] };
            let mut args = [&mut kp as *mut KParams as *mut c_void];
            check(
                (c.cuLaunchKernel)(
                    self.func,
                    tile[2].div_ceil(8),
                    tile[3].div_ceil(8),
                    1,
                    8,
                    8,
                    1,
                    0,
                    std::ptr::null_mut(),
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "cuLaunchKernel",
            )?;
            check((c.cuCtxSynchronize)(), "kernel")?;
            check(
                (c.cuMemcpyDtoH_v2)(self.host.as_mut_ptr() as *mut c_void, self.accum, n * 16),
                "cuMemcpyDtoH",
            )?;
            check(
                (c.cuMemcpyDtoH_v2)(self.host[n..].as_mut_ptr() as *mut c_void, self.aux, n * 32),
                "cuMemcpyDtoH",
            )?;
        }
        Ok(self.host[..n * 3].split_at(n))
    }

    fn label(&self) -> String {
        self.label.clone()
    }

    fn set_params(&mut self, p: &GpuParams) {
        self.params = *p;
    }
}

impl Drop for CudaTracer {
    fn drop(&mut self) {
        if let Ok(c) = cuda() {
            unsafe {
                (c.cuCtxSetCurrent)(self.ctx);
                for &b in &self.bufs {
                    (c.cuMemFree_v2)(b);
                }
                if self.aux != 0 {
                    (c.cuMemFree_v2)(self.aux);
                }
                if self.accum != 0 {
                    (c.cuMemFree_v2)(self.accum);
                }
                if !self.module.is_null() {
                    (c.cuModuleUnload)(self.module);
                }
                (c.cuDevicePrimaryCtxRelease_v2)(self.dev);
            }
        }
    }
}
