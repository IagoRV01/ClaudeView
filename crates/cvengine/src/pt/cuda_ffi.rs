//! Tiny dynamic binding to the CUDA *driver* API (nvcuda.dll / libcuda.so).
//! No CUDA toolkit is needed at build or run time.
#![allow(non_snake_case)]

use anyhow::{anyhow, bail, Result};
use libloading::Library;
use std::ffi::{c_char, c_void, CStr};
use std::sync::OnceLock;

pub type CuResult = i32;
pub type CuDevice = i32;
pub type CuContext = *mut c_void;
pub type CuModule = *mut c_void;
pub type CuFunction = *mut c_void;
pub type CuDevicePtr = u64;

macro_rules! cuda_api {
    ($($name:ident : fn($($arg:ty),*);)*) => {
        #[allow(non_snake_case)]
        pub struct Cuda {
            _lib: Library,
            $(pub $name: unsafe extern "C" fn($($arg),*) -> CuResult,)*
        }
        impl Cuda {
            fn load() -> Result<Cuda> {
                let names: &[&str] = if cfg!(windows) { &["nvcuda.dll"] } else { &["libcuda.so.1", "libcuda.so"] };
                let mut last = None;
                for n in names {
                    match unsafe { Library::new(n) } {
                        Ok(lib) => unsafe {
                            $(
                                let $name = *lib
                                    .get::<unsafe extern "C" fn($($arg),*) -> CuResult>(concat!(stringify!($name), "\0").as_bytes())
                                    .map_err(|e| anyhow!("CUDA symbol {}: {e}", stringify!($name)))?;
                            )*
                            return Ok(Cuda { _lib: lib, $($name,)* });
                        },
                        Err(e) => last = Some(e),
                    }
                }
                bail!("CUDA driver not found: {:?}", last)
            }
        }
    };
}

cuda_api! {
    cuInit: fn(u32);
    cuDeviceGetCount: fn(*mut i32);
    cuDeviceGet: fn(*mut CuDevice, i32);
    cuDeviceGetName: fn(*mut c_char, i32, CuDevice);
    cuDeviceGetAttribute: fn(*mut i32, i32, CuDevice);
    cuDeviceTotalMem_v2: fn(*mut usize, CuDevice);
    cuDevicePrimaryCtxRetain: fn(*mut CuContext, CuDevice);
    cuDevicePrimaryCtxRelease_v2: fn(CuDevice);
    cuCtxSetCurrent: fn(CuContext);
    cuCtxSynchronize: fn();
    cuModuleLoadDataEx: fn(*mut CuModule, *const c_void, u32, *mut i32, *mut *mut c_void);
    cuModuleGetFunction: fn(*mut CuFunction, CuModule, *const c_char);
    cuModuleUnload: fn(CuModule);
    cuMemAlloc_v2: fn(*mut CuDevicePtr, usize);
    cuMemFree_v2: fn(CuDevicePtr);
    cuMemcpyHtoD_v2: fn(CuDevicePtr, *const c_void, usize);
    cuMemcpyDtoH_v2: fn(*mut c_void, CuDevicePtr, usize);
    cuMemsetD8_v2: fn(CuDevicePtr, u8, usize);
    cuLaunchKernel: fn(CuFunction, u32, u32, u32, u32, u32, u32, u32, *mut c_void, *mut *mut c_void, *mut *mut c_void);
    cuGetErrorString: fn(CuResult, *mut *const c_char);
}

pub const ATTR_PCI_BUS_ID: i32 = 33;
pub const ATTR_PCI_DEVICE_ID: i32 = 34;
pub const ATTR_PCI_DOMAIN_ID: i32 = 50;

static CUDA: OnceLock<std::result::Result<Cuda, String>> = OnceLock::new();

pub fn cuda() -> Result<&'static Cuda> {
    CUDA.get_or_init(|| {
        let c = Cuda::load().map_err(|e| format!("{e:#}"))?;
        let r = unsafe { (c.cuInit)(0) };
        if r != 0 {
            return Err(format!("cuInit failed ({r})"));
        }
        Ok(c)
    })
    .as_ref()
    .map_err(|e| anyhow!("{e}"))
}

pub fn check(r: CuResult, what: &str) -> Result<()> {
    if r == 0 {
        return Ok(());
    }
    let mut s: *const c_char = std::ptr::null();
    let msg = unsafe {
        if let Ok(c) = cuda() {
            (c.cuGetErrorString)(r, &mut s);
        }
        if s.is_null() { format!("error {r}") } else { CStr::from_ptr(s).to_string_lossy().into_owned() }
    };
    bail!("{what}: {msg}")
}

#[derive(Clone, Debug)]
pub struct CudaDevice {
    pub index: usize,
    pub ordinal: CuDevice,
    pub name: String,
    pub vram: u64,
    pub pci: u32,
}

/// CUDA devices sorted by PCI bus id (same order as nvidia-smi and the Vulkan list).
pub fn devices() -> Result<Vec<CudaDevice>> {
    let c = cuda()?;
    let mut n = 0;
    check(unsafe { (c.cuDeviceGetCount)(&mut n) }, "cuDeviceGetCount")?;
    let mut out = Vec::new();
    for i in 0..n {
        let mut d = 0;
        check(unsafe { (c.cuDeviceGet)(&mut d, i) }, "cuDeviceGet")?;
        let mut name = [0 as c_char; 256];
        unsafe { (c.cuDeviceGetName)(name.as_mut_ptr(), 256, d) };
        let mut mem = 0usize;
        unsafe { (c.cuDeviceTotalMem_v2)(&mut mem, d) };
        let attr = |a| {
            let mut v = 0;
            unsafe { (c.cuDeviceGetAttribute)(&mut v, a, d) };
            v as u32
        };
        let pci = attr(ATTR_PCI_DOMAIN_ID) << 16 | attr(ATTR_PCI_BUS_ID) << 8 | attr(ATTR_PCI_DEVICE_ID);
        out.push(CudaDevice {
            index: 0,
            ordinal: d,
            name: unsafe { CStr::from_ptr(name.as_ptr()) }.to_string_lossy().into_owned(),
            vram: mem as u64,
            pci,
        });
    }
    out.sort_by_key(|d| d.pci);
    for (i, d) in out.iter_mut().enumerate() {
        d.index = i;
    }
    Ok(out)
}
