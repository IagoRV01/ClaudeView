"""Compile crates/cvengine/cuda/pathtrace.cu to PTX with NVRTC.

The resulting PTX is committed to the repo and embedded in the engine, so users
only need the NVIDIA driver at runtime. You only need this script if you change
the CUDA kernel.

NVRTC without installing the CUDA toolkit:
    pip download --no-deps --only-binary=:all: nvidia-cuda-nvrtc-cu12 -d nvrtc
    (unzip the wheel; the DLL/.so is in nvidia/cuda_nvrtc/bin or lib)

Usage:
    python tools/build_ptx.py <path-to-nvrtc64_120_0.dll | libnvrtc.so.12> [arch]
"""
import ctypes
import os
import sys

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
src_path = os.path.join(root, "crates", "cvengine", "cuda", "pathtrace.cu")
out_path = os.path.join(root, "crates", "cvengine", "cuda", "pathtrace.ptx")

lib_path = sys.argv[1]
arch = sys.argv[2] if len(sys.argv) > 2 else "compute_75"
if os.name == "nt":
    os.add_dll_directory(os.path.dirname(os.path.abspath(lib_path)))
    os.environ["PATH"] = os.path.dirname(os.path.abspath(lib_path)) + os.pathsep + os.environ["PATH"]
nvrtc = ctypes.CDLL(lib_path)

src = open(src_path, "rb").read()
prog = ctypes.c_void_p()


def check(r, what):
    if r != 0:
        nvrtc.nvrtcGetErrorString.restype = ctypes.c_char_p
        raise SystemExit(f"{what}: {nvrtc.nvrtcGetErrorString(r).decode()}")


check(nvrtc.nvrtcCreateProgram(ctypes.byref(prog), src, b"pathtrace.cu", 0, None, None), "create")
opts = [f"--gpu-architecture={arch}".encode(), b"--use_fast_math", b"-default-device", b"--std=c++17"]
arr = (ctypes.c_char_p * len(opts))(*opts)
r = nvrtc.nvrtcCompileProgram(prog, len(opts), arr)
log_size = ctypes.c_size_t()
nvrtc.nvrtcGetProgramLogSize(prog, ctypes.byref(log_size))
log = ctypes.create_string_buffer(log_size.value)
nvrtc.nvrtcGetProgramLog(prog, log)
if log.value.strip():
    print(log.value.decode())
check(r, "compile")
size = ctypes.c_size_t()
nvrtc.nvrtcGetPTXSize(prog, ctypes.byref(size))
ptx = ctypes.create_string_buffer(size.value)
nvrtc.nvrtcGetPTX(prog, ptx)
open(out_path, "wb").write(ptx.value)
print(f"wrote {out_path} ({len(ptx.value)} bytes, {arch})")
