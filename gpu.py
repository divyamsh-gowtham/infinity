#!/usr/bin/env python3
"""
GPU inference for ProInspect.

The board has no DLA and no PVA (both nvdla0/nvdla1 and pva0 are `disabled`
in the device tree), so the integrated GPU is the only inference engine we
have. This module is the single place that talks to it.

There is no pip on this appliance and no pycuda package in apt, so CUDA
memory is managed through ctypes against libcudart directly. TensorRT 10
accepts raw integer device pointers via set_tensor_address, so that is all
the binding we actually need - no third-party package, nothing to install,
nothing to break on the next JetPack bump.

    from gpu import TRTEngine, build_engine
    eng = TRTEngine("models/ocrnet.engine")
    out = eng.infer(frame)          # numpy in, numpy out
"""

import ctypes
import os
import pathlib
import subprocess
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
MODELS = HERE / "models"
TRTEXEC = "/usr/src/tensorrt/bin/trtexec"

# cudaMemcpyKind
H2D = 1
D2H = 2


class CudaError(RuntimeError):
    pass


class _Cuda:
    """Minimal ctypes binding to the CUDA runtime. Only what inference needs."""

    def __init__(self):
        self.lib = ctypes.CDLL("libcudart.so")
        # Declaring argtypes is not optional: without them ctypes truncates
        # 64-bit pointers and sizes on aarch64 and the failure looks like
        # random corruption rather than a type error.
        self.lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
        self.lib.cudaFree.argtypes = [ctypes.c_void_p]
        self.lib.cudaMemcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_size_t, ctypes.c_int]
        self.lib.cudaMemcpyAsync.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                             ctypes.c_size_t, ctypes.c_int,
                                             ctypes.c_void_p]
        self.lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        self.lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
        self.lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
        self.lib.cudaGetErrorString.argtypes = [ctypes.c_int]
        self.lib.cudaGetErrorString.restype = ctypes.c_char_p
        self.lib.cudaGetDeviceCount.argtypes = [ctypes.POINTER(ctypes.c_int)]

    def check(self, rc, what):
        if rc != 0:
            msg = self.lib.cudaGetErrorString(rc)
            raise CudaError(f"{what}: {msg.decode() if msg else rc}")

    def device_count(self):
        n = ctypes.c_int()
        if self.lib.cudaGetDeviceCount(ctypes.byref(n)) != 0:
            return 0
        return n.value

    def malloc(self, nbytes):
        p = ctypes.c_void_p()
        self.check(self.lib.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(nbytes)), "cudaMalloc")
        return p

    def free(self, p):
        if p:
            self.lib.cudaFree(p)

    def stream(self):
        s = ctypes.c_void_p()
        self.check(self.lib.cudaStreamCreate(ctypes.byref(s)), "cudaStreamCreate")
        return s

    def sync(self, s):
        self.check(self.lib.cudaStreamSynchronize(s), "cudaStreamSynchronize")

    def to_device(self, dst, arr, stream):
        src = arr.ctypes.data_as(ctypes.c_void_p)
        self.check(self.lib.cudaMemcpyAsync(dst, src, ctypes.c_size_t(arr.nbytes),
                                            H2D, stream), "memcpy H2D")

    def from_device(self, arr, src, stream):
        dst = arr.ctypes.data_as(ctypes.c_void_p)
        self.check(self.lib.cudaMemcpyAsync(dst, src, ctypes.c_size_t(arr.nbytes),
                                            D2H, stream), "memcpy D2H")


_cuda = None


def cuda():
    global _cuda
    if _cuda is None:
        _cuda = _Cuda()
    return _cuda


def gpu_available():
    """True if a CUDA device is usable. Never raises - the HMI polls this."""
    try:
        return cuda().device_count() > 0
    except Exception:
        return False


def build_engine(onnx, out=None, fp16=True, workspace_mb=2048, shapes=None):
    """
    Serialise an ONNX model to a TensorRT engine via trtexec.

    Engines are tied to the TensorRT version AND the GPU architecture, so they
    are a build artifact of this appliance - never something to ship in git or
    copy from another board. Build once at install, cache in models/.
    """
    onnx = pathlib.Path(onnx)
    if out is None:
        # The TensorRT version is part of the filename: an engine is only valid
        # for the version that built it, and an mtime check alone returned a
        # stale engine after a JetPack upgrade and then failed to deserialize.
        try:
            import tensorrt as _trt
            ver = _trt.__version__.replace(".", "_")
        except Exception:
            ver = "unknown"
        out = MODELS / f"{onnx.stem}.trt{ver}.engine"
    out = pathlib.Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists() and out.stat().st_mtime >= onnx.stat().st_mtime:
        return out                                  # cached and not stale

    cmd = [TRTEXEC, f"--onnx={onnx}", f"--saveEngine={out}",
           f"--memPoolSize=workspace:{workspace_mb}"]
    if fp16:
        # FP16 is a straight ~2x on the Orin tensor cores and costs nothing
        # measurable in accuracy for detection or text recognition.
        cmd.append("--fp16")
    if shapes:
        cmd += [f"--minShapes={shapes}", f"--optShapes={shapes}", f"--maxShapes={shapes}"]

    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
    if p.returncode != 0 or not out.exists():
        tail = "\n".join((p.stderr or p.stdout).strip().splitlines()[-12:])
        raise RuntimeError(f"trtexec failed for {onnx.name}:\n{tail}")
    print(f"[gpu] built {out.name} in {time.time()-t0:.0f}s", flush=True)
    return out


class TRTEngine:
    """
    A loaded TensorRT engine with its device buffers.

    One instance per model, reused for every frame. Allocating device memory
    per inference would dominate the runtime, so buffers are sized once from
    the engine's own tensor shapes and then held.
    """

    def __init__(self, engine_path):
        import tensorrt as trt
        self.trt = trt
        self.path = pathlib.Path(engine_path)
        if not self.path.exists():
            raise FileNotFoundError(self.path)

        self.logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(self.logger)
        self.engine = runtime.deserialize_cuda_engine(self.path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"could not deserialize {self.path.name} - "
                               "engine built for a different TensorRT or GPU?")
        self.ctx = self.engine.create_execution_context()

        self.c = cuda()
        self.stream = self.c.stream()
        self.inputs, self.outputs, self.devmem = [], [], {}

        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            shape = tuple(self.engine.get_tensor_shape(name))
            # A -1 means a dynamic axis the engine was not pinned to; treat it
            # as 1 so the buffer is at least allocatable and fail loudly later.
            shape = tuple(1 if d < 0 else d for d in shape)
            host = np.empty(shape, dtype=dtype)
            dev = self.c.malloc(host.nbytes)
            self.devmem[name] = dev
            self.ctx.set_tensor_address(name, int(dev.value))
            rec = {"name": name, "shape": shape, "dtype": dtype, "host": host}
            if self.engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT:
                self.inputs.append(rec)
            else:
                self.outputs.append(rec)

    def infer(self, *arrays):
        """
        Run one inference. Positional arrays map to the engine's inputs in
        order. Returns a single output array, or a list when there are several.
        """
        for rec, arr in zip(self.inputs, arrays):
            a = np.ascontiguousarray(arr, dtype=rec["dtype"])
            if a.size != rec["host"].size:
                raise ValueError(f"{rec['name']}: expected {rec['shape']}, got {a.shape}")
            self.c.to_device(self.devmem[rec["name"]], a.reshape(rec["shape"]), self.stream)

        if not self.ctx.execute_async_v3(int(self.stream.value)):
            raise RuntimeError("execute_async_v3 failed")

        for rec in self.outputs:
            self.c.from_device(rec["host"], self.devmem[rec["name"]], self.stream)
        self.c.sync(self.stream)

        outs = [r["host"].copy() for r in self.outputs]
        return outs[0] if len(outs) == 1 else outs

    def benchmark(self, iters=100, warmup=10):
        """Median and p99 latency in ms, on the real input shapes."""
        dummy = [np.zeros(r["shape"], dtype=r["dtype"]) for r in self.inputs]
        for _ in range(warmup):
            self.infer(*dummy)
        ts = []
        for _ in range(iters):
            t0 = time.perf_counter()
            self.infer(*dummy)
            ts.append((time.perf_counter() - t0) * 1000.0)
        ts.sort()
        return {"median_ms": round(ts[len(ts) // 2], 3),
                "p99_ms": round(ts[int(len(ts) * 0.99)], 3),
                "fps": round(1000.0 / (sum(ts) / len(ts)), 1)}

    def close(self):
        for p in self.devmem.values():
            self.c.free(p)
        self.devmem.clear()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass


if __name__ == "__main__":
    import sys
    print(f"CUDA devices: {cuda().device_count()}")
    onnx = sys.argv[1] if len(sys.argv) > 1 else "/usr/src/tensorrt/data/resnet50/ResNet50.onnx"
    eng = build_engine(onnx)
    e = TRTEngine(eng)
    for r in e.inputs:
        print(f"  in  {r['name']:24s} {r['shape']} {np.dtype(r['dtype'])}")
    for r in e.outputs:
        print(f"  out {r['name']:24s} {r['shape']} {np.dtype(r['dtype'])}")
    print(f"  {e.benchmark()}")
