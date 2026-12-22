#!/usr/bin/env python3
"""
Images that live in GPU memory, worked on with NVIDIA's NPP library.

Every step between the hardware video decoder and the TensorRT OCR engines
used to run on the CPU: JPEG decode, colour conversion, crop, resize, blur,
rotation, perspective crop and the float normalisation that feeds the
networks. This module does all of that on the GPU with the NPP primitives
that ship in the CUDA toolkit, bound through ctypes - no pip, no CUDA Python
package, nothing to install.

    img = DevImage.from_nv12(nv12_bytes, 2592, 1944)   # one upload, BGR on the GPU
    crop = img.roi(x, y, w, h).resize(2 * w, 2 * h).rotate(90)
    crop.to_tensor(engine_input_ptr, nw, nh, scale, shift)   # straight into TensorRT
    small = crop.download()                                   # numpy, only when needed

A DevImage is 8-bit, 1 or 3 channels, rows tightly packed. ROI views share
their parent's memory; every other operation returns a new image from a
small buffer pool so nothing is reallocated per frame.
"""

import ctypes
import math
import threading

import numpy as np

from gpu import cuda, CudaError

NPPI_INTER_LINEAR = 2
NPPI_INTER_CUBIC = 4
NPP_HORIZONTAL_AXIS = 0        # flip top <-> bottom
NPP_VERTICAL_AXIS = 1          # flip left <-> right
NPP_BOTH_AXIS = 2
NPP_BORDER_REPLICATE = 2
NPP_RND_NEAR = 0

H2D, D2H, D2D = 1, 2, 3


class NppiSize(ctypes.Structure):
    _fields_ = [("width", ctypes.c_int), ("height", ctypes.c_int)]


class NppiRect(ctypes.Structure):
    _fields_ = [("x", ctypes.c_int), ("y", ctypes.c_int), ("width", ctypes.c_int), ("height", ctypes.c_int)]


class NppiPoint(ctypes.Structure):
    _fields_ = [("x", ctypes.c_int), ("y", ctypes.c_int)]


P = ctypes.c_void_p
I = ctypes.c_int
F = ctypes.c_float
F3 = ctypes.c_float * 3
D33 = (ctypes.c_double * 3) * 3
P2 = ctypes.c_void_p * 2
P3 = ctypes.c_void_p * 3

# name -> (library, argtypes). NPP's own libraries pull libnppc in themselves.
_SIGS = {
    "nppiNV12ToBGR_8u_P2C3R": ("icc", [P2, I, P, I, NppiSize]),
    "nppiCopy_8u_P3C3R": ("idei", [P3, I, P, I, NppiSize]),
    "nppiColorTwist32f_8u_C3IR": ("icc", [P, I, NppiSize, (ctypes.c_float * 4) * 3]),
    "nppiRShiftC_16u_C1R": ("ial", [P, I, ctypes.c_uint32, P, I, NppiSize]),
    "nppiAndC_16u_C1R": ("ial", [P, I, ctypes.c_uint16, P, I, NppiSize]),
    "nppiConvert_16u8u_C1R": ("idei", [P, I, P, I, NppiSize]),
    "nppiColorToGray_8u_C3C1R": ("icc", [P, I, P, I, NppiSize, F3]),
    "nppiResize_8u_C1R": ("ig", [P, I, NppiSize, NppiRect, P, I, NppiSize, NppiRect, I]),
    "nppiResize_8u_C3R": ("ig", [P, I, NppiSize, NppiRect, P, I, NppiSize, NppiRect, I]),
    "nppiMirror_8u_C1R": ("ig", [P, I, P, I, NppiSize, I]),
    "nppiMirror_8u_C3R": ("ig", [P, I, P, I, NppiSize, I]),
    "nppiWarpPerspective_8u_C3R": ("ig", [P, NppiSize, I, NppiRect, P, I, NppiRect, D33, I]),
    "nppiTranspose_8u_C1R": ("idei", [P, I, P, I, NppiSize]),
    "nppiTranspose_8u_C3R": ("idei", [P, I, P, I, NppiSize]),
    "nppiConvert_8u32f_C1R": ("idei", [P, I, P, I, NppiSize]),
    "nppiConvert_8u32f_C3R": ("idei", [P, I, P, I, NppiSize]),
    "nppiConvert_32f8u_C1R": ("idei", [P, I, P, I, NppiSize, I]),
    "nppiCopy_32f_C3P3R": ("idei", [P, I, P3, I, NppiSize]),
    "nppiDup_8u_C1C3R": ("idei", [P, I, P, I, NppiSize]),
    "nppiMulC_32f_C1IR": ("ial", [F, P, I, NppiSize]),
    "nppiMulC_32f_C3IR": ("ial", [F3, P, I, NppiSize]),
    "nppiAddC_32f_C3IR": ("ial", [F3, P, I, NppiSize]),
    "nppiFilterGaussAdvancedBorder_8u_C1R": ("if", [P, I, NppiSize, NppiPoint, P, I, NppiSize, I, P, I]),
    "nppiHistogramEvenGetBufferSize_8u_C1R": ("ist", [NppiSize, I, ctypes.POINTER(ctypes.c_size_t)]),
    "nppiHistogramEven_8u_C1R": ("ist", [P, I, NppiSize, P, I, I, I, P]),
}


class NppError(RuntimeError):
    pass


class _Npp:
    def __init__(self):
        self.libs = {}
        self.fn = {}
        ctypes.CDLL("libnppc.so.12", mode=ctypes.RTLD_GLOBAL)
        for name, (lib, argtypes) in _SIGS.items():
            if lib not in self.libs:
                self.libs[lib] = ctypes.CDLL("libnpp%s.so.12" % lib, mode=ctypes.RTLD_GLOBAL)
            f = getattr(self.libs[lib], name)
            f.argtypes = argtypes
            f.restype = ctypes.c_int
            self.fn[name] = f
        c = cuda().lib
        c.cudaMemcpy.argtypes = [P, P, ctypes.c_size_t, I]
        c.cudaMemcpy2D.argtypes = [P, ctypes.c_size_t, P, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, I]
        c.cudaMemset.argtypes = [P, I, ctypes.c_size_t]
        c.cudaDeviceSynchronize.argtypes = []
        self.c = c

    def call(self, name, *args):
        rc = self.fn[name](*args)
        if rc < 0:
            raise NppError("%s failed: NPP status %d" % (name, rc))
        return rc

    def check(self, rc, what):
        cuda().check(rc, what)


_npp = None
_npp_lock = threading.Lock()


def npp():
    global _npp
    with _npp_lock:
        if _npp is None:
            _npp = _Npp()
    return _npp


def available():
    """True when the NPP libraries load and a CUDA device answers. Never raises."""
    try:
        npp()
        return cuda().device_count() > 0
    except Exception:
        return False


# ------------------------------------------------------------------ memory
class _Pool:
    """
    Device buffers by size class. OCR works on a handful of shapes per
    product, so after the first pack every allocation is a dictionary hit.
    """

    CLASS = 256 * 1024                  # round sizes up to this
    LIMIT = 512 * 1024 * 1024           # cached bytes before buffers are really freed

    def __init__(self):
        self.free = {}
        self.cached = 0
        self.lock = threading.Lock()

    @classmethod
    def size_class(cls, nbytes):
        return max(cls.CLASS, ((int(nbytes) + cls.CLASS - 1) // cls.CLASS) * cls.CLASS)

    def get(self, nbytes):
        size = self.size_class(nbytes)
        with self.lock:
            lst = self.free.get(size)
            if lst:
                self.cached -= size
                return lst.pop(), size
        return cuda().malloc(size), size

    def put(self, ptr, size):
        with self.lock:
            if self.cached + size > self.LIMIT:
                cuda().free(ptr)
                return
            self.free.setdefault(size, []).append(ptr)
            self.cached += size


_pool = _Pool()


class _Buf:
    """One pooled device allocation; returned to the pool when nothing refers to it."""

    __slots__ = ("ptr", "size")

    def __init__(self, nbytes):
        self.ptr, self.size = _pool.get(nbytes)

    def __del__(self):
        try:
            _pool.put(self.ptr, self.size)
        except Exception:
            pass


# ------------------------------------------------------------------ images
class DevImage:
    """
    An 8-bit image in device memory: `w` x `h`, `c` channels (1 or 3), rows
    `step` bytes apart. `shape` mirrors numpy's (h, w[, c]).
    """

    def __init__(self, w, h, c, buf=None, ptr=None, step=None, owner=None):
        self.w, self.h, self.c = int(w), int(h), int(c)
        self.step = int(step) if step else self.w * self.c
        if buf is None and ptr is None:
            buf = _Buf(self.step * self.h)
        self.buf = buf
        self.owner = owner
        self.ptr = int(ptr if ptr is not None else buf.ptr.value)

    # -- construction --------------------------------------------------------
    @property
    def shape(self):
        return (self.h, self.w) if self.c == 1 else (self.h, self.w, self.c)

    @property
    def ndim(self):
        return 2 if self.c == 1 else 3

    @property
    def size(self):
        return self.w * self.h * self.c

    @property
    def roi_size(self):
        return NppiSize(self.w, self.h)

    @classmethod
    def upload(cls, arr):
        """A numpy uint8 HxW or HxWx3 image copied to the device."""
        arr = np.ascontiguousarray(arr, dtype=np.uint8)
        if arr.ndim == 2:
            h, w, c = arr.shape[0], arr.shape[1], 1
        elif arr.ndim == 3 and arr.shape[2] in (1, 3):
            h, w, c = arr.shape
        else:
            raise ValueError("upload wants HxW or HxWx3 uint8, got %s" % (arr.shape,))
        img = cls(w, h, c)
        n = npp()
        n.check(n.c.cudaMemcpy(P(img.ptr), arr.ctypes.data_as(P), ctypes.c_size_t(arr.nbytes), H2D),
                "cudaMemcpy H2D")
        return img

    @classmethod
    def from_nv12(cls, data, w, h):
        """
        A packed NV12 frame (Y plane then interleaved UV, as the hardware
        converter writes it) uploaded once and turned into BGR on the GPU.
        """
        w, h = int(w), int(h)
        need = w * h * 3 // 2
        buf = np.frombuffer(data, np.uint8)
        if buf.size < need:
            raise ValueError("NV12 buffer is %d bytes, %dx%d needs %d" % (buf.size, w, h, need))
        n = npp()
        raw = _Buf(need)
        n.check(n.c.cudaMemcpy(raw.ptr, buf.ctypes.data_as(P), ctypes.c_size_t(need), H2D), "cudaMemcpy H2D")
        img = cls(w, h, 3)
        yp, uvp = raw.ptr.value, raw.ptr.value + w * h
        try:
            # The decoder's frame is JPEG (full-range) YCbCr, and none of NPP's
            # ready-made YUV conversions use exactly that matrix (they are video
            # range or analog YUV, 5-15% off in colour). So: split the chroma
            # plane into Cb and Cr (read as 16-bit pixels: low byte Cb, high
            # byte Cr), upsample both, pack Y/Cb/Cr and apply the JFIF matrix
            # as one colour twist. Pixel values then match a CPU JPEG decode,
            # which is what every threshold in this project was tuned on.
            hw, hh = w // 2, h // 2
            half, fullsz = NppiSize(hw, hh), NppiSize(w, h)
            tmp16 = _Buf(w * hh)
            cb, cr = _Buf(hw * hh), _Buf(hw * hh)
            n.call("nppiAndC_16u_C1R", P(uvp), w, 0x00FF, P(tmp16.ptr.value), w, half)
            n.call("nppiConvert_16u8u_C1R", P(tmp16.ptr.value), w, P(cb.ptr.value), hw, half)
            n.call("nppiRShiftC_16u_C1R", P(uvp), w, 8, P(tmp16.ptr.value), w, half)
            n.call("nppiConvert_16u8u_C1R", P(tmp16.ptr.value), w, P(cr.ptr.value), hw, half)
            cbf, crf = _Buf(w * h), _Buf(w * h)
            for src, dst in ((cb, cbf), (cr, crf)):
                n.call("nppiResize_8u_C1R", P(src.ptr.value), hw, half, NppiRect(0, 0, hw, hh),
                       P(dst.ptr.value), w, fullsz, NppiRect(0, 0, w, h), NPPI_INTER_LINEAR)
            n.call("nppiCopy_8u_P3C3R", P3(P(yp), P(cbf.ptr.value), P(crf.ptr.value)), w,
                   P(img.ptr), img.step, fullsz)
            # B = Y + 1.772 (Cb-128); G = Y - 0.344136 (Cb-128) - 0.714136 (Cr-128); R = Y + 1.402 (Cr-128)
            tw = ((ctypes.c_float * 4) * 3)(
                (ctypes.c_float * 4)(1.0, 1.772, 0.0, -1.772 * 128.0),
                (ctypes.c_float * 4)(1.0, -0.344136, -0.714136, (0.344136 + 0.714136) * 128.0),
                (ctypes.c_float * 4)(1.0, 0.0, 1.402, -1.402 * 128.0))
            n.call("nppiColorTwist32f_8u_C3IR", P(img.ptr), img.step, fullsz, tw)
        except NppError as exc:
            print("[gpuimg] exact conversion failed (%s), using NPP's NV12 matrix" % exc, flush=True)
            n.call("nppiNV12ToBGR_8u_P2C3R", P2(P(yp), P(uvp)), w, P(img.ptr), img.step, img.roi_size)
        return img

    def download(self):
        """The image as a numpy array (a copy)."""
        out = np.empty(self.shape, np.uint8)
        n = npp()
        n.check(n.c.cudaMemcpy2D(out.ctypes.data_as(P), ctypes.c_size_t(self.w * self.c), P(self.ptr),
                                 ctypes.c_size_t(self.step), ctypes.c_size_t(self.w * self.c),
                                 ctypes.c_size_t(self.h), D2H), "cudaMemcpy2D D2H")
        return out

    # -- geometry ------------------------------------------------------------
    def roi(self, x, y, w, h):
        """A view of a rectangle (clamped to the image); shares memory."""
        x0, y0 = min(max(int(x), 0), self.w), min(max(int(y), 0), self.h)
        x1, y1 = min(max(int(x + w), x0), self.w), min(max(int(y + h), y0), self.h)
        return DevImage(x1 - x0, y1 - y0, self.c, buf=self.buf,
                        ptr=self.ptr + y0 * self.step + x0 * self.c, step=self.step, owner=self)

    def resize(self, w, h, cubic=False):
        w, h = max(1, int(round(w))), max(1, int(round(h)))
        out = DevImage(w, h, self.c)
        npp().call("nppiResize_8u_C%dR" % self.c, P(self.ptr), self.step, self.roi_size,
                   NppiRect(0, 0, self.w, self.h), P(out.ptr), out.step, out.roi_size,
                   NppiRect(0, 0, w, h), NPPI_INTER_CUBIC if cubic else NPPI_INTER_LINEAR)
        return out

    def scaled(self, factor, cubic=True):
        return self.resize(self.w * factor, self.h * factor, cubic=cubic)

    def mirror(self, axis):
        out = DevImage(self.w, self.h, self.c)
        npp().call("nppiMirror_8u_C%dR" % self.c, P(self.ptr), self.step, P(out.ptr), out.step, self.roi_size, axis)
        return out

    def transpose(self):
        out = DevImage(self.h, self.w, self.c)
        npp().call("nppiTranspose_8u_C%dR" % self.c, P(self.ptr), self.step, P(out.ptr), out.step, self.roi_size)
        return out

    def rotate(self, deg):
        """Rotate by a multiple of 90 degrees clockwise, like cv2.rotate."""
        deg = int(deg) % 360
        if deg == 0:
            return self
        if deg == 180:
            return self.mirror(NPP_BOTH_AXIS)
        t = self.transpose()
        return t.mirror(NPP_VERTICAL_AXIS if deg == 90 else NPP_HORIZONTAL_AXIS)

    def warp_perspective(self, M, w, h):
        """
        The quad that `M` (3x3, source -> destination, as from
        cv2.getPerspectiveTransform) maps onto a `w` x `h` rectangle.
        """
        if self.c != 3:
            raise ValueError("warp_perspective needs a 3-channel image")
        w, h = max(1, int(w)), max(1, int(h))
        out = DevImage(w, h, 3)
        n = npp()
        n.check(n.c.cudaMemset(P(out.ptr), 0, ctypes.c_size_t(out.step * out.h)), "cudaMemset")
        coeffs = D33()
        for r in range(3):
            for col in range(3):
                coeffs[r][col] = float(M[r][col])
        n.call("nppiWarpPerspective_8u_C3R", P(self.ptr), self.roi_size, self.step,
               NppiRect(0, 0, self.w, self.h), P(out.ptr), out.step, NppiRect(0, 0, w, h),
               coeffs, NPPI_INTER_CUBIC)
        return out

    # -- tone ----------------------------------------------------------------
    def gray(self):
        """BGR -> single channel with OpenCV's weights."""
        if self.c == 1:
            return self
        out = DevImage(self.w, self.h, 1)
        npp().call("nppiColorToGray_8u_C3C1R", P(self.ptr), self.step, P(out.ptr), out.step,
                   self.roi_size, F3(0.114, 0.587, 0.299))
        return out

    def bgr(self):
        """Single channel -> 3 identical channels."""
        if self.c == 3:
            return self
        out = DevImage(self.w, self.h, 3)
        npp().call("nppiDup_8u_C1C3R", P(self.ptr), self.step, P(out.ptr), out.step, self.roi_size)
        return out

    _kernels = {}

    def gauss(self, sigma):
        """Gaussian blur of a single-channel image, OpenCV's kernel size rule."""
        if self.c != 1:
            raise ValueError("gauss works on single-channel images")
        taps = int(round(sigma * 3.0 * 2.0 + 1.0)) | 1
        key = (round(float(sigma), 3), taps)
        kern = DevImage._kernels.get(key)
        if kern is None:
            xs = np.arange(taps, dtype=np.float32) - (taps - 1) / 2.0
            k = np.exp(-(xs * xs) / (2.0 * sigma * sigma)).astype(np.float32)
            k /= k.sum()
            kern = _Buf(k.nbytes)
            n = npp()
            n.check(n.c.cudaMemcpy(kern.ptr, k.ctypes.data_as(P), ctypes.c_size_t(k.nbytes), H2D), "cudaMemcpy H2D")
            DevImage._kernels[key] = kern
        out = DevImage(self.w, self.h, 1)
        npp().call("nppiFilterGaussAdvancedBorder_8u_C1R", P(self.ptr), self.step, self.roi_size, NppiPoint(0, 0),
                   P(out.ptr), out.step, self.roi_size, taps, P(kern.ptr.value), NPP_BORDER_REPLICATE)
        return out

    def histogram(self):
        """256-bin histogram of a single-channel image, as numpy int64."""
        if self.c != 1:
            raise ValueError("histogram works on single-channel images")
        n = npp()
        need = ctypes.c_size_t()
        n.call("nppiHistogramEvenGetBufferSize_8u_C1R", self.roi_size, 257, ctypes.byref(need))
        scratch = _Buf(max(int(need.value), 1))
        hist = _Buf(256 * 4)
        n.call("nppiHistogramEven_8u_C1R", P(self.ptr), self.step, self.roi_size, P(hist.ptr.value),
               257, 0, 256, P(scratch.ptr.value))
        out = np.empty(256, np.int32)
        n.check(n.c.cudaMemcpy(out.ctypes.data_as(P), P(hist.ptr.value), ctypes.c_size_t(out.nbytes), D2H),
                "cudaMemcpy D2H")
        return out.astype(np.int64)

    def percentile(self, q):
        """Value at percentile `q` of a single-channel image, from its histogram."""
        h = self.histogram()
        cum = np.cumsum(h)
        target = cum[-1] * (float(q) / 100.0)
        return float(np.searchsorted(cum, target, side="left").clip(0, 255))

    def mul(self, factor):
        """Single channel scaled by `factor` with saturation (float math on the GPU)."""
        if self.c != 1:
            raise ValueError("mul works on single-channel images")
        n = npp()
        tmp = _Buf(self.w * self.h * 4)
        fstep = self.w * 4
        n.call("nppiConvert_8u32f_C1R", P(self.ptr), self.step, P(tmp.ptr.value), fstep, self.roi_size)
        n.call("nppiMulC_32f_C1IR", float(factor), P(tmp.ptr.value), fstep, self.roi_size)
        out = DevImage(self.w, self.h, 1)
        n.call("nppiConvert_32f8u_C1R", P(tmp.ptr.value), fstep, P(out.ptr), out.step, self.roi_size, NPP_RND_NEAR)
        return out

    # -- into a network ------------------------------------------------------
    def to_tensor(self, dst_ptr, w, h, scale, shift, cubic=False, row_bytes=None, plane_bytes=None):
        """
        Write this 3-channel image as a float32 NCHW (1,3,h,w) tensor at
        device address `dst_ptr`: resized to w x h, each channel value
        v -> v * scale[c] + shift[c], planes in BGR order as PaddleOCR expects.

        `row_bytes` / `plane_bytes` place the image inside a wider tensor: one
        row of a batch (N,3,H,Wb) whose planes are Wb*H floats apart and whose
        rows are Wb floats apart; the image fills columns 0..w of each plane.
        """
        if self.c != 3:
            raise ValueError("to_tensor needs a 3-channel image")
        w, h = int(w), int(h)
        src = self if (w == self.w and h == self.h) else self.resize(w, h, cubic=cubic)
        n = npp()
        tmp = _Buf(w * h * 12)
        fstep = w * 12
        n.call("nppiConvert_8u32f_C3R", P(src.ptr), src.step, P(tmp.ptr.value), fstep, src.roi_size)
        n.call("nppiMulC_32f_C3IR", F3(*[float(s) for s in scale]), P(tmp.ptr.value), fstep, src.roi_size)
        n.call("nppiAddC_32f_C3IR", F3(*[float(s) for s in shift]), P(tmp.ptr.value), fstep, src.roi_size)
        plane = int(plane_bytes) if plane_bytes else w * h * 4
        rowb = int(row_bytes) if row_bytes else w * 4
        dst = int(dst_ptr)
        n.call("nppiCopy_32f_C3P3R", P(tmp.ptr.value), fstep,
               P3(P(dst), P(dst + plane), P(dst + 2 * plane)), rowb, src.roi_size)

    def __repr__(self):
        return "DevImage(%dx%d c=%d)" % (self.w, self.h, self.c)


def as_device(img):
    """A DevImage from a DevImage or a numpy image (grey becomes BGR)."""
    if isinstance(img, DevImage):
        return img
    arr = np.asarray(img)
    dev = DevImage.upload(arr)
    return dev.bgr() if dev.c == 1 else dev


if __name__ == "__main__":
    import sys
    import time
    import cv2
    im = cv2.imread(sys.argv[1]) if len(sys.argv) > 1 else np.random.randint(0, 255, (1944, 2592, 3), np.uint8)
    t = time.time()
    d = DevImage.upload(im)
    npp().c.cudaDeviceSynchronize()
    print("upload %.1f ms" % ((time.time() - t) * 1000), d)
    for name, fn in (("resize", lambda: d.resize(960, 736)), ("gray", d.gray), ("rotate90", lambda: d.rotate(90)),
                     ("gauss", lambda: d.gray().gauss(1.6)), ("pct", lambda: d.gray().percentile(99.5))):
        fn()
        t = time.time()
        for _ in range(10):
            r = fn()
        npp().c.cudaDeviceSynchronize()
        print("%-9s %.2f ms" % (name, (time.time() - t) * 100))
    back = d.resize(960, 736).download()
    ref = cv2.resize(im, (960, 736))
    print("resize vs cv2: mean abs diff %.2f" % np.abs(back.astype(int) - ref.astype(int)).mean())
