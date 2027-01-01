import ctypes
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
LIB_PATH = ROOT / "src" / "libtensor.so"

TENSOR_MAX_DIM = 8

CPU = 0
CUDA = 1
METAL = 2

FLOAT32 = 0
FLOAT16 = 1
BFLOAT16 = 2
INT64 = 3
INT32 = 4
INT8 = 5
BOOL = 6

DTYPE_TO_NP = {
    FLOAT32: np.float32,
    FLOAT16: np.float16,
    INT64: np.int64,
    INT32: np.int32,
    INT8: np.int8,
    BOOL: np.bool_,
}


class Device(ctypes.Structure):
    _fields_ = [
        ("type", ctypes.c_int),
        ("index", ctypes.c_int8),
    ]


class Storage(ctypes.Structure):
    _fields_ = [
        ("data_ptr", ctypes.c_void_p),
        ("bytes", ctypes.c_size_t),
        ("device", Device),
        ("ref_count", ctypes.c_int),
    ]


class Tensor(ctypes.Structure):
    pass


Tensor._fields_ = [
    ("storage", ctypes.POINTER(Storage)),
    ("offset", ctypes.c_size_t),
    ("ndim", ctypes.c_int64),
    ("shape", ctypes.c_int64 * TENSOR_MAX_DIM),
    ("stride", ctypes.c_int64 * TENSOR_MAX_DIM),
    ("numel", ctypes.c_size_t),
    ("dtype", ctypes.c_int),
    ("device", Device),
    ("is_contiguous", ctypes.c_bool),
    ("requires_grad", ctypes.c_bool),
    ("is_view", ctypes.c_bool),
    ("grad", ctypes.POINTER(Tensor)),
    ("grad_fn", ctypes.c_void_p),
]

lib = ctypes.CDLL(str(LIB_PATH))

lib.tensor_create.argtypes = [
    ctypes.POINTER(ctypes.POINTER(Tensor)),
    ctypes.c_int,
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_int,
]
lib.tensor_create.restype = ctypes.c_int

for _fn in (
    lib.tensor_create_randn,
    lib.tensor_create_zeros,
    lib.tensor_create_ones,
):
    _fn.argtypes = [
        ctypes.POINTER(ctypes.POINTER(Tensor)),
        ctypes.c_int,
        ctypes.c_int64,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.c_int,
    ]
    _fn.restype = ctypes.c_int

lib.tensor_free.argtypes = [ctypes.POINTER(Tensor)]
lib.tensor_free.restype = None

lib.tensor_get_ptr.argtypes = [
    ctypes.POINTER(Tensor),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.POINTER(ctypes.c_void_p),
]
lib.tensor_get_ptr.restype = ctypes.c_int

lib.tensor_set_ptr.argtypes = [
    ctypes.POINTER(Tensor),
    ctypes.POINTER(ctypes.c_int64),
    ctypes.c_void_p,
]
lib.tensor_set_ptr.restype = ctypes.c_int

lib.tensor_view.argtypes = [
    ctypes.POINTER(ctypes.POINTER(Tensor)),
    ctypes.POINTER(Tensor),
    ctypes.c_int64,
    ctypes.POINTER(ctypes.c_int64),
]
lib.tensor_view.restype = ctypes.c_int

lib.tensor_transpose.argtypes = [
    ctypes.POINTER(ctypes.POINTER(Tensor)),
    ctypes.POINTER(Tensor),
    ctypes.c_int64,
    ctypes.c_int64,
]
lib.tensor_transpose.restype = ctypes.c_int

lib.tensor_is_contiguous.argtypes = [
    ctypes.POINTER(Tensor),
    ctypes.POINTER(ctypes.c_bool),
]
lib.tensor_is_contiguous.restype = ctypes.c_int

for _fn in (
    lib.tensor_add,
    lib.tensor_sub,
    lib.tensor_mul,
    lib.tensor_div,
    lib.tensor_maximum,
    lib.tensor_minimum,
):
    _fn.argtypes = [
        ctypes.POINTER(ctypes.POINTER(Tensor)),
        ctypes.POINTER(Tensor),
        ctypes.POINTER(Tensor),
    ]
    _fn.restype = ctypes.c_int

for _fn in (lib.tensor_sum, lib.tensor_mean, lib.tensor_softmax):
    _fn.argtypes = [
        ctypes.POINTER(ctypes.POINTER(Tensor)),
        ctypes.POINTER(Tensor),
        ctypes.c_int32,
    ]
    _fn.restype = ctypes.c_int

for _fn in (lib.tensor_print_info, lib.tensor_print_data):
    _fn.argtypes = [ctypes.POINTER(Tensor)]
    _fn.restype = ctypes.c_int


def make_shape_array(shape):
    shape = tuple(int(d) for d in shape)
    if not shape:
        return None
    return (ctypes.c_int64 * len(shape))(*shape)


def check_status(status, op):
    if status != 0:
        raise RuntimeError(f"{op} failed with status {status}")


class CTensor:
    def __init__(self, ptr):
        if not ptr:
            raise RuntimeError("C tensor operation returned NULL")
        self.ptr = ptr

    @classmethod
    def from_numpy(cls, array, dtype=FLOAT32):
        np_dtype = np.dtype(DTYPE_TO_NP[dtype])
        arr = np.asarray(array)
        if arr.dtype != np_dtype:
            arr = arr.astype(np_dtype)
        if not arr.flags["C_CONTIGUOUS"]:
            arr = np.ascontiguousarray(arr)
        shape = tuple(int(d) for d in arr.shape)
        ptr = ctypes.POINTER(Tensor)()
        status = lib.tensor_create(
            ctypes.byref(ptr), dtype, len(shape), make_shape_array(shape), CPU
        )
        check_status(status, "tensor_create")
        tensor = cls(ptr)
        if arr.nbytes:
            ctypes.memmove(tensor.storage_data_ptr, arr.ctypes.data, arr.nbytes)
        return tensor

    @classmethod
    def _create(cls, fn, name, shape, dtype, device=CPU):
        shape = tuple(int(d) for d in shape)
        ptr = ctypes.POINTER(Tensor)()
        status = fn(
            ctypes.byref(ptr), dtype, len(shape), make_shape_array(shape), device
        )
        check_status(status, name)
        return cls(ptr)

    @classmethod
    def zeros(cls, shape, dtype=FLOAT32, device=CPU):
        return cls._create(lib.tensor_create_zeros, "tensor_create_zeros", shape, dtype, device)

    @classmethod
    def ones(cls, shape, dtype=FLOAT32, device=CPU):
        return cls._create(lib.tensor_create_ones, "tensor_create_ones", shape, dtype, device)

    @classmethod
    def randn(cls, shape, dtype=FLOAT32, device=CPU):
        return cls._create(lib.tensor_create_randn, "tensor_create_randn", shape, dtype, device)

    @property
    def ndim(self):
        return int(self.ptr.contents.ndim)

    @property
    def shape(self):
        t = self.ptr.contents
        return tuple(int(t.shape[i]) for i in range(t.ndim))

    @property
    def stride(self):
        t = self.ptr.contents
        return tuple(int(t.stride[i]) for i in range(t.ndim))

    @property
    def numel(self):
        return int(self.ptr.contents.numel)

    @property
    def dtype(self):
        return int(self.ptr.contents.dtype)

    @property
    def offset(self):
        return int(self.ptr.contents.offset)

    @property
    def is_contiguous(self):
        result = ctypes.c_bool(False)
        status = lib.tensor_is_contiguous(self.ptr, ctypes.byref(result))
        check_status(status, "tensor_is_contiguous")
        return bool(result.value)

    @property
    def is_view(self):
        return bool(self.ptr.contents.is_view)

    @property
    def storage_data_ptr(self):
        return int(self.ptr.contents.storage.contents.data_ptr or 0)

    @property
    def storage_address(self):
        return ctypes.cast(self.ptr.contents.storage, ctypes.c_void_p).value

    @property
    def storage_ref_count(self):
        return int(self.ptr.contents.storage.contents.ref_count)

    @property
    def storage_bytes(self):
        return int(self.ptr.contents.storage.contents.bytes)

    @property
    def requires_grad(self):
        return bool(self.ptr.contents.requires_grad)

    def get_ptr(self, indices=None):
        indices = () if indices is None else tuple(int(i) for i in indices)
        out = ctypes.c_void_p()
        status = lib.tensor_get_ptr(
            self.ptr, make_shape_array(indices), ctypes.byref(out)
        )
        check_status(status, "tensor_get_ptr")
        return int(out.value or 0)

    def set_ptr(self, indices, value):
        indices = () if indices is None else tuple(int(i) for i in indices)
        np_dtype = np.dtype(DTYPE_TO_NP[self.dtype])
        if isinstance(value, (bytes, bytearray)):
            raw = bytes(value)
        else:
            raw = np.array(value, dtype=np_dtype).tobytes()
        buf = ctypes.create_string_buffer(raw, len(raw))
        status = lib.tensor_set_ptr(
            self.ptr,
            make_shape_array(indices),
            ctypes.cast(buf, ctypes.c_void_p),
        )
        check_status(status, "tensor_set_ptr")

    def view(self, new_shape):
        new_shape = tuple(int(d) for d in new_shape)
        ptr = ctypes.POINTER(Tensor)()
        status = lib.tensor_view(
            ctypes.byref(ptr),
            self.ptr,
            len(new_shape),
            make_shape_array(new_shape),
        )
        check_status(status, "tensor_view")
        return CTensor(ptr)

    def transpose(self, dim0, dim1):
        ptr = ctypes.POINTER(Tensor)()
        status = lib.tensor_transpose(
            ctypes.byref(ptr), self.ptr, int(dim0), int(dim1)
        )
        check_status(status, "tensor_transpose")
        return CTensor(ptr)

    def _binary_op(self, fn, name, other):
        ptr = ctypes.POINTER(Tensor)()
        status = fn(ctypes.byref(ptr), self.ptr, other.ptr)
        check_status(status, name)
        return CTensor(ptr)

    def add(self, other):
        return self._binary_op(lib.tensor_add, "tensor_add", other)

    def sub(self, other):
        return self._binary_op(lib.tensor_sub, "tensor_sub", other)

    def mul(self, other):
        return self._binary_op(lib.tensor_mul, "tensor_mul", other)

    def div(self, other):
        return self._binary_op(lib.tensor_div, "tensor_div", other)

    def maximum(self, other):
        return self._binary_op(lib.tensor_maximum, "tensor_maximum", other)

    def minimum(self, other):
        return self._binary_op(lib.tensor_minimum, "tensor_minimum", other)

    def _reduce_op(self, fn, name, dim):
        ptr = ctypes.POINTER(Tensor)()
        status = fn(ctypes.byref(ptr), self.ptr, int(dim))
        check_status(status, name)
        return CTensor(ptr)

    def sum(self, dim):
        return self._reduce_op(lib.tensor_sum, "tensor_sum", dim)

    def mean(self, dim):
        return self._reduce_op(lib.tensor_mean, "tensor_mean", dim)

    def softmax(self, dim):
        return self._reduce_op(lib.tensor_softmax, "tensor_softmax", dim)

    def print_info(self):
        status = lib.tensor_print_info(self.ptr)
        check_status(status, "tensor_print_info")

    def print_data(self):
        status = lib.tensor_print_data(self.ptr)
        check_status(status, "tensor_print_data")

    def to_numpy(self, copy=True):
        t = self.ptr.contents
        storage = t.storage.contents
        dtype = np.dtype(DTYPE_TO_NP[int(t.dtype)])
        shape = tuple(int(t.shape[i]) for i in range(t.ndim))
        strides = tuple(int(t.stride[i]) * dtype.itemsize for i in range(t.ndim))
        if storage.bytes:
            buf = (ctypes.c_ubyte * storage.bytes).from_address(storage.data_ptr)
        else:
            buf = (ctypes.c_ubyte * 0)()
        arr = np.ndarray(
            shape,
            dtype=dtype,
            buffer=buf,
            offset=int(t.offset) * dtype.itemsize,
            strides=strides,
        )
        return arr.copy() if copy else arr

    def free(self):
        if self.ptr:
            lib.tensor_free(self.ptr)
            self.ptr = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.free()
