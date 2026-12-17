import ctypes

import numpy as np
import pytest

from tensor_binding import (
    BFLOAT16,
    BOOL,
    FLOAT16,
    FLOAT32,
    INT8,
    INT32,
    INT64,
    CTensor,
    Tensor,
    lib,
)

TENSOR_ERR_NULL_PTR = 1

libc = ctypes.CDLL(None)
libc.fflush.argtypes = [ctypes.c_void_p]
libc.fflush.restype = ctypes.c_int

DTYPE_NAMES = [
    (FLOAT32, "float32"),
    (FLOAT16, "float16"),
    (BFLOAT16, "bfloat16"),
    (INT64, "int64"),
    (INT32, "int32"),
    (INT8, "int8"),
    (BOOL, "bool"),
]


def capture(capfd, fn, *args):
    capfd.readouterr()
    status = fn(*args)
    libc.fflush(None)
    return status, capfd.readouterr().out


def test_print_info_null(capfd):
    status, output = capture(capfd, lib.tensor_print_info, None)
    assert status == TENSOR_ERR_NULL_PTR
    assert output == "Tensor(NULL)\n"


@pytest.mark.parametrize("dtype, name", DTYPE_NAMES)
def test_print_info_dtypes(capfd, dtype, name):
    with CTensor.zeros((2,), dtype) as ct:
        status, output = capture(capfd, lib.tensor_print_info, ct.ptr)
        assert status == 0
        assert f"dtype={name}" in output
        assert "ndim=1" in output
        assert "shape=[2]" in output
        assert "stride=[1]" in output
        assert "is_view=false" in output
        assert f"data=0x{ct.storage_data_ptr:x}" in output.lower()


def test_print_info_1d(capfd):
    with CTensor.zeros((3,), FLOAT32) as ct:
        status, output = capture(capfd, lib.tensor_print_info, ct.ptr)
        assert status == 0
        assert output.startswith(
            "Tensor(dtype=float32, ndim=1, shape=[3], stride=[1], "
            "is_view=false, data="
        )
        assert output.endswith(")\n")


def test_print_info_view(capfd):
    with CTensor.zeros((2, 3), FLOAT32) as base:
        view = base.transpose(0, 1)
        try:
            status, output = capture(capfd, lib.tensor_print_info, view.ptr)
            assert status == 0
            assert "shape=[3, 2]" in output
            assert "stride=[1, 3]" in output
            assert "is_view=true" in output
        finally:
            view.free()


def test_print_info_scalar_and_empty(capfd):
    with CTensor.zeros((), FLOAT32) as scalar:
        status, output = capture(capfd, lib.tensor_print_info, scalar.ptr)
        assert status == 0
        assert "ndim=0" in output
        assert "shape=[]" in output
        assert "stride=[]" in output

    with CTensor.zeros((0, 3), INT32) as empty:
        status, output = capture(capfd, lib.tensor_print_info, empty.ptr)
        assert status == 0
        assert "ndim=2" in output
        assert "shape=[0, 3]" in output
        assert "stride=[3, 1]" in output


def test_print_data_null_and_empty(capfd):
    status, output = capture(capfd, lib.tensor_print_data, None)
    assert status == TENSOR_ERR_NULL_PTR
    assert output == "Tensor data is NULL\n"

    with CTensor.zeros((0,), INT32) as empty:
        assert empty.storage_data_ptr == 0
        status, output = capture(capfd, lib.tensor_print_data, empty.ptr)
        assert status == TENSOR_ERR_NULL_PTR
        assert output == "Tensor data is NULL\n"


def test_print_data_float32_1d(capfd):
    arr = np.array([1.5, -2.25, 0.0], dtype=np.float32)
    with CTensor.from_numpy(arr, FLOAT32) as ct:
        status, output = capture(capfd, lib.tensor_print_data, ct.ptr)
        assert status == 0
        assert "dtype=float32" in output
        assert "[  1.5000,  -2.2500,   0.0000]" in output


def test_print_data_int32_2d(capfd):
    arr = np.array([[1, 2], [3, 4]], dtype=np.int32)
    with CTensor.from_numpy(arr, INT32) as ct:
        status, output = capture(capfd, lib.tensor_print_data, ct.ptr)
        assert status == 0
        assert "[[     1,      2],\n [     3,      4]]" in output


def test_print_data_int8(capfd):
    arr = np.array([-128, 127], dtype=np.int8)
    with CTensor.from_numpy(arr, INT8) as ct:
        status, output = capture(capfd, lib.tensor_print_data, ct.ptr)
        assert status == 0
        assert "[-128,  127]" in output


def test_print_data_int64(capfd):
    arr = np.array([42, -7], dtype=np.int64)
    with CTensor.from_numpy(arr, INT64) as ct:
        status, output = capture(capfd, lib.tensor_print_data, ct.ptr)
        assert status == 0
        assert "[      42,       -7]" in output


def test_print_data_bool(capfd):
    arr = np.array([True, False, True], dtype=np.bool_)
    with CTensor.from_numpy(arr, BOOL) as ct:
        status, output = capture(capfd, lib.tensor_print_data, ct.ptr)
        assert status == 0
        assert "[  true,  false,   true]" in output


def test_print_data_float16(capfd):
    with CTensor.zeros((2,), FLOAT16) as ct:
        words = (ctypes.c_uint16 * 2).from_address(ct.storage_data_ptr)
        words[0] = 0x3C00
        words[1] = 0xBC00
        status, output = capture(capfd, lib.tensor_print_data, ct.ptr)
        assert status == 0
        assert "[0x3c00, 0xbc00]" in output


def test_print_data_bfloat16(capfd):
    with CTensor.zeros((2,), BFLOAT16) as ct:
        words = (ctypes.c_uint16 * 2).from_address(ct.storage_data_ptr)
        words[0] = 0x3F80
        words[1] = 0xBF80
        status, output = capture(capfd, lib.tensor_print_data, ct.ptr)
        assert status == 0
        assert "[0x3f80, 0xbf80]" in output


def test_print_data_summary_1d(capfd):
    arr = np.arange(12, dtype=np.int32)
    with CTensor.from_numpy(arr, INT32) as ct:
        status, output = capture(capfd, lib.tensor_print_data, ct.ptr)
        assert status == 0
        assert "[     0,      1,      2,  ...,      9,     10,     11]" in output


def test_print_data_summary_2d(capfd):
    arr = np.arange(100, dtype=np.int32).reshape(10, 10)
    with CTensor.from_numpy(arr, INT32) as ct:
        status, output = capture(capfd, lib.tensor_print_data, ct.ptr)
        assert status == 0
        assert "shape=[10, 10]" in output
        assert "[[" in output
        assert "...,\n" in output
        assert output.rstrip().endswith("]]")


def test_print_data_respects_transpose_strides(capfd):
    arr = np.arange(6, dtype=np.int32).reshape(2, 3)
    with CTensor.from_numpy(arr, INT32) as base:
        view = base.transpose(0, 1)
        try:
            status, output = capture(capfd, lib.tensor_print_data, view.ptr)
            assert status == 0
            assert "is_view=true" in output
            assert "[[     0,      3],\n [     1,      4],\n [     2,      5]]" in output
        finally:
            view.free()


def test_print_data_respects_offset_and_stride(capfd):
    arr = np.arange(6, dtype=np.int32)
    with CTensor.from_numpy(arr, INT32) as base:
        view = Tensor()
        ctypes.memmove(
            ctypes.addressof(view),
            ctypes.addressof(base.ptr.contents),
            ctypes.sizeof(Tensor),
        )
        view.offset = 1
        view.shape[0] = 3
        view.stride[0] = 2
        view.numel = 3
        view.is_contiguous = False
        view.is_view = True

        status, output = capture(
            capfd, lib.tensor_print_data, ctypes.pointer(view)
        )
        assert status == 0
        assert "is_view=true" in output
        assert "[     1,      3,      5]" in output


def test_print_methods(capfd):
    arr = np.array([1.0, 2.0], dtype=np.float32)
    with CTensor.from_numpy(arr, FLOAT32) as ct:
        capfd.readouterr()
        ct.print_info()
        libc.fflush(None)
        info = capfd.readouterr().out
        assert "Tensor(dtype=float32" in info

        ct.print_data()
        libc.fflush(None)
        data = capfd.readouterr().out
        assert "[  1.0000,   2.0000]" in data
