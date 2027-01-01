import ctypes

import numpy as np
import pytest
import torch

from tensor_binding import (
    BFLOAT16,
    BOOL,
    DTYPE_TO_NP,
    FLOAT16,
    FLOAT32,
    INT8,
    INT32,
    INT64,
    CTensor,
    Tensor,
    lib,
    make_shape_array,
)

TENSOR_ERR_NULL_PTR = 1
TENSOR_ERR_INVALID_DIM = 3
TENSOR_ERR_SHAPE_MISMATCH = 4
TENSOR_ERR_DTYPE_MISMATCH = 5
TENSOR_ERR_DEVICE_MISMATCH = 6
TENSOR_ERR_NOT_CONTIGUOUS = 7
TENSOR_ERR_UNSUPPORTED = 8

OPS = [
    ("add", lib.tensor_add, np.add, torch.add),
    ("sub", lib.tensor_sub, np.subtract, torch.subtract),
    ("mul", lib.tensor_mul, np.multiply, torch.multiply),
    ("div", lib.tensor_div, np.divide, torch.divide),
    ("maximum", lib.tensor_maximum, np.maximum, torch.maximum),
    ("minimum", lib.tensor_minimum, np.minimum, torch.minimum),
]


def make_operand(shape, dtype, start, step=1):
    np_dtype = np.dtype(DTYPE_TO_NP[dtype])
    numel = int(np.prod(shape)) if shape else 1
    arr = np.arange(start, start + numel * step, step, dtype=np_dtype)
    return arr.reshape(shape)


@pytest.mark.parametrize(
    "dtype, a_values, b_values",
    [
        (FLOAT32, [2, 3, 6, 4, 5, 6], [2, 1, 3, 2, 1, 3]),
        (FLOAT16, [2, 3, 6, 4, 5, 6], [2, 1, 3, 2, 1, 3]),
        (INT64, [2, 4, 6, 8, 10, 12], [2, 4, 5, 4, 5, 2]),
        (INT32, [2, 4, 6, 8, 10, 12], [2, 4, 5, 4, 5, 2]),
        (INT8, [2, 4, 6, 8, 10, 12], [2, 4, 5, 4, 5, 2]),
    ],
)
@pytest.mark.parametrize("op_name, c_op, np_op, torch_op", OPS, ids=[o[0] for o in OPS])
def test_ops_match_numpy_and_torch(
    op_name, c_op, np_op, torch_op, dtype, a_values, b_values
):
    shape = (2, 3)
    np_dtype = np.dtype(DTYPE_TO_NP[dtype])
    a_arr = np.array(a_values, dtype=np_dtype).reshape(shape)
    b_arr = np.array(b_values, dtype=np_dtype).reshape(shape)

    a = CTensor.from_numpy(a_arr, dtype)
    b = CTensor.from_numpy(b_arr, dtype)
    try:
        out = getattr(a, op_name)(b)
        try:
            expected = np_op(a_arr, b_arr).astype(np_dtype)

            assert out.ndim == len(shape)
            assert out.shape == shape
            assert out.numel == a_arr.size
            assert out.dtype == dtype
            assert out.offset == 0
            assert out.is_contiguous
            assert not out.is_view
            assert out.storage_ref_count == 1
            assert out.storage_address != a.storage_address
            assert out.storage_address != b.storage_address

            np.testing.assert_array_equal(out.to_numpy(), expected)
            if dtype in (FLOAT32, FLOAT16):
                torch_a = torch.from_numpy(a_arr.copy())
                torch_b = torch.from_numpy(b_arr.copy())
                torch_expected = (
                    torch_op(torch_a, torch_b).numpy().astype(np_dtype)
                )
                np.testing.assert_array_equal(out.to_numpy(), torch_expected)
        finally:
            out.free()
    finally:
        b.free()
        a.free()


@pytest.mark.parametrize(
    "shape",
    [(), (1,), (4,), (2, 3), (2, 3, 4), (0, 3)],
)
@pytest.mark.parametrize("op_name, c_op, np_op, torch_op", OPS, ids=[o[0] for o in OPS])
def test_ops_shape_metadata(op_name, c_op, np_op, torch_op, shape):
    a_arr = make_operand(shape, FLOAT32, 1)
    b_arr = make_operand(shape, FLOAT32, 2)
    a = CTensor.from_numpy(a_arr, FLOAT32)
    b = CTensor.from_numpy(b_arr, FLOAT32)
    try:
        out = getattr(a, op_name)(b)
        try:
            assert out.shape == shape
            assert out.ndim == len(shape)
            assert out.numel == a_arr.size
            assert out.dtype == FLOAT32
            assert out.is_contiguous
            assert out.storage_ref_count == 1
            expected = np_op(a_arr, b_arr).astype(np.float32)
            np.testing.assert_array_equal(out.to_numpy(), expected)
        finally:
            out.free()
    finally:
        b.free()
        a.free()


def test_ops_scalar():
    a = CTensor.from_numpy(np.array(6.0, dtype=np.float32), FLOAT32)
    b = CTensor.from_numpy(np.array(3.0, dtype=np.float32), FLOAT32)
    try:
        for op_name, expected in [
            ("add", 9.0),
            ("sub", 3.0),
            ("mul", 18.0),
            ("div", 2.0),
            ("maximum", 6.0),
            ("minimum", 3.0),
        ]:
            out = getattr(a, op_name)(b)
            try:
                assert out.ndim == 0
                assert out.numel == 1
                assert out.shape == ()
                assert out.to_numpy().item() == pytest.approx(expected)
            finally:
                out.free()
    finally:
        b.free()
        a.free()


def test_ops_empty():
    shape = (0, 3)
    a = CTensor.zeros(shape, FLOAT32)
    b = CTensor.zeros(shape, FLOAT32)
    try:
        for op_name, _, _, _ in OPS:
            out = getattr(a, op_name)(b)
            try:
                assert out.shape == shape
                assert out.ndim == 2
                assert out.numel == 0
                assert out.storage_bytes == 0
                assert out.dtype == FLOAT32
            finally:
                out.free()
    finally:
        b.free()
        a.free()


def test_ops_bool_truth_table():
    a_arr = np.array([False, False, True, True], dtype=np.bool_)
    b_arr = np.array([False, True, False, True], dtype=np.bool_)
    expected = {
        "add": np.array([False, True, True, True]),
        "sub": np.array([False, False, True, False]),
        "mul": np.array([False, False, False, True]),
        "div": np.array([False, False, False, True]),
        "maximum": np.array([False, True, True, True]),
        "minimum": np.array([False, False, False, True]),
    }
    a = CTensor.from_numpy(a_arr, BOOL)
    b = CTensor.from_numpy(b_arr, BOOL)
    try:
        for op_name in expected:
            out = getattr(a, op_name)(b)
            try:
                assert out.dtype == BOOL
                np.testing.assert_array_equal(out.to_numpy(), expected[op_name])
            finally:
                out.free()
    finally:
        b.free()
        a.free()


def test_ops_dtypes():
    shape = (3,)

    a = CTensor.ones(shape, INT64)
    b = CTensor.ones(shape, INT64)
    try:
        out = a.add(b)
        try:
            np.testing.assert_array_equal(out.to_numpy(), np.full(shape, 2, dtype=np.int64))
        finally:
            out.free()
    finally:
        b.free()
        a.free()

    a = CTensor.ones(shape, INT8)
    b = CTensor.ones(shape, INT8)
    try:
        out = a.mul(b)
        try:
            np.testing.assert_array_equal(out.to_numpy(), np.ones(shape, dtype=np.int8))
        finally:
            out.free()
    finally:
        b.free()
        a.free()

    for dtype, expected_word in [(FLOAT16, 0x4000), (BFLOAT16, 0x4000)]:
        a = CTensor.ones(shape, dtype)
        b = CTensor.ones(shape, dtype)
        try:
            out = a.add(b)
            try:
                assert out.dtype == dtype
                words = (ctypes.c_uint16 * 3).from_address(out.storage_data_ptr)
                assert list(words) == [expected_word] * 3
            finally:
                out.free()
        finally:
            b.free()
            a.free()


def test_ops_bfloat16_ops():
    shape = (4,)
    a = CTensor.ones(shape, BFLOAT16)
    b = CTensor.ones(shape, BFLOAT16)
    try:
        expected_words = {
            "add": 0x4000,
            "sub": 0x0000,
            "mul": 0x3F80,
            "div": 0x3F80,
            "maximum": 0x3F80,
            "minimum": 0x3F80,
        }
        for op_name, word in expected_words.items():
            out = getattr(a, op_name)(b)
            try:
                words = (ctypes.c_uint16 * 4).from_address(out.storage_data_ptr)
                assert list(words) == [word] * 4
            finally:
                out.free()
    finally:
        b.free()
        a.free()


def test_sum_mean():
    shape = (2, 3)
    arr = np.arange(1, 7, dtype=np.float32).reshape(shape)
    a = CTensor.from_numpy(arr, FLOAT32)
    try:
        for dim, np_dtype in [(0, (3,)), (1, (2,)), (-1, (2,))]:
            out_sum = a.sum(dim)
            try:
                assert out_sum.shape == np_dtype
                np.testing.assert_array_equal(out_sum.to_numpy(), arr.sum(axis=dim))
            finally:
                out_sum.free()
            out_mean = a.mean(dim)
            try:
                assert out_mean.shape == np_dtype
                np.testing.assert_allclose(out_mean.to_numpy(), arr.mean(axis=dim))
            finally:
                out_mean.free()
    finally:
        a.free()


@pytest.mark.parametrize("dtype", [FLOAT32, FLOAT16], ids=["float32", "float16"])
@pytest.mark.parametrize(
    "shape, dim",
    [
        ((3,), 0),
        ((3,), -1),
        ((2, 3), 0),
        ((2, 3), -1),
        ((2, 3, 4), 0),
        ((2, 3, 4), 1),
        ((2, 3, 4), -1),
    ],
)
def test_softmax_matches_torch(dtype, shape, dim):
    np_dtype = np.dtype(DTYPE_TO_NP[dtype])
    numel = int(np.prod(shape))
    arr = np.linspace(-2.0, 3.0, numel, dtype=np.float32).reshape(shape)
    arr = arr.astype(np_dtype)
    a = CTensor.from_numpy(arr, dtype)
    try:
        out = a.softmax(dim)
        try:
            assert out.ndim == len(shape)
            assert out.shape == shape
            assert out.numel == arr.size
            assert out.dtype == dtype
            assert out.offset == 0
            assert out.is_contiguous
            assert not out.is_view
            assert out.storage_ref_count == 1
            assert out.storage_address != a.storage_address

            torch_expected = (
                torch.softmax(torch.from_numpy(arr.copy()), dim=dim)
                .numpy()
                .astype(np_dtype)
            )
            atol = 1e-5 if dtype == FLOAT32 else 1e-3
            np.testing.assert_allclose(
                out.to_numpy(), torch_expected, rtol=1e-5 if dtype == FLOAT32 else 1e-3, atol=atol
            )
            np.testing.assert_array_equal(a.to_numpy(), arr)
        finally:
            out.free()
    finally:
        a.free()


def test_softmax_invalid_dim():
    a = CTensor.ones((2, 3), FLOAT32)
    try:
        out = ctypes.pointer(a.ptr.contents)
        assert lib.tensor_softmax(ctypes.byref(out), a.ptr, 2) == TENSOR_ERR_INVALID_DIM
        assert not out
        out = ctypes.pointer(a.ptr.contents)
        assert lib.tensor_softmax(ctypes.byref(out), a.ptr, -3) == TENSOR_ERR_INVALID_DIM
        assert not out
    finally:
        a.free()


@pytest.mark.parametrize("op_name, c_op, np_op, torch_op", OPS, ids=[o[0] for o in OPS])
def test_ops_invalid_null_args(op_name, c_op, np_op, torch_op):
    shape = (2, 3)
    a = CTensor.ones(shape, FLOAT32)
    b = CTensor.ones(shape, FLOAT32)
    try:
        assert c_op(None, a.ptr, b.ptr) == TENSOR_ERR_NULL_PTR

        out = ctypes.pointer(a.ptr.contents)
        assert c_op(ctypes.byref(out), None, b.ptr) == TENSOR_ERR_NULL_PTR
        assert not out

        out = ctypes.pointer(a.ptr.contents)
        assert c_op(ctypes.byref(out), a.ptr, None) == TENSOR_ERR_NULL_PTR
        assert not out
    finally:
        b.free()
        a.free()


@pytest.mark.parametrize("op_name, c_op, np_op, torch_op", OPS, ids=[o[0] for o in OPS])
def test_ops_dtype_mismatch(op_name, c_op, np_op, torch_op):
    shape = (4,)
    a = CTensor.ones(shape, FLOAT32)
    b = CTensor.ones(shape, INT32)
    try:
        out = ctypes.pointer(a.ptr.contents)
        status = c_op(ctypes.byref(out), a.ptr, b.ptr)
        assert status == TENSOR_ERR_DTYPE_MISMATCH
        assert not out
    finally:
        b.free()
        a.free()


@pytest.mark.parametrize("op_name, c_op, np_op, torch_op", OPS, ids=[o[0] for o in OPS])
def test_ops_shape_mismatch(op_name, c_op, np_op, torch_op):
    a = CTensor.ones((2, 3), FLOAT32)
    b = CTensor.ones((3, 2), FLOAT32)
    c = CTensor.ones((6,), FLOAT32)
    try:
        for other in (b, c):
            out = ctypes.pointer(a.ptr.contents)
            status = c_op(ctypes.byref(out), a.ptr, other.ptr)
            assert status == TENSOR_ERR_SHAPE_MISMATCH
            assert not out
    finally:
        c.free()
        b.free()
        a.free()


@pytest.mark.parametrize("op_name, c_op, np_op, torch_op", OPS, ids=[o[0] for o in OPS])
def test_ops_non_contiguous(op_name, c_op, np_op, torch_op):
    a = CTensor.ones((3, 3), FLOAT32)
    b = CTensor.ones((3, 3), FLOAT32)
    t = a.transpose(0, 1)
    try:
        assert not t.is_contiguous
        assert b.is_contiguous
        for lhs, rhs in ((t, t), (a, t), (t, b)):
            out = ctypes.pointer(a.ptr.contents)
            status = c_op(ctypes.byref(out), lhs.ptr, rhs.ptr)
            assert status == TENSOR_ERR_NOT_CONTIGUOUS
            assert not out
    finally:
        t.free()
        b.free()
        a.free()


@pytest.mark.parametrize("op_name, c_op, np_op, torch_op", OPS, ids=[o[0] for o in OPS])
def test_ops_unsupported_device(op_name, c_op, np_op, torch_op):
    shape = (2, 3)
    a = CTensor.ones(shape, FLOAT32)
    b = CTensor.ones(shape, FLOAT32)
    try:
        a.ptr.contents.device.type = 2
        b.ptr.contents.device.type = 2
        out = ctypes.pointer(a.ptr.contents)
        status = c_op(ctypes.byref(out), a.ptr, b.ptr)
        assert status == TENSOR_ERR_UNSUPPORTED
        assert not out
    finally:
        b.free()
        a.free()


@pytest.mark.parametrize("op_name, c_op, np_op, torch_op", OPS, ids=[o[0] for o in OPS])
def test_ops_device_mismatch(op_name, c_op, np_op, torch_op):
    shape = (2, 3)
    a = CTensor.ones(shape, FLOAT32)
    b = CTensor.ones(shape, FLOAT32)
    try:
        a.ptr.contents.device.type = 1
        out = ctypes.pointer(a.ptr.contents)
        status = c_op(ctypes.byref(out), a.ptr, b.ptr)
        assert status == TENSOR_ERR_DEVICE_MISMATCH
        assert not out

        a.ptr.contents.device.type = 0
        a.ptr.contents.device.index = 1
        out = ctypes.pointer(a.ptr.contents)
        status = c_op(ctypes.byref(out), a.ptr, b.ptr)
        assert status == TENSOR_ERR_DEVICE_MISMATCH
        assert not out
    finally:
        b.free()
        a.free()


def test_ops_inputs_not_modified():
    shape = (2, 3)
    a_arr = np.arange(6, dtype=np.float32).reshape(shape)
    b_arr = np.arange(10, 16, dtype=np.float32).reshape(shape)
    a = CTensor.from_numpy(a_arr, FLOAT32)
    b = CTensor.from_numpy(b_arr, FLOAT32)
    try:
        out = a.add(b)
        try:
            np.testing.assert_array_equal(a.to_numpy(), a_arr)
            np.testing.assert_array_equal(b.to_numpy(), b_arr)
            np.testing.assert_array_equal(out.to_numpy(), a_arr + b_arr)
            assert out.storage_address != a.storage_address
            assert out.storage_address != b.storage_address
        finally:
            out.free()
    finally:
        b.free()
        a.free()


def test_ops_div_by_zero_float():
    a_arr = np.array([1.0, -1.0, 0.0], dtype=np.float32)
    b_arr = np.array([0.0, 0.0, 0.0], dtype=np.float32)
    a = CTensor.from_numpy(a_arr, FLOAT32)
    b = CTensor.from_numpy(b_arr, FLOAT32)
    try:
        out = a.div(b)
        try:
            result = out.to_numpy()
            assert np.isposinf(result[0])
            assert np.isneginf(result[1])
            assert np.isnan(result[2])
        finally:
            out.free()
    finally:
        b.free()
        a.free()
