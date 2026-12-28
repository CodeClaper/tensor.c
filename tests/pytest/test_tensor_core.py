import ctypes

import numpy as np
import pytest
import torch

from tensor_binding import (
    BFLOAT16,
    BOOL,
    CPU,
    DTYPE_TO_NP,
    FLOAT16,
    FLOAT32,
    INT8,
    INT32,
    INT64,
    Tensor,
    CTensor,
    lib,
    make_shape_array,
)

TENSOR_ERR_NULL_PTR = 1
TENSOR_ERR_INVALID_DIM = 3
TENSOR_ERR_UNSUPPORTED = 8


def make_values(shape, dtype):
    np_dtype = np.dtype(DTYPE_TO_NP[dtype])
    numel = int(np.prod(shape)) if shape else 1
    if dtype == BOOL:
        arr = (np.arange(numel) % 2 == 1).reshape(shape)
    else:
        arr = np.arange(numel, dtype=np_dtype).reshape(shape)
    return np.asarray(arr, dtype=np_dtype)


@pytest.mark.parametrize(
    "shape",
    [
        (),
        (3,),
        (2, 3),
        (2, 3, 4),
        (2, 3, 1, 2, 2, 3, 1, 2),
        (0, 3),
    ],
)
def test_create_matches_numpy_metadata(shape):
    arr = make_values(shape, FLOAT32)
    with CTensor.from_numpy(arr, FLOAT32) as ct:
        expected_strides = [0] * len(shape)
        if shape:
            expected_strides[-1] = 1
            for i in range(len(shape) - 2, -1, -1):
                expected_strides[i] = expected_strides[i + 1] * shape[i + 1]

        assert ct.ndim == len(shape)
        assert ct.shape == tuple(shape)
        assert tuple(ct.stride) == tuple(expected_strides)
        assert ct.numel == arr.size
        assert ct.dtype == FLOAT32
        assert ct.offset == 0
        assert ct.is_contiguous
        assert not ct.is_view
        assert not ct.requires_grad
        assert ct.storage_ref_count == 1
        assert ct.storage_bytes == arr.nbytes
        if arr.nbytes:
            assert ct.storage_data_ptr % 64 == 0
            np.testing.assert_array_equal(ct.to_numpy(), arr)


def new_out():
    return ctypes.POINTER(Tensor)()


def test_create_invalid_args():
    shape = make_shape_array((2, 3))

    status = lib.tensor_create(None, FLOAT32, 1, shape, CPU)
    assert status == TENSOR_ERR_NULL_PTR

    status = lib.tensor_create(ctypes.byref(new_out()), FLOAT32, -1, shape, CPU)
    assert status == TENSOR_ERR_INVALID_DIM

    status = lib.tensor_create(ctypes.byref(new_out()), FLOAT32, 9, shape, CPU)
    assert status == TENSOR_ERR_INVALID_DIM

    status = lib.tensor_create(ctypes.byref(new_out()), FLOAT32, 1, None, CPU)
    assert status == TENSOR_ERR_NULL_PTR

    status = lib.tensor_create(
        ctypes.byref(new_out()), FLOAT32, 1, make_shape_array((-1,)), CPU
    )
    assert status == TENSOR_ERR_INVALID_DIM

    status = lib.tensor_create(ctypes.byref(new_out()), 999, 1, shape, CPU)
    assert status == TENSOR_ERR_UNSUPPORTED


def test_create_status_is_ok_for_supported_dtypes():
    for dtype in [FLOAT32, FLOAT16, BFLOAT16, INT64, INT32, INT8, BOOL]:
        with CTensor.zeros((2, 3), dtype) as ct:
            assert ct.dtype == dtype
            assert ct.numel == 6
            assert ct.shape == (2, 3)
            assert ct.offset == 0
            assert ct.is_contiguous
            assert ct.storage_ref_count == 1


@pytest.mark.parametrize("dtype", [FLOAT32, FLOAT16, INT64, INT32, INT8, BOOL])
def test_zeros_and_ones_match_numpy(dtype):
    shape = (2, 3)
    np_dtype = np.dtype(DTYPE_TO_NP[dtype])

    with CTensor.zeros(shape, dtype) as zeros:
        np.testing.assert_array_equal(
            zeros.to_numpy(), np.zeros(shape, dtype=np_dtype)
        )
        assert zeros.storage_bytes == 6 * np_dtype.itemsize

    with CTensor.ones(shape, dtype) as ones:
        expected = np.ones(shape, dtype=np_dtype)
        np.testing.assert_array_equal(ones.to_numpy(), expected)


def test_zeros_and_ones_scalar_and_empty():
    with CTensor.zeros((), FLOAT32) as scalar:
        assert scalar.ndim == 0
        assert scalar.numel == 1
        np.testing.assert_array_equal(scalar.to_numpy(), np.array(0.0, dtype=np.float32))

    with CTensor.ones((), INT32) as scalar:
        assert scalar.ndim == 0
        assert scalar.numel == 1
        assert scalar.to_numpy().item() == 1

    with CTensor.zeros((0, 3), INT32) as empty:
        assert empty.numel == 0
        assert empty.storage_bytes == 0
        assert empty.shape == (0, 3)

    with CTensor.ones((0, 3), INT32) as empty:
        assert empty.numel == 0
        assert empty.storage_bytes == 0


def test_zeros_and_ones_bfloat16_bits():
    with CTensor.zeros((4,), BFLOAT16) as zeros:
        assert ctypes.string_at(zeros.storage_data_ptr, zeros.storage_bytes) == b"\x00" * 8

    with CTensor.ones((4,), BFLOAT16) as ones:
        words = (ctypes.c_uint16 * 4).from_address(ones.storage_data_ptr)
        assert list(words) == [0x3F80] * 4

    with CTensor.ones((4,), FLOAT16) as ones_f16:
        words = (ctypes.c_uint16 * 4).from_address(ones_f16.storage_data_ptr)
        assert list(words) == [0x3C00] * 4


def test_create_zeros_ones_randn_invalid():
    shape = make_shape_array((2, 3))

    for fn in (
        lib.tensor_create_zeros,
        lib.tensor_create_ones,
        lib.tensor_create_randn,
    ):
        assert fn(None, FLOAT32, 1, shape, CPU) == TENSOR_ERR_NULL_PTR
        assert fn(ctypes.byref(new_out()), FLOAT32, -1, shape, CPU) == TENSOR_ERR_INVALID_DIM
        assert fn(ctypes.byref(new_out()), FLOAT32, 9, shape, CPU) == TENSOR_ERR_INVALID_DIM
        assert fn(ctypes.byref(new_out()), FLOAT32, 1, None, CPU) == TENSOR_ERR_NULL_PTR
        assert (
            fn(ctypes.byref(new_out()), FLOAT32, 1, make_shape_array((-1,)), CPU)
            == TENSOR_ERR_INVALID_DIM
        )

    for dtype in (INT64, INT32, INT8, BOOL):
        status = lib.tensor_create_randn(ctypes.byref(new_out()), dtype, 1, shape, CPU)
        assert status == TENSOR_ERR_UNSUPPORTED

    for fn in (lib.tensor_create_zeros, lib.tensor_create_ones):
        status = fn(ctypes.byref(new_out()), 999, 1, shape, CPU)
        assert status == TENSOR_ERR_UNSUPPORTED


@pytest.mark.parametrize("dtype", [FLOAT32, FLOAT16])
def test_create_randn_matches_finite_float_contract(dtype):
    shape = (64, 64)
    with CTensor.randn(shape, dtype) as ct:
        arr = ct.to_numpy()
        assert arr.shape == shape
        assert arr.dtype == np.dtype(DTYPE_TO_NP[dtype])
        assert np.all(np.isfinite(arr))
        assert np.unique(arr).size > 1


def test_create_randn_bfloat16_is_finite_and_varies():
    with CTensor.randn((64, 64), BFLOAT16) as ct:
        words = (ctypes.c_uint16 * ct.numel).from_address(ct.storage_data_ptr)
        values = [int(w) for w in words]
        assert len(set(values)) > 1
        assert all((w & 0x7F80) != 0x7F80 for w in values)


def test_create_randn_distribution():
    n = 10000
    with CTensor.randn((n,), FLOAT32) as ct:
        data = ct.to_numpy()
    mean = float(data.mean())
    var = float(data.var())
    assert abs(mean) < 0.1
    assert abs(var - 1.0) < 0.2


def test_is_contiguous_matches_torch():
    shape = (2, 3, 4)
    arr = make_values(shape, FLOAT32)
    with CTensor.from_numpy(arr, FLOAT32) as ct:
        assert ct.is_contiguous
        for dim0, dim1 in [(0, 1), (0, 2), (1, 2), (1, 1)]:
            view = ct.transpose(dim0, dim1)
            try:
                torch_view = torch.from_numpy(arr).transpose(dim0, dim1)
                assert view.is_contiguous == torch_view.is_contiguous()
            finally:
                view.free()


def test_is_contiguous_null_args():
    result = ctypes.c_bool(True)
    assert lib.tensor_is_contiguous(None, ctypes.byref(result)) == TENSOR_ERR_NULL_PTR
    assert result.value is False
    status = lib.tensor_is_contiguous(None, None)
    assert status == TENSOR_ERR_NULL_PTR


@pytest.mark.parametrize("dtype", [FLOAT32, FLOAT16, INT64, INT32, INT8, BOOL])
def test_get_ptr_matches_numpy(dtype):
    shape = (2, 3)
    arr = make_values(shape, dtype)
    itemsize = np.dtype(DTYPE_TO_NP[dtype]).itemsize

    with CTensor.from_numpy(arr, dtype) as ct:
        base = ct.storage_data_ptr
        for i in range(shape[0]):
            for j in range(shape[1]):
                ptr = ct.get_ptr((i, j))
                flat = i * shape[1] + j
                assert ptr == base + flat * itemsize
                assert ctypes.string_at(ptr, itemsize) == arr[i, j].tobytes()


@pytest.mark.parametrize("dtype", [FLOAT32, INT32, INT64, INT8, BOOL])
def test_set_get_ptr_roundtrip(dtype):
    shape = (2, 3)
    np_dtype = np.dtype(DTYPE_TO_NP[dtype])
    with CTensor.zeros(shape, dtype) as ct:
        values = [[1, 2, 3], [4, 5, 6]]
        for i in range(shape[0]):
            for j in range(shape[1]):
                ct.set_ptr((i, j), values[i][j])
        np.testing.assert_array_equal(
            ct.to_numpy(), np.array(values, dtype=np_dtype)
        )
        for i in range(shape[0]):
            for j in range(shape[1]):
                ptr = ct.get_ptr((i, j))
                assert ctypes.string_at(ptr, np_dtype.itemsize) == np.array(
                    values[i][j], dtype=np_dtype
                ).tobytes()


def test_set_ptr_overwrite_and_scalar():
    with CTensor.zeros((), FLOAT32) as scalar:
        assert scalar.ndim == 0
        assert scalar.get_ptr() == scalar.storage_data_ptr
        scalar.set_ptr(None, 42.0)
        scalar.set_ptr(None, 13.5)
        assert scalar.to_numpy().item() == pytest.approx(13.5)
        assert scalar.get_ptr(()) == scalar.storage_data_ptr


def test_get_ptr_scalar():
    shape = ()
    arr = make_values(shape, FLOAT32)
    with CTensor.from_numpy(arr, FLOAT32) as ct:
        assert ct.ndim == 0
        assert ct.numel == 1
        assert ct.get_ptr() == ct.storage_data_ptr
        assert ct.get_ptr(()) == ct.storage_data_ptr
        assert ctypes.string_at(ct.get_ptr(), 4) == arr.tobytes()


def test_get_ptr_respects_offset():
    shape = (2, 3)
    arr = make_values(shape, FLOAT32)
    itemsize = np.dtype(np.float32).itemsize
    with CTensor.from_numpy(arr, FLOAT32) as ct:
        ct.ptr.contents.offset = 1
        plain = arr.reshape(-1)
        for i in range(shape[0]):
            for j in range(shape[1]):
                flat = i * shape[1] + j
                if 1 + flat >= plain.size:
                    continue
                ptr = ct.get_ptr((i, j))
                assert ptr == ct.storage_data_ptr + (1 + flat) * itemsize
                assert ctypes.string_at(ptr, itemsize) == plain[1 + flat].tobytes()


def test_get_ptr_respects_strides():
    shape = (2, 3)
    arr = make_values(shape, FLOAT32)
    itemsize = np.dtype(np.float32).itemsize
    with CTensor.from_numpy(arr, FLOAT32) as ct:
        vt = ct.transpose(0, 1)
        try:
            assert vt.shape == (3, 2)
            assert vt.stride == (1, 3)
            assert not vt.is_contiguous
            for i in range(3):
                for j in range(2):
                    ptr = vt.get_ptr((i, j))
                    expected_flat = j * 3 + i
                    assert ptr == ct.storage_data_ptr + expected_flat * itemsize
                    assert ptr == ct.get_ptr((j, i))
                    assert ctypes.string_at(ptr, itemsize) == arr[j, i].tobytes()
        finally:
            vt.free()


def test_get_ptr_invalid_indices_return_null():
    arr = make_values((2, 3), FLOAT32)
    with CTensor.from_numpy(arr, FLOAT32) as ct:
        for indices in [(-1, 0), (2, 0), (0, 3), (0, -1)]:
            out = ctypes.c_void_p(0x1)
            status = lib.tensor_get_ptr(
                ct.ptr, make_shape_array(indices), ctypes.byref(out)
            )
            assert status == TENSOR_ERR_INVALID_DIM
            assert not out.value

        out = ctypes.c_void_p(0x1)
        status = lib.tensor_get_ptr(None, make_shape_array((0, 0)), ctypes.byref(out))
        assert status == TENSOR_ERR_NULL_PTR
        assert not out.value

        out = ctypes.c_void_p(0x1)
        status = lib.tensor_get_ptr(ct.ptr, None, ctypes.byref(out))
        assert status == TENSOR_ERR_NULL_PTR
        assert not out.value

        status = lib.tensor_get_ptr(ct.ptr, make_shape_array((0, 0)), None)
        assert status == TENSOR_ERR_NULL_PTR


def test_get_ptr_empty_tensor_returns_null():
    with CTensor.zeros((0, 3), FLOAT32) as ct:
        out = ctypes.c_void_p(0x1)
        status = lib.tensor_get_ptr(
            ct.ptr, make_shape_array((0, 0)), ctypes.byref(out)
        )
        assert status == TENSOR_ERR_NULL_PTR
        assert not out.value


def test_set_ptr_invalid_args():
    arr = make_values((2, 3), INT32)
    with CTensor.from_numpy(arr, INT32) as ct:
        value = ctypes.c_int32(123)
        status = lib.tensor_set_ptr(
            ct.ptr, make_shape_array((-1, 0)), ctypes.byref(value)
        )
        assert status == TENSOR_ERR_INVALID_DIM

        status = lib.tensor_set_ptr(
            ct.ptr, make_shape_array((2, 0)), ctypes.byref(value)
        )
        assert status == TENSOR_ERR_INVALID_DIM

        status = lib.tensor_set_ptr(
            ct.ptr, make_shape_array((0, 3)), ctypes.byref(value)
        )
        assert status == TENSOR_ERR_INVALID_DIM

        status = lib.tensor_set_ptr(
            ct.ptr, make_shape_array((0, 0)), None
        )
        assert status == TENSOR_ERR_NULL_PTR

        status = lib.tensor_set_ptr(
            None, make_shape_array((0, 0)), ctypes.byref(value)
        )
        assert status == TENSOR_ERR_NULL_PTR

        status = lib.tensor_set_ptr(ct.ptr, None, ctypes.byref(value))
        assert status == TENSOR_ERR_NULL_PTR

        np.testing.assert_array_equal(ct.to_numpy(), arr)
