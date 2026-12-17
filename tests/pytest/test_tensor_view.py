import ctypes
import time

import numpy as np
import pytest
import torch

from tensor_binding import (
    CTensor,
    FLOAT32,
    Tensor,
    lib,
    make_shape_array,
)


def make_tensors(shape):
    arr = np.arange(int(np.prod(shape)), dtype=np.float32).reshape(shape)
    return CTensor.from_numpy(arr, FLOAT32), torch.from_numpy(arr.copy())


def bench_us(fn, iterations=5000, repeats=5):
    for _ in range(100):
        fn()
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        for _ in range(iterations):
            fn()
        best = min(best, (time.perf_counter() - start) / iterations)
    return best * 1e6


@pytest.mark.parametrize(
    "shape,new_shape",
    [
        ((6,), (2, 3)),
        ((2, 3), (6,)),
        ((2, 3, 4), (6, 4)),
        ((2, 3, 4), (-1, 4)),
        ((2, 3, 4), (4, -1)),
        ((2, 1, 3), (2, 3)),
        ((1, 3), (3,)),
        ((2, 3, 4, 5), (2, 3, 4, 5)),
    ],
)
def test_view_matches_torch(shape, new_shape):
    ct, tt = make_tensors(shape)
    cv = ct.view(new_shape)
    tv = tt.view(*new_shape)
    try:
        assert cv.shape == tuple(tv.shape)
        assert cv.stride == tuple(tv.stride())
        assert cv.ndim == tv.ndim
        assert cv.numel == tv.numel()
        assert cv.is_contiguous == tv.is_contiguous()
        assert cv.is_view
        assert not ct.is_view
        assert cv.storage_address == ct.storage_address
        assert cv.storage_data_ptr == ct.storage_data_ptr
        assert ct.storage_ref_count == 2
        assert cv.ptr.contents.grad is None or not cv.ptr.contents.grad
        np.testing.assert_array_equal(cv.to_numpy(), tv.numpy())
    finally:
        cv.free()
        assert ct.storage_ref_count == 1
        ct.free()


@pytest.mark.parametrize(
    "new_shape",
    [
        (2, 4),
        (-1, -1),
        (0, 6),
        (-2, 3),
        (4, -1),
        (2, 0),
    ],
)
def test_view_invalid_matches_torch(new_shape):
    ct, tt = make_tensors((6,))
    try:
        with pytest.raises(RuntimeError):
            tt.view(*new_shape)
        with pytest.raises(RuntimeError):
            ct.view(new_shape)
        assert ct.storage_ref_count == 1
    finally:
        ct.free()


def test_view_of_non_contiguous_matches_torch():
    ct, tt = make_tensors((2, 3))
    ct_t = ct.transpose(0, 1)
    tt_t = tt.transpose(0, 1)
    try:
        assert not ct_t.is_contiguous
        assert not tt_t.is_contiguous()
        with pytest.raises(RuntimeError):
            tt_t.view(6)
        with pytest.raises(RuntimeError):
            ct_t.view((6,))
        assert ct.storage_ref_count == 2
    finally:
        ct_t.free()
        ct.free()


@pytest.mark.parametrize(
    "shape,dim0,dim1",
    [
        ((2, 3), 0, 1),
        ((2, 3), 1, 0),
        ((2, 3), 1, 1),
        ((2, 3, 4), 0, 1),
        ((2, 3, 4), 0, 2),
        ((2, 3, 4), 1, 2),
        ((2, 1, 3), 0, 2),
        ((1, 3), 0, 1),
        ((2, 3, 4, 5), 0, 3),
        ((2, 3, 4, 5), 1, 2),
    ],
)
def test_transpose_matches_torch(shape, dim0, dim1):
    ct, tt = make_tensors(shape)
    cv = ct.transpose(dim0, dim1)
    tv = tt.transpose(dim0, dim1)
    try:
        assert cv.shape == tuple(tv.shape)
        assert cv.stride == tuple(tv.stride())
        assert cv.ndim == tv.ndim
        assert cv.numel == tv.numel()
        assert cv.is_contiguous == tv.is_contiguous()
        assert cv.is_view
        assert not ct.is_view
        assert cv.storage_address == ct.storage_address
        assert cv.storage_data_ptr == ct.storage_data_ptr
        assert ct.storage_ref_count == 2
        assert ct.shape == shape
        assert ct.stride == tuple(tt.stride())
        np.testing.assert_array_equal(cv.to_numpy(), tv.numpy())
    finally:
        cv.free()
        assert ct.storage_ref_count == 1
        ct.free()


@pytest.mark.parametrize("dim0,dim1", [(0, 2), (2, 0), (2, 2)])
def test_transpose_invalid_dims(dim0, dim1):
    ct, tt = make_tensors((2, 3))
    try:
        with pytest.raises(IndexError):
            tt.transpose(dim0, dim1)
        with pytest.raises(RuntimeError):
            ct.transpose(dim0, dim1)
        assert ct.storage_ref_count == 1
    finally:
        ct.free()


def test_variable_numel_does_not_change_metadata():
    shape = (2, 3, 4)
    ct, tt = make_tensors(shape)
    try:
        assert ct.numel == int(np.prod(shape))
        assert ct.stride == tuple(tt.stride())
        assert ct.offset == 0
        assert ct.storage_ref_count == 1
    finally:
        ct.free()


def test_performance_view_vs_torch():
    shape = (64, 64)
    new_shape = (4096,)
    ct, tt = make_tensors(shape)

    c_shape = make_shape_array(new_shape)
    c_iters = 20000
    torch_iters = 20000

    def c_op():
        v = ctypes.POINTER(Tensor)()
        status = lib.tensor_view(ctypes.byref(v), ct.ptr, len(new_shape), c_shape)
        if status != 0:
            raise RuntimeError(f"tensor_view failed with status {status}")
        lib.tensor_free(v)

    def torch_op():
        v = tt.view(*new_shape)
        return v

    c_us = bench_us(c_op, iterations=c_iters)
    torch_us = bench_us(torch_op, iterations=torch_iters)
    try:
        print(
            f"\n[perf] view: C(ctypes) {c_us:.3f} us, PyTorch {torch_us:.3f} us, "
            f"ratio {c_us / torch_us:.2f}x"
        )
        assert c_us > 0
        assert torch_us > 0
    finally:
        ct.free()


def test_performance_transpose_vs_torch():
    shape = (64, 64)
    ct, tt = make_tensors(shape)

    def c_op():
        v = ctypes.POINTER(Tensor)()
        status = lib.tensor_transpose(ctypes.byref(v), ct.ptr, 0, 1)
        if status != 0:
            raise RuntimeError(f"tensor_transpose failed with status {status}")
        lib.tensor_free(v)

    def torch_op():
        v = tt.transpose(0, 1)
        return v

    c_us = bench_us(c_op, iterations=20000)
    torch_us = bench_us(torch_op, iterations=20000)
    try:
        print(
            f"\n[perf] transpose: C(ctypes) {c_us:.3f} us, PyTorch {torch_us:.3f} us, "
            f"ratio {c_us / torch_us:.2f}x"
        )
        assert c_us > 0
        assert torch_us > 0
    finally:
        ct.free()
