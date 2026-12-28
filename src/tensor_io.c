#include "tensor_io.h"
#include "cpu/tensor_io_cpu.h"

TensorStatus tensor_print_info(Tensor *tensor) {
    if (!tensor) return tensor_print_info_cpu(tensor);

    switch (tensor->device.type) {
        case CPU:
            return tensor_print_info_cpu(tensor);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}

TensorStatus tensor_print_data(Tensor *tensor) {
    if (!tensor) return tensor_print_data_cpu(tensor);

    switch (tensor->device.type) {
        case CPU:
            return tensor_print_data_cpu(tensor);
        default:
            return TENSOR_ERR_UNSUPPORTED;
    }
}
