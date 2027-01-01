#ifndef __AUTOGRADE_H__
#define __AUTOGRADE_H__

#include <stdbool.h>
#include <stddef.h>
#include "tensor.h"
#include "tensor_core.h"

typedef struct AutogradNode AutogradNode;
typedef struct AutogradEdge AutogradEdge;
typedef void (*AutogradFreeFn)(void *ctx);

typedef TensorStatus (*AutogradBackwardFn)(
    AutogradNode *node,
    Tensor *grad_output,
    Tensor **grad_inputs);

struct AutogradEdge {
    Tensor *tensor;
    AutogradNode *node;
};

struct AutogradNode {
    AutogradBackwardFn backward;
    AutogradEdge *inputs;
    i64 input_count;
    Tensor **saved;
    i64 saved_count;
    void *ctx;
    AutogradFreeFn free_ctx;
    Tensor *output;
    int ref_count;
};

AutogradNode *autograd_node_create(
    AutogradBackwardFn backward,
    Tensor **inputs,
    i64 input_count,
    Tensor **saved,
    i64 saved_count);

void autograd_node_set_ctx(AutogradNode *node, void *ctx, AutogradFreeFn free_ctx);
void autograd_node_retain(AutogradNode *node);
void autograd_node_release(AutogradNode *node);

TensorStatus autograd_attach(Tensor *output, AutogradNode *node);

TensorStatus tensor_backward(Tensor *root, Tensor *grad_output);
TensorStatus tensor_zero_grad(Tensor *tensor);

bool autograd_is_grad_enabled(void);
void autograd_set_grad_enabled(bool enabled);

#endif
