#ifndef HERMES_OPS_H
#define HERMES_OPS_H

#include "hermes/Tensor.h"

namespace hermes {

// Binary ops (broadcast)
Tensor add(const Tensor& a, const Tensor& b);
Tensor add(const Tensor& a, float b);
Tensor add(float a, const Tensor& b);
Tensor sub(const Tensor& a, const Tensor& b);
Tensor sub(const Tensor& a, float b);
Tensor sub(float a, const Tensor& b);
Tensor mul(const Tensor& a, const Tensor& b);
Tensor mul(const Tensor& a, float b);
Tensor mul(float a, const Tensor& b);
Tensor div(const Tensor& a, const Tensor& b);
Tensor div(const Tensor& a, float b);
Tensor div(float a, const Tensor& b);

// GPT2 specific
Tensor gelu(const Tensor& a);
Tensor layerNorm(const Tensor& a, const Tensor& weight, const Tensor& bias, float eps=1e-5f); 
Tensor softmax(const Tensor& a);
Tensor matmul(const Tensor& a, const Tensor& b);
Tensor bmm(const Tensor& a, const Tensor& b);
size_t argmax(Tensor logits, size_t vocab_size);

// Returns src itself (shared storage) if it is already on `to`
Tensor copy(const Tensor& src, DeviceType to);

}

#endif