#ifndef HERMES_CUDA_KERNELS_H
#define HERMES_CUDA_KERNELS_H

#include "hermes/Tensor.h"

namespace hermes {

namespace cuda {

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

Tensor contiguous(const Tensor& a);
void fill(float* data, size_t count, float value);

Tensor gelu(const Tensor& a);
Tensor layerNorm(const Tensor& a, const Tensor& weight, const Tensor& bias, float eps);
Tensor softmax(const Tensor& a);
Tensor matmul(const Tensor& a, const Tensor& b);
Tensor bmm(const Tensor& a, const Tensor& b);
// Does not validate token ids, the caller must make sure they are < vocab_size
Tensor embedding(const Tensor& x, const Tensor& table);
void mask(Tensor& qkt);
size_t argmax(const Tensor& logits);

} // namespace cuda
} // namespace hermes

#endif