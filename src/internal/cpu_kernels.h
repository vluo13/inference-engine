#ifndef HERMES_CPU_KERNELS_H
#define HERMES_CPU_KERNELS_H

#include "hermes/Tensor.h"

namespace hermes {

namespace cpu {

Tensor gelu(const Tensor& a);
Tensor layerNorm(const Tensor& a, const Tensor& weight, const Tensor& bias, float eps); 
Tensor softmax(const Tensor& a);
void gemm(const float* a, const float* b, float* out, size_t M, size_t K, size_t N);
void gemm2(const float* a, const float* b, float* out, size_t M, size_t K, size_t N);
void gemm3(const float* a, const float* b, float* out, size_t M, size_t K, size_t N);
void gemm4(const float* a, const float* b, float* out, size_t M, size_t K, size_t N);
void gemm5(const float* a, const float* b, float* out, size_t M, size_t K, size_t N);
void gemm6(const float* a, const float* b, float* out, size_t M, size_t K, size_t N);
Tensor matmul(const Tensor& a, const Tensor& b);
Tensor bmm(const Tensor& a, const Tensor& b);

} // namespace cpu
} // namespace hermes

#endif