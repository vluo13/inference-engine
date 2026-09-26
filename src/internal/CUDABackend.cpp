#include <stdexcept>
#include <string>
#include <cuda_runtime.h>

#include "internal/Backend.h"
#include "internal/cuda_kernels.h"
#include "hermes/Tensor.h"

namespace hermes {

namespace {

class CUDABackend : public Backend {
public:
    // Binary ops (broadcast)
    Tensor add(const Tensor& a, const Tensor& b) const override;
    Tensor add(const Tensor& a, float b) const override;
    Tensor add(float a, const Tensor& b) const override;
    Tensor sub(const Tensor& a, const Tensor& b) const override;
    Tensor sub(const Tensor& a, float b) const override;
    Tensor sub(float a, const Tensor& b) const override;
    Tensor mul(const Tensor& a, const Tensor& b) const override;
    Tensor mul(const Tensor& a, float b) const override;
    Tensor mul(float a, const Tensor& b) const override;
    Tensor div(const Tensor& a, const Tensor& b) const override;
    Tensor div(const Tensor& a, float b) const override;
    Tensor div(float a, const Tensor& b) const override;

    // Tensor ops, the Backend defaults dereference device memory on the CPU so these must be overridden
    Tensor contiguous(const Tensor& a) const override;
    void fill(float* data, size_t count, float value) const override;
    void copyFromHost(Tensor& dst, const Tensor& src) const override;
    void copyToHost(const Tensor& src, Tensor& dst) const override;
    void copyData(const float* src, float* dst, size_t count) const override;

    // GPT2 specific
    Tensor gelu(const Tensor& a) const override;
    Tensor layerNorm(const Tensor& a, const Tensor& weight, const Tensor& bias, float eps) const override;
    Tensor softmax(const Tensor& a) const override;
    Tensor matmul(const Tensor& a, const Tensor& b) const override;
    Tensor bmm(const Tensor& a, const Tensor& b) const override;
    Tensor embedding(const Tensor& x, const Tensor& table) const override;
    void mask(Tensor& x) const override;
    size_t argmax(const Tensor& logits) const override;
};

// Binary ops (broadcast)
Tensor CUDABackend::add(const Tensor& a, const Tensor& b) const {
    return cuda::add(a, b);
}

Tensor CUDABackend::add(const Tensor& a, float b) const {
    return cuda::add(a, b);
}

Tensor CUDABackend::add(float a, const Tensor& b) const {
    return cuda::add(a, b);
}

Tensor CUDABackend::sub(const Tensor& a, const Tensor& b) const {
    return cuda::sub(a, b);
}

Tensor CUDABackend::sub(const Tensor& a, float b) const {
    return cuda::sub(a, b);
}

Tensor CUDABackend::sub(float a, const Tensor& b) const {
    return cuda::sub(a, b);
}

Tensor CUDABackend::mul(const Tensor& a, const Tensor& b) const {
    return cuda::mul(a, b);
}

Tensor CUDABackend::mul(const Tensor& a, float b) const {
    return cuda::mul(a, b);
}

Tensor CUDABackend::mul(float a, const Tensor& b) const {
    return cuda::mul(a, b);
}

Tensor CUDABackend::div(const Tensor& a, const Tensor& b) const {
    return cuda::div(a, b);
}

Tensor CUDABackend::div(const Tensor& a, float b) const {
    return cuda::div(a, b);
}

Tensor CUDABackend::div(float a, const Tensor& b) const {
    return cuda::div(a, b);
}

// Tensor ops
Tensor CUDABackend::contiguous(const Tensor& a) const {
    return cuda::contiguous(a);
}

void CUDABackend::fill(float* data, size_t count, float value) const {
    cuda::fill(data, count, value);
}

void CUDABackend::copyFromHost(Tensor& dst, const Tensor& src) const {
    cudaError_t err = cudaMemcpy(dst.dataPtr(), src.dataPtr(), Tensor::numel(src.shape()) * sizeof(float), cudaMemcpyHostToDevice);
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
}

void CUDABackend::copyToHost(const Tensor& src, Tensor& dst) const {
    cudaError_t err = cudaMemcpy(dst.dataPtr(), src.dataPtr(), Tensor::numel(src.shape()) * sizeof(float), cudaMemcpyDeviceToHost);
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
}

void CUDABackend::copyData(const float* src, float* dst, size_t count) const {
    cudaError_t err = cudaMemcpy(dst, src, count * sizeof(float), cudaMemcpyDeviceToDevice);
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
}

// GPT2 specific
Tensor CUDABackend::gelu(const Tensor& a) const {
    return cuda::gelu(a);
}

Tensor CUDABackend::layerNorm(const Tensor& a, const Tensor& weight, const Tensor& bias, float eps) const {
    return cuda::layerNorm(a, weight, bias, eps);
}

Tensor CUDABackend::softmax(const Tensor& a) const {
    return cuda::softmax(a);
}

Tensor CUDABackend::matmul(const Tensor& a, const Tensor& b) const {
    return cuda::matmul(a, b);
}

Tensor CUDABackend::bmm(const Tensor& a, const Tensor& b) const {
    return cuda::bmm(a, b);
}

Tensor CUDABackend::embedding(const Tensor& x, const Tensor& table) const {
    return cuda::embedding(x, table);
}

void CUDABackend::mask(Tensor& x) const {
    cuda::mask(x);
}

size_t CUDABackend::argmax(const Tensor& logits) const {
    return cuda::argmax(logits);
}

} // namespace anon

namespace backend {

Backend& cuda() {
    static Backend* backend = new CUDABackend();
    return *backend;
}

} // namespace backend
} // namespace hermes
