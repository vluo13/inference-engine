#include "internal/CPUBackend.h"

#include "hermes/Tensor.h"
#include "internal/Backend.h"
#include "internal/cpu_binary_ops.h"
#include "internal/cpu_kernels.h"
#include "internal/utils.h"

namespace hermes {

// Binary ops (broadcast)
Tensor CPUBackend::add(const Tensor& a, const Tensor& b) const {
    return cpu::add(a, b);
}

Tensor CPUBackend::add(const Tensor& a, float b) const {
    return cpu::add(a, b);
}

Tensor CPUBackend::add(float a, const Tensor& b) const {
    return cpu::add(a, b);
}

Tensor CPUBackend::sub(const Tensor& a, const Tensor& b) const {
    return cpu::sub(a, b);
}

Tensor CPUBackend::sub(const Tensor& a, float b) const {
    return cpu::sub(a, b);
}

Tensor CPUBackend::sub(float a, const Tensor& b) const {
    return cpu::sub(a, b);
}

Tensor CPUBackend::mul(const Tensor& a, const Tensor& b) const {
    return cpu::mul(a, b);
}

Tensor CPUBackend::mul(const Tensor& a, float b) const {
    return cpu::mul(a, b);
}

Tensor CPUBackend::mul(float a, const Tensor& b) const {
    return cpu::mul(a, b);
}

Tensor CPUBackend::div(const Tensor& a, const Tensor& b) const {
    return cpu::div(a, b);
}

Tensor CPUBackend::div(const Tensor& a, float b) const {
    return cpu::div(a, b);
}

Tensor CPUBackend::div(float a, const Tensor& b) const {
    return cpu::div(a, b);
}

// GPT2 specific
Tensor CPUBackend::gelu(const Tensor& a) const {
    return cpu::gelu(a);
}

Tensor CPUBackend::layerNorm(const Tensor& a, const Tensor& weight, const Tensor& bias, float eps) const {
    return cpu::layerNorm(a, weight, bias, eps);
}

Tensor CPUBackend::softmax(const Tensor& a) const {
    return cpu::softmax(a);
}

Tensor CPUBackend::matmul(const Tensor& a, const Tensor& b) const {
    return cpu::matmul(a, b);
}

Tensor CPUBackend::bmm(const Tensor& a, const Tensor& b) const {
    return cpu::bmm(a, b);
}

namespace backend {

Backend& cpu() {
    static Backend* backend = new CPUBackend();
    return *backend;
}

} // namespace backend
} // namespace hermes