#include "internal/CPUBackend.h"

#include "internal/cpu_binary_ops.h"
#include "internal/cpu_kernels.h"

namespace hermes {

// Binary ops (broadcast)
Tensor CPUBackend::add(const Tensor& a, const Tensor& b) {
    return cpu::add(a, b);
}

Tensor CPUBackend::add(const Tensor& a, float b) {
    return cpu::add(a, b);
}

Tensor CPUBackend::add(float a, const Tensor& b) {
    return cpu::add(a, b);
}

Tensor CPUBackend::sub(const Tensor& a, const Tensor& b) {
    return cpu::sub(a, b);
}

Tensor CPUBackend::sub(const Tensor& a, float b) {
    return cpu::sub(a, b);
}

Tensor CPUBackend::sub(float a, const Tensor& b) {
    return cpu::sub(a, b);
}

Tensor CPUBackend::mul(const Tensor& a, const Tensor& b) {
    return cpu::mul(a, b);
}

Tensor CPUBackend::mul(const Tensor& a, float b) {
    return cpu::mul(a, b);
}

Tensor CPUBackend::mul(float a, const Tensor& b) {
    return cpu::mul(a, b);
}

Tensor CPUBackend::div(const Tensor& a, const Tensor& b) {
    return cpu::div(a, b);
}

Tensor CPUBackend::div(const Tensor& a, float b) {
    return cpu::div(a, b);
}

Tensor CPUBackend::div(float a, const Tensor& b) {
    return cpu::div(a, b);
}

// GPT2 specific
Tensor CPUBackend::gelu(const Tensor& a) {
    return cpu::gelu(a);
}

Tensor CPUBackend::layerNorm(const Tensor& a, const Tensor& weight, const Tensor& bias, float eps) {
    return cpu::layerNorm(a, weight, bias, eps);
}

Tensor CPUBackend::softmax(const Tensor& a) {
    return cpu::softmax(a);
}

Tensor CPUBackend::matmul(const Tensor& a, const Tensor& b) {
    return cpu::matmul(a, b);
}

Tensor CPUBackend::bmm(const Tensor& a, const Tensor& b) {
    return cpu::bmm(a, b);
}

namespace backend {

Backend& cpu() {
    static Backend* backend = new CPUBackend();
    return *backend;
}

} // namespace backend
} // namespace hermes