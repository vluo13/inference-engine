#ifndef HERMES_BACKEND_H
#define HERMES_BACKEND_H

#include "hermes/Tensor.h"

namespace hermes {

class Backend {
public:
    // Binary ops (broadcast)
    virtual Tensor add(const Tensor& a, const Tensor& b) const = 0;
    virtual Tensor add(const Tensor& a, float b) const = 0;
    virtual Tensor add(float a, const Tensor& b) const = 0;
    virtual Tensor sub(const Tensor& a, const Tensor& b) const = 0;
    virtual Tensor sub(const Tensor& a, float b) const = 0;
    virtual Tensor sub(float a, const Tensor& b) const = 0;
    virtual Tensor mul(const Tensor& a, const Tensor& b) const = 0;
    virtual Tensor mul(const Tensor& a, float b) const = 0;
    virtual Tensor mul(float a, const Tensor& b) const = 0;
    virtual Tensor div(const Tensor& a, const Tensor& b) const = 0;
    virtual Tensor div(const Tensor& a, float b) const = 0;
    virtual Tensor div(float a, const Tensor& b) const = 0;

    // Tensor ops
    virtual Tensor contiguous(const Tensor& a) const;
    virtual void fill(float* data, size_t count, float value) const;

    // Raw transfers: both tensors must be contiguous and have the same numel.
    // Defaults use memcpy, so backends with memory the CPU can't address must override.
    virtual void copyFromHost(Tensor& dst, const Tensor& src) const;
    virtual void copyToHost(const Tensor& src, Tensor& dst) const;

    // Copies `count` floats between two buffers on this backend's device (e.g. KV cache appends)
    virtual void copyData(const float* src, float* dst, size_t count) const;

    // GPT2 specific
    virtual Tensor gelu(const Tensor& a) const = 0;
    virtual Tensor layerNorm(const Tensor& a, const Tensor& weight, const Tensor& bias, float eps) const = 0;
    virtual Tensor softmax(const Tensor& a) const = 0;
    virtual Tensor matmul(const Tensor& a, const Tensor& b) const = 0;
    virtual Tensor bmm(const Tensor& a, const Tensor& b) const = 0;
    virtual Tensor embedding(const Tensor& x, const Tensor& table) const;
    virtual void mask(Tensor& x) const;
    virtual size_t argmax(const Tensor& logits, size_t vocab_size) const;
    
    virtual void sync() const {}
    virtual ~Backend() = default;
};

namespace backend {

Backend& cpu();
Backend& metal();
Backend& get(DeviceType device);

} // namespace backend
} // namespace hermes

#endif