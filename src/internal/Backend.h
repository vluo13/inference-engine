#ifndef HERMES_BACKEND_H
#define HERMES_BACKEND_H

#include "hermes/Tensor.h"

namespace hermes {

class Backend {
public:
    // Binary ops (broadcast)
    virtual Tensor add(const Tensor& a, const Tensor& b) = 0;
    virtual Tensor add(const Tensor& a, float b) = 0;
    virtual Tensor add(float a, const Tensor& b) = 0;
    virtual Tensor sub(const Tensor& a, const Tensor& b) = 0;
    virtual Tensor sub(const Tensor& a, float b) = 0;
    virtual Tensor sub(float a, const Tensor& b) = 0;
    virtual Tensor mul(const Tensor& a, const Tensor& b) = 0;
    virtual Tensor mul(const Tensor& a, float b) = 0;
    virtual Tensor mul(float a, const Tensor& b) = 0;
    virtual Tensor div(const Tensor& a, const Tensor& b) = 0;
    virtual Tensor div(const Tensor& a, float b) = 0;
    virtual Tensor div(float a, const Tensor& b) = 0;

    // GPT2 specific
    virtual Tensor gelu(const Tensor& a) = 0;
    virtual Tensor layerNorm(const Tensor& a, const Tensor& weight, const Tensor& bias, float eps) = 0;
    virtual Tensor softmax(const Tensor& a) = 0;
    virtual Tensor matmul(const Tensor& a, const Tensor& b) = 0;
    virtual Tensor bmm(const Tensor& a, const Tensor& b) = 0;
    
    virtual void sync() {}
    virtual ~Backend() = default;
};

namespace backend {

Backend& cpu();
Backend& metal();
Backend& get(DeviceType device);

} // namespace backend
} // namespace hermes

#endif