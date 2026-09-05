#ifndef HERMES_CPU_BACKEND_H
#define HERMES_CPU_BACKEND_H

#include "internal/Backend.h"
#include "hermes/Tensor.h"

namespace hermes {

class CPUBackend : public Backend{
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

    // GPT2 specific
    Tensor gelu(const Tensor& a) const override;
    Tensor layerNorm(const Tensor& a, const Tensor& weight, const Tensor& bias, float eps) const override; 
    Tensor softmax(const Tensor& a) const override;
    Tensor matmul(const Tensor& a, const Tensor& b) const override;
    Tensor bmm(const Tensor& a, const Tensor& b) const override;
};  

} // namespace hermes

#endif