#ifndef HERMES_CPU_BACKEND_H
#define HERMES_CPU_BACKEND_H

#include "internal/Backend.h"
#include "hermes/Tensor.h"

namespace hermes {

class CPUBackend : public Backend{
public:
    // Binary ops (broadcast)
    Tensor add(const Tensor& a, const Tensor& b) override;
    Tensor add(const Tensor& a, float b) override;
    Tensor add(float a, const Tensor& b) override;
    Tensor sub(const Tensor& a, const Tensor& b) override;
    Tensor sub(const Tensor& a, float b) override;
    Tensor sub(float a, const Tensor& b) override;
    Tensor mul(const Tensor& a, const Tensor& b) override;
    Tensor mul(const Tensor& a, float b) override;
    Tensor mul(float a, const Tensor& b) override;
    Tensor div(const Tensor& a, const Tensor& b) override;
    Tensor div(const Tensor& a, float b) override;
    Tensor div(float a, const Tensor& b) override;

    // GPT2 specific
    Tensor gelu(const Tensor& a) override;
    Tensor layerNorm(const Tensor& a, const Tensor& weight, const Tensor& bias, float eps) override; 
    Tensor softmax(const Tensor& a) override;
    Tensor matmul(const Tensor& a, const Tensor& b) override;
    Tensor bmm(const Tensor& a, const Tensor& b) override;
};  

} // namespace hermes

#endif