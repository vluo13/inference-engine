#ifndef HERMES_METAL_KERNELS_H
#define HERMES_METAL_KERNELS_H

#include "hermes/Tensor.h"

namespace hermes {

namespace metal {

Tensor softmax(const Tensor& a);
Tensor matmul(const Tensor& a, const Tensor& b);
Tensor bmm(const Tensor& a, const Tensor& b);

} // namespace metal
} // namespace hermes

#endif