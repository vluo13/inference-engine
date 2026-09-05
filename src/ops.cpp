#include "hermes/ops.h"

#include <iostream>

#include "hermes/Tensor.h"
#include "internal/utils.h"
#include "internal/Backend.h"

namespace hermes {

Tensor add(const Tensor& a, const Tensor& b) {
    checkSameDevice(a, b, "add");
    return backend::get(a.device()).add(a, b);
}

Tensor add(const Tensor& a, float b) {
    return backend::get(a.device()).add(a, b);
}

Tensor add(float a, const Tensor& b) {
    return backend::get(b.device()).add(a, b);
}

Tensor sub(const Tensor& a, const Tensor& b) {
    checkSameDevice(a, b, "sub");
    return backend::get(a.device()).sub(a, b);
}

Tensor sub(const Tensor& a, float b) {
    return backend::get(a.device()).sub(a, b);
}

Tensor sub(float a, const Tensor& b) {
    return backend::get(b.device()).sub(a, b);
}

Tensor mul(const Tensor& a, const Tensor& b) {
    checkSameDevice(a, b, "mul");
    return backend::get(a.device()).mul(a, b);
}

Tensor mul(const Tensor& a, float b) {
    return backend::get(a.device()).mul(a, b);
}

Tensor mul(float a, const Tensor& b) {
    return backend::get(b.device()).mul(a, b);
}

Tensor div(const Tensor& a, const Tensor& b) {
    checkSameDevice(a, b, "div");
    return backend::get(a.device()).div(a, b);
}

Tensor div(const Tensor& a, float b) {
    return backend::get(a.device()).div(a, b);
}

Tensor div(float a, const Tensor& b) {
    return backend::get(b.device()).div(a, b);
}

Tensor gelu(const Tensor& a) {
    return backend::get(a.device()).gelu(a);
}

Tensor layerNorm(const Tensor& a, const Tensor& weight, const Tensor& bias, float eps) {
    return backend::get(a.device()).layerNorm(a, weight, bias, eps);
}

Tensor softmax(const Tensor& a) {
    return backend::get(a.device()).softmax(a);
}

Tensor matmul(const Tensor& a, const Tensor& b) {
    checkSameDevice(a, b, "matmul");
    return backend::get(a.device()).matmul(a, b);
}

Tensor bmm(const Tensor& a, const Tensor& b) {
    checkSameDevice(a, b, "matmul");
    return backend::get(a.device()).bmm(a, b);
}

size_t argmax(Tensor logits, size_t vocab_size) {
    return backend::get(logits.device()).argmax(logits, vocab_size);
}

Tensor copy(const Tensor& src, DeviceType to) {
    DeviceType from = src.device();

    if (from == to) { // same device: shares storage
        return src;
    }
    if (from != DeviceType::CPU && to != DeviceType::CPU) { // device -> host -> device
        return copy(copy(src, DeviceType::CPU), to);
    }

    Tensor in = src.contiguous(); // dst is not aware of transpose
    Tensor dst(in.shape(), to);

    if (from == DeviceType::CPU) { // host -> device
        backend::get(to).copyFromHost(dst, in);
    }
    else { // device -> host
        backend::get(from).copyToHost(in, dst);
    }
    return dst;
}


}