#include "Backend.h"

#include <stdexcept>
#include <algorithm>
#include <cstring>
#include <limits>

#include "hermes/DeviceType.h"
#include "internal/utils.h"

namespace hermes {

// Tensor ops
Tensor Backend::contiguous(const Tensor& a) const {
    if (a.isContiguous()) {
        return a;
    }
    Tensor result {a.shape(), a.device()};

    size_t ndim = a.shape().size();
    size_t count = Tensor::numel(a.shape());
    std::vector<size_t> indices(ndim);
    for (size_t i = 0; i < count; ++i) {
        result.dataPtr()[i] = a.at(indices);
        if (i + 1 == count) break; // guard against underflow on final interation

        incrementOdometer(indices, a.shape(), ndim);
    }

    return result;
}

void Backend::fill(float* data, size_t count, float value) const {
    std::fill_n(data, count, value);
}

void Backend::copyFromHost(Tensor& dst, const Tensor& src) const {
    std::memcpy(dst.dataPtr(), src.dataPtr(), Tensor::numel(src.shape()) * sizeof(float));
}

void Backend::copyData(const float* src, float* dst, size_t count) const {
    std::copy(src, src + count, dst);
}

void Backend::copyToHost(const Tensor& src, Tensor& dst) const {
    std::memcpy(dst.dataPtr(), src.dataPtr(), Tensor::numel(src.shape()) * sizeof(float));
}

/**
 * Assumes x is (T,)
 * table is (vocab_size, n_embed)
 */
Tensor Backend::embedding(const Tensor& x, const Tensor& table) const { 
    size_t tokens = x.shape()[0];
    size_t vocab_size = table.shape()[0];
    size_t n_embed = table.shape()[1];
    Tensor out {std::vector<size_t>{tokens, n_embed}, table.device()};
    for (size_t i = 0; i < tokens; ++i) {
        if (x.dataPtr()[i] >= vocab_size) {
            throw std::runtime_error("Token id is invalid: " + std::to_string(x.dataPtr()[i]));
        }
        memcpy(out.dataPtr() + (i * n_embed), table.dataPtr() + (static_cast<size_t>(x.dataPtr()[i]) * n_embed), sizeof(float) * n_embed);
    }
    return out;
}

// Causal mask for attention scores of shape (n_heads, T, T)
void Backend::mask(Tensor& qkt) const {
    size_t heads_ = qkt.shape()[0];
    size_t tokens = qkt.shape()[1];
    size_t head_stride = Tensor::numel(qkt.shape()) / heads_;
    for (size_t i = 0; i < heads_; ++i) {
        float* scores = qkt.dataPtr() + (i * head_stride);
        for (size_t row = 0; row < tokens; ++row) {
            for (size_t col = 0; col < tokens; ++col) {
                if (col > row) {
                    scores[row*tokens + col] = -std::numeric_limits<float>::infinity();
                }
            }
        }
    }
}

// Index of the largest element in the whole tensor, assumes logits is contiguous
size_t Backend::argmax(const Tensor& logits) const {
    size_t count = Tensor::numel(logits.shape());
    size_t maxIdx = 0;
    float maxLogit = logits.dataPtr()[0];
    for (size_t i = 1; i < count; ++i) {
        if (logits.dataPtr()[i] > maxLogit) {
            maxIdx = i;
            maxLogit = logits.dataPtr()[i];
        }
    }
    return maxIdx;
}

namespace backend {

Backend& get(DeviceType device) {
    if (device == DeviceType::CPU) {
        return cpu();
    }
#ifdef __APPLE__
    else if (device == DeviceType::METAL) {
        return metal();
    }
#endif
#ifdef ENABLE_CUDA
    else if (device == DeviceType::CUDA) {
        return cuda();
    }
#endif
    else {
        throw std::runtime_error("Unsupported device");
    }
}

} // namespace alloc
} // namespace hermes