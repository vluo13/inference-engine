#include <memory>
#include <stdexcept>
#include <vector>
#include <cstdio>

#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include "internal/Backend.h"
#include "hermes/Tensor.h"
#include "internal/cpu_kernels.h"
#include "internal/cpu_binary_ops.h"
#include "internal/Storage.h"

namespace hermes {

namespace {

/**
 * Lot of improvements can be made here, e.g. reducing waits
 */
class MetalBackend : public Backend {
public:
    MetalBackend();
    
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
private:
    id<MTLDevice> device_;
    id<MTLCommandQueue> queue_;
    MPSMatrixSoftMax* softmax_;
};

// Wraps a contiguous tensor of rank >= 2 as a batch of row-major matrices.
// Leading dimensions are flattened into the batch; 2D tensors are a batch of 1.
MPSMatrix* wrap(const Tensor& t) {
    const auto& shape = t.shape();
    size_t n = shape.size();
    NSUInteger rows = shape[n - 2];
    NSUInteger cols = shape[n - 1];
    NSUInteger matrices = Tensor::numel(shape) / (rows * cols);

    MPSMatrixDescriptor* desc =
        [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                              columns:cols
                                             matrices:matrices
                                             rowBytes:cols * sizeof(float)
                                          matrixBytes:rows * cols * sizeof(float)
                                             dataType:MPSDataTypeFloat32];

    id<MTLBuffer> buf = (__bridge id<MTLBuffer>)t.storage().ctx;
    return [[MPSMatrix alloc] initWithBuffer:buf
                                      offset:t.offset() * sizeof(float)
                                  descriptor:desc];
}

} // anonymous namespace

MetalBackend::MetalBackend() 
: device_{MTLCreateSystemDefaultDevice()}
, queue_{[device_ newCommandQueue]} 
, softmax_{[[MPSMatrixSoftMax alloc] initWithDevice:device_]} {}

Tensor MetalBackend::add(const Tensor& a, const Tensor& b) const {
    return cpu::add(a, b);
}

Tensor MetalBackend::add(const Tensor& a, float b) const {
    return cpu::add(a, b);
}

Tensor MetalBackend::add(float a, const Tensor& b) const {
    return cpu::add(a, b);
}

Tensor MetalBackend::sub(const Tensor& a, const Tensor& b) const {
    return cpu::sub(a, b);
}

Tensor MetalBackend::sub(const Tensor& a, float b) const {
    return cpu::sub(a, b);
}

Tensor MetalBackend::sub(float a, const Tensor& b) const {
    return cpu::sub(a, b);
}

Tensor MetalBackend::mul(const Tensor& a, const Tensor& b) const {
    return cpu::mul(a, b);
}

Tensor MetalBackend::mul(const Tensor& a, float b) const {
    return cpu::mul(a, b);
}

Tensor MetalBackend::mul(float a, const Tensor& b) const {
    return cpu::mul(a, b);
}

Tensor MetalBackend::div(const Tensor& a, const Tensor& b) const {
    return cpu::div(a, b);
}

Tensor MetalBackend::div(const Tensor& a, float b) const {
    return cpu::div(a, b);
}

Tensor MetalBackend::div(float a, const Tensor& b) const {
    return cpu::div(a, b);
}

// GPT2 specific
Tensor MetalBackend::gelu(const Tensor& a) const {
    return cpu::gelu(a);
}

Tensor MetalBackend::layerNorm(const Tensor& a, const Tensor& weight, const Tensor& bias, float eps) const {
    return cpu::layerNorm(a, weight, bias, eps);
}

Tensor MetalBackend::softmax(const Tensor& a) const {
    if (!a.isContiguous()) {
        return softmax(a.contiguous());
    }

    NSUInteger cols = a.shape().back();
    NSUInteger rows = Tensor::numel(a.shape()) / cols;
    Tensor out {a.shape(), a.device()};

    @autoreleasepool {
        MPSMatrixDescriptor* desc =
            [MPSMatrixDescriptor matrixDescriptorWithRows:rows
                                                  columns:cols
                                                 rowBytes:cols * sizeof(float)
                                                 dataType:MPSDataTypeFloat32];

        id<MTLBuffer> bufIn = (__bridge id<MTLBuffer>)a.storage().ctx;
        id<MTLBuffer> bufOut = (__bridge id<MTLBuffer>)out.storage().ctx;

        MPSMatrix* in = [[MPSMatrix alloc] initWithBuffer:bufIn
                                                   offset:a.offset() * sizeof(float)
                                               descriptor:desc];
        MPSMatrix* res = [[MPSMatrix alloc] initWithBuffer:bufOut
                                                    offset:out.offset() * sizeof(float)
                                                descriptor:desc];

        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
        [softmax_ encodeToCommandBuffer:cmd inputMatrix:in resultMatrix:res];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    return out;
}

Tensor MetalBackend::matmul(const Tensor& a, const Tensor& b) const {
    if (a.shape().size() != 2 || b.shape().size() != 2 || a.shape()[1] != b.shape()[0]) {
        throw std::runtime_error("matmul: incompatible shapes");
    }

    Tensor ac = a.contiguous();
    Tensor bc = b.contiguous();

    NSUInteger M = ac.shape()[0];
    NSUInteger K = ac.shape()[1];
    NSUInteger N = bc.shape()[1];
    Tensor out {std::vector<size_t>{M, N}, a.device()};

    @autoreleasepool {
        MPSMatrix* A = wrap(ac);
        MPSMatrix* B = wrap(bc);
        MPSMatrix* C = wrap(out);

        MPSMatrixMultiplication* mm =
            [[MPSMatrixMultiplication alloc] initWithDevice:device_
                                              transposeLeft:NO
                                             transposeRight:NO
                                                 resultRows:M
                                              resultColumns:N
                                            interiorColumns:K
                                                      alpha:1.0
                                                       beta:0.0];

        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
        [mm encodeToCommandBuffer:cmd leftMatrix:A rightMatrix:B resultMatrix:C];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    return out;
}

Tensor MetalBackend::bmm(const Tensor& a, const Tensor& b) const {
    const auto& as = a.shape();
    const auto& bs = b.shape();
    size_t n = as.size();
    if (n < 2 || n != bs.size() || as[n - 1] != bs[n - 2]) {
        throw std::runtime_error("bmm: incompatible shapes");
    }
    for (size_t i = 0; i + 2 < n; ++i) {
        if (as[i] != bs[i]) {
            throw std::runtime_error("bmm: leading dimensions differ");
        }
    }

    Tensor ac = a.contiguous();
    Tensor bc = b.contiguous();

    NSUInteger M = as[n - 2];
    NSUInteger K = as[n - 1];
    NSUInteger N = bs[n - 1];
    std::vector<size_t> outShape = as;
    outShape.back() = N;
    Tensor out {outShape, a.device()};
    NSUInteger batch = Tensor::numel(outShape) / (M * N);

    @autoreleasepool {
        MPSMatrix* A = wrap(ac);
        MPSMatrix* B = wrap(bc);
        MPSMatrix* C = wrap(out);

        MPSMatrixMultiplication* mm =
            [[MPSMatrixMultiplication alloc] initWithDevice:device_
                                              transposeLeft:NO
                                             transposeRight:NO
                                                 resultRows:M
                                              resultColumns:N
                                            interiorColumns:K
                                                      alpha:1.0
                                                       beta:0.0];
        mm.batchStart = 0;
        mm.batchSize = batch;

        id<MTLCommandBuffer> cmd = [queue_ commandBuffer];
        [mm encodeToCommandBuffer:cmd leftMatrix:A rightMatrix:B resultMatrix:C];
        [cmd commit];
        [cmd waitUntilCompleted];
    }

    return out;
}

namespace backend {

Backend& metal() {
    static Backend* backend = new MetalBackend();
    return *backend;
}

} // namespace metal
} // namespace hermes