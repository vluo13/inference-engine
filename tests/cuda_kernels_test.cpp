#include <algorithm>
#include <cmath>
#include <numbers>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include "hermes/Tensor.h"
#include "internal/cuda_kernels.h"

// Only built with ENABLE_CUDA.
// Calls the cuda:: functions directly and does its own copies, so kernels can be tested before CUDABackend uses them.

namespace {

void checkCuda(cudaError_t err) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("CUDA error: ") + cudaGetErrorString(err));
    }
}

// Expects a contiguous tensor, make views (transpose, slice) after copying
hermes::Tensor toDevice(const hermes::Tensor& t) {
    hermes::Tensor out(t.shape(), hermes::DeviceType::CUDA);
    checkCuda(cudaMemcpy(out.dataPtr(), t.dataPtr(), hermes::Tensor::numel(t.shape()) * sizeof(float), cudaMemcpyHostToDevice));
    return out;
}

// Also reports errors from the kernel launch, since launches themselves don't return one
hermes::Tensor toHost(const hermes::Tensor& t) {
    checkCuda(cudaGetLastError());   // the launch was rejected
    checkCuda(cudaDeviceSynchronize()); // the kernel failed while running
    hermes::Tensor out(t.shape());
    checkCuda(cudaMemcpy(out.dataPtr(), t.dataPtr(), hermes::Tensor::numel(t.shape()) * sizeof(float), cudaMemcpyDeviceToHost));
    return out;
}

hermes::Tensor randomTensor(const std::vector<size_t>& shape, unsigned seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-100.0f, 100.0f);
    hermes::Tensor t(shape);
    size_t count = hermes::Tensor::numel(shape);
    for (size_t i = 0; i < count; ++i) {
        t.dataPtr()[i] = dist(rng);
    }
    return t;
}

// Reads t at an index into the broadcast output, without using the library's broadcast strides
float broadcastAt(const hermes::Tensor& t, const std::vector<size_t>& outIndex) {
    size_t ndim = t.shape().size();
    size_t pad = outIndex.size() - ndim;
    std::vector<size_t> index(ndim);
    for (size_t k = 0; k < ndim; ++k) {
        index[k] = t.shape()[k] == 1 ? 0 : outIndex[k + pad];
    }
    return t.at(index);
}

/**
 * Checks every element of out (on the CPU) against expectedAt(index).
 * relTol 0 means exact: a single float add, sub or mul is correctly rounded on both the CPU and the GPU.
 */
void expectElements(const hermes::Tensor& out, const std::vector<size_t>& outShape, float relTol, const auto& expectedAt, float absTol = 0.0f) {
    ASSERT_EQ(out.shape(), outShape);
    size_t count = hermes::Tensor::numel(outShape);
    std::vector<size_t> index(outShape.size());
    for (size_t i = 0; i < count; ++i) {
        size_t rem = i;
        for (size_t k = outShape.size(); k-- > 0;) {
            index[k] = rem % outShape[k];
            rem /= outShape[k];
        }
        float expected = expectedAt(index);
        float actual = out.at(index);
        // written as <= so that a NaN fails, == is for infinities since inf - inf is NaN
        ASSERT_TRUE(expected == actual || (std::isfinite(expected) && std::abs(expected - actual) <= absTol + relTol * std::abs(expected)))
            << "first mismatch at flat index " << i << ": expected " << expected << ", got " << actual; // stop here, don't print every element
    }
}

void expectSum(const hermes::Tensor& a, const hermes::Tensor& b, const hermes::Tensor& out, const std::vector<size_t>& outShape) {
    expectElements(out, outShape, 0.0f, [&](const std::vector<size_t>& index) {
        return broadcastAt(a, index) + broadcastAt(b, index);
    });
}

void checkAdd(const std::vector<size_t>& ashape, const std::vector<size_t>& bshape, const std::vector<size_t>& outShape) {
    SCOPED_TRACE(testing::Message() << "a " << testing::PrintToString(ashape) << " b " << testing::PrintToString(bshape));
    hermes::Tensor a = randomTensor(ashape, 1);
    hermes::Tensor b = randomTensor(bshape, 2);

    hermes::Tensor out = hermes::cuda::add(toDevice(a), toDevice(b));
    EXPECT_EQ(out.device(), hermes::DeviceType::CUDA);
    expectSum(a, b, toHost(out), outShape);
}

/**
 * Tensor-tensor check for the other ops, CUDAAdd covers the broadcasting and view cases in more depth.
 * cudaOp is the function under test, op is the same thing on two floats.
 */
void checkBinary(const auto& cudaOp, const auto& op, float relTol = 0.0f) {
    auto check = [&](const hermes::Tensor& a, const hermes::Tensor& b, const hermes::Tensor& out, const std::vector<size_t>& outShape) {
        SCOPED_TRACE(testing::Message() << "a " << testing::PrintToString(a.shape()) << " b " << testing::PrintToString(b.shape()));
        EXPECT_EQ(out.device(), hermes::DeviceType::CUDA);
        expectElements(toHost(out), outShape, relTol, [&](const std::vector<size_t>& index) {
            return op(broadcastAt(a, index), broadcastAt(b, index));
        });
    };

    hermes::Tensor a = randomTensor({37, 53}, 1);
    hermes::Tensor b = randomTensor({37, 53}, 2);
    hermes::Tensor row = randomTensor({53}, 3);
    hermes::Tensor square = randomTensor({53, 37}, 4);

    check(a, b, cudaOp(toDevice(a), toDevice(b)), {37, 53});
    // broadcast each side, to catch swapped operands
    check(a, row, cudaOp(toDevice(a), toDevice(row)), {37, 53});
    check(row, a, cudaOp(toDevice(row), toDevice(a)), {37, 53});
    check(square.transpose(0, 1), b, cudaOp(toDevice(square).transpose(0, 1), toDevice(b)), {37, 53});
}

// Checks tensor-scalar and scalar-tensor, on a plain and a transposed tensor
void checkScalar(const auto& cudaOp, const auto& op, float relTol = 0.0f) {
    constexpr float scalar = 2.7f;
    hermes::Tensor a = randomTensor({37, 53}, 1);
    hermes::Tensor da = toDevice(a);

    auto check = [&](const hermes::Tensor& t, const hermes::Tensor& dt) {
        SCOPED_TRACE(testing::Message() << "tensor " << testing::PrintToString(t.shape()));
        {
            SCOPED_TRACE("tensor op scalar");
            expectElements(toHost(cudaOp(dt, scalar)), t.shape(), relTol, [&](const std::vector<size_t>& index) {
                return op(t.at(index), scalar);
            });
        }
        {
            SCOPED_TRACE("scalar op tensor");
            expectElements(toHost(cudaOp(scalar, dt)), t.shape(), relTol, [&](const std::vector<size_t>& index) {
                return op(scalar, t.at(index));
            });
        }
    };

    check(a, da);
    check(a.transpose(0, 1), da.transpose(0, 1));
}

// view and deviceView are the same view of the same data, on the CPU and the GPU
void checkContiguous(const hermes::Tensor& view, const hermes::Tensor& deviceView) {
    SCOPED_TRACE(testing::Message() << "shape " << testing::PrintToString(view.shape()) << " strides " << testing::PrintToString(view.strides()));
    hermes::Tensor out = hermes::cuda::contiguous(deviceView);
    EXPECT_EQ(out.device(), hermes::DeviceType::CUDA);
    ASSERT_TRUE(out.isContiguous()); // toHost copies raw memory, so it needs this
    expectElements(toHost(out), view.shape(), 0.0f, [&](const std::vector<size_t>& index) {
        return view.at(index);
    });
}

// Division may be off by a rounding step depending on compiler flags
constexpr float kDivTol = 1e-6f;

} // namespace anon

// Sizes around the block size, to catch rounding mistakes in the block count and a missing bounds check
TEST(CUDAAdd, SameShape) {
    for (size_t n : std::vector<size_t>{1, 31, 127, 128, 129, 255, 256, 257, 100003}) {
        checkAdd({n}, {n}, {n});
    }
    checkAdd({64, 33}, {64, 33}, {64, 33});
    checkAdd({3, 5, 7, 11}, {3, 5, 7, 11}, {3, 5, 7, 11});
}

TEST(CUDAAdd, Broadcast) {
    checkAdd({1, 3}, {4, 3}, {4, 3});               // a stretched
    checkAdd({4, 3}, {1, 3}, {4, 3});               // b stretched
    checkAdd({4, 1}, {4, 3}, {4, 3});               // last dim stretched
    checkAdd({3, 1}, {1, 4}, {3, 4});               // both stretched
    checkAdd({1}, {17, 9}, {17, 9});                // single element
    checkAdd({64}, {10, 64}, {10, 64});             // different ranks
    checkAdd({10, 64}, {64}, {10, 64});
    checkAdd({5, 1, 7}, {6, 1}, {5, 6, 7});         // different ranks, both stretched
    checkAdd({2, 1, 4, 1}, {3, 1, 5}, {2, 3, 4, 5});
}

// Views share storage with strides or an offset that differ from a fresh tensor of the same shape
TEST(CUDAAdd, Transposed) {
    hermes::Tensor a = randomTensor({19, 23}, 1);
    hermes::Tensor b = randomTensor({23, 19}, 2);
    hermes::Tensor out = hermes::cuda::add(toDevice(a).transpose(0, 1), toDevice(b));
    expectSum(a.transpose(0, 1), b, toHost(out), {23, 19});
}

TEST(CUDAAdd, TransposedAndBroadcast) {
    hermes::Tensor a = randomTensor({1, 23}, 1);
    hermes::Tensor b = randomTensor({19, 23}, 2);
    hermes::Tensor out = hermes::cuda::add(toDevice(a).transpose(0, 1), toDevice(b).transpose(0, 1));
    expectSum(a.transpose(0, 1), b.transpose(0, 1), toHost(out), {23, 19});
}

TEST(CUDAAdd, Sliced) {
    hermes::Tensor a = randomTensor({20, 16}, 1);
    hermes::Tensor b = randomTensor({8, 5}, 2);
    hermes::Tensor out = hermes::cuda::add(toDevice(a).slice(0, 7, 15).slice(1, 3, 8), toDevice(b));
    expectSum(a.slice(0, 7, 15).slice(1, 3, 8), b, toHost(out), {8, 5});
}

TEST(CUDAAdd, IncompatibleShapes) {
    hermes::Tensor a = toDevice(randomTensor({2, 3}, 1));
    hermes::Tensor b = toDevice(randomTensor({2, 4}, 2));
    try {
        hermes::cuda::add(a, b);
        FAIL() << "expected add to throw";
    }
    catch (const std::runtime_error& e) {
        EXPECT_STREQ(e.what(), "Tensors are not compatible for broadcasting");
    }
}

TEST(CUDABinary, Sub) {
    checkBinary([](const auto& x, const auto& y) { return hermes::cuda::sub(x, y); }, [](float x, float y) { return x - y; });
}

TEST(CUDABinary, Mul) {
    checkBinary([](const auto& x, const auto& y) { return hermes::cuda::mul(x, y); }, [](float x, float y) { return x * y; });
}

TEST(CUDABinary, Div) {
    checkBinary([](const auto& x, const auto& y) { return hermes::cuda::div(x, y); }, [](float x, float y) { return x / y; }, kDivTol);
}

TEST(CUDAScalar, Add) {
    checkScalar([](const auto& x, const auto& y) { return hermes::cuda::add(x, y); }, [](float x, float y) { return x + y; });
}

TEST(CUDAScalar, Sub) {
    checkScalar([](const auto& x, const auto& y) { return hermes::cuda::sub(x, y); }, [](float x, float y) { return x - y; });
}

TEST(CUDAScalar, Mul) {
    checkScalar([](const auto& x, const auto& y) { return hermes::cuda::mul(x, y); }, [](float x, float y) { return x * y; });
}

TEST(CUDAScalar, Div) {
    checkScalar([](const auto& x, const auto& y) { return hermes::cuda::div(x, y); }, [](float x, float y) { return x / y; }, kDivTol);
}

// Fills only the first count elements of a larger tensor, to also catch writes past the end
TEST(CUDAFill, FillsExactlyCount) {
    for (size_t count : std::vector<size_t>{0, 1, 127, 128, 129, 1000}) {
        SCOPED_TRACE(testing::Message() << "count " << count);
        hermes::Tensor before = randomTensor({1200}, 1);
        hermes::Tensor t = toDevice(before);
        hermes::cuda::fill(t.dataPtr(), count, 2.5f);
        expectElements(toHost(t), {1200}, 0.0f, [&](const std::vector<size_t>& index) {
            return index[0] < count ? 2.5f : before.at(index);
        });
    }
}

// Goes through CUDABackend::fill
TEST(CUDAFill, ZerosAndOnes) {
    hermes::Tensor zeros = hermes::Tensor::zeros({37, 53}, hermes::DeviceType::CUDA);
    hermes::Tensor ones = hermes::Tensor::ones({37, 53}, hermes::DeviceType::CUDA);
    expectElements(toHost(zeros), {37, 53}, 0.0f, [](const std::vector<size_t>&) { return 0.0f; });
    expectElements(toHost(ones), {37, 53}, 0.0f, [](const std::vector<size_t>&) { return 1.0f; });
}

TEST(CUDAGelu, MatchesFormula) {
    // the formula in double, as the reference
    auto gelu = [](float value) {
        double x = static_cast<double>(value);
        double inner = std::sqrt(2.0 / std::numbers::pi) * (x + 0.044715 * x * x * x);
        return static_cast<float>(0.5 * x * (1.0 + std::tanh(inner)));
    };
    // absTol because results for negative x are close to 0, where float rounding is large relative to the result
    auto check = [&](const hermes::Tensor& view, const hermes::Tensor& deviceView) {
        SCOPED_TRACE(testing::Message() << "shape " << testing::PrintToString(view.shape()));
        expectElements(toHost(hermes::cuda::gelu(deviceView)), view.shape(), 1e-6f, [&](const std::vector<size_t>& index) {
            return gelu(view.at(index));
        }, 1e-5f);
    };

    // -5 to 5, where gelu actually curves
    hermes::Tensor a = randomTensor({37, 53}, 1);
    for (size_t i = 0; i < hermes::Tensor::numel(a.shape()); ++i) {
        a.dataPtr()[i] *= 0.05f;
    }
    a.dataPtr()[0] = 0.0f;
    hermes::Tensor da = toDevice(a);
    check(a, da);
    check(a.transpose(0, 1), da.transpose(0, 1));
    check(a.slice(1, 3, 20), da.slice(1, 3, 20));

    // -100 to 100, mostly the flat ends
    hermes::Tensor large = randomTensor({1000}, 2);
    check(large, toDevice(large));
}

namespace {

// view and deviceView are the same 2D view of the same data, on the CPU and the GPU
void checkLayerNorm(const hermes::Tensor& view, const hermes::Tensor& deviceView) {
    SCOPED_TRACE(testing::Message() << "shape " << testing::PrintToString(view.shape()));
    constexpr float eps = 1e-5f;
    size_t rows = view.shape()[0];
    size_t cols = view.shape()[1];

    // -1 to 1, different for every column
    hermes::Tensor weight = randomTensor({cols}, 10);
    hermes::Tensor bias = randomTensor({cols}, 11);
    for (size_t j = 0; j < cols; ++j) {
        weight.dataPtr()[j] *= 0.01f;
        bias.dataPtr()[j] *= 0.01f;
    }

    // the formula in double, as the reference
    std::vector<double> mean(rows);
    std::vector<double> rstd(rows);
    for (size_t i = 0; i < rows; ++i) {
        double sum = 0.0;
        for (size_t j = 0; j < cols; ++j) {
            sum += static_cast<double>(view.at({i, j}));
        }
        mean[i] = sum / static_cast<double>(cols);

        double squares = 0.0;
        for (size_t j = 0; j < cols; ++j) {
            double diff = static_cast<double>(view.at({i, j})) - mean[i];
            squares += diff * diff;
        }
        rstd[i] = std::sqrt(squares / static_cast<double>(cols) + static_cast<double>(eps));
    }

    hermes::Tensor out = hermes::cuda::layerNorm(deviceView, toDevice(weight), toDevice(bias), eps);
    EXPECT_EQ(out.device(), hermes::DeviceType::CUDA);
    expectElements(toHost(out), {rows, cols}, 1e-5f, [&](const std::vector<size_t>& index) {
        size_t i = index[0];
        size_t j = index[1];
        double normalized = (static_cast<double>(view.at(index)) - mean[i]) / rstd[i];
        return static_cast<float>(normalized * static_cast<double>(weight.at({j})) + static_cast<double>(bias.at({j})));
    }, 1e-4f);
}

} // namespace anon

// Row lengths around the number of threads in a block, 768 is GPT-2's embedding size
TEST(CUDALayerNorm, MatchesFormula) {
    for (size_t cols : std::vector<size_t>{1, 10, 127, 128, 129, 300, 768}) {
        for (size_t rows : std::vector<size_t>{1, 5, 200}) {
            hermes::Tensor a = randomTensor({rows, cols}, 1);
            checkLayerNorm(a, toDevice(a));
        }
    }
}

// Values so small that the variance is about the size of eps, so a missing eps shows up
TEST(CUDALayerNorm, UsesEps) {
    hermes::Tensor a = randomTensor({5, 768}, 1);
    for (size_t i = 0; i < hermes::Tensor::numel(a.shape()); ++i) {
        a.dataPtr()[i] *= 5e-5f;
    }
    checkLayerNorm(a, toDevice(a));
}

TEST(CUDALayerNorm, Views) {
    hermes::Tensor a = randomTensor({300, 40}, 1);
    hermes::Tensor da = toDevice(a);
    checkLayerNorm(a.transpose(0, 1), da.transpose(0, 1));
    checkLayerNorm(a.slice(0, 7, 15), da.slice(0, 7, 15));
    checkLayerNorm(a.slice(1, 3, 20), da.slice(1, 3, 20));
}

namespace {

// view and deviceView are the same 3D view of the same data, on the CPU and the GPU
void checkSoftmax(const hermes::Tensor& view, const hermes::Tensor& deviceView) {
    SCOPED_TRACE(testing::Message() << "shape " << testing::PrintToString(view.shape()));
    size_t heads = view.shape()[0];
    size_t rows = view.shape()[1];
    size_t cols = view.shape()[2];

    // the formula in double, as the reference
    std::vector<double> largest(heads * rows);
    std::vector<double> sum(heads * rows);
    for (size_t h = 0; h < heads; ++h) {
        for (size_t i = 0; i < rows; ++i) {
            size_t r = h * rows + i;
            largest[r] = static_cast<double>(view.at({h, i, 0}));
            for (size_t j = 1; j < cols; ++j) {
                largest[r] = std::max(largest[r], static_cast<double>(view.at({h, i, j})));
            }
            for (size_t j = 0; j < cols; ++j) {
                sum[r] += std::exp(static_cast<double>(view.at({h, i, j})) - largest[r]);
            }
        }
    }

    hermes::Tensor out = hermes::cuda::softmax(deviceView);
    EXPECT_EQ(out.device(), hermes::DeviceType::CUDA);
    expectElements(toHost(out), view.shape(), 1e-5f, [&](const std::vector<size_t>& index) {
        size_t r = index[0] * rows + index[1];
        return static_cast<float>(std::exp(static_cast<double>(view.at(index)) - largest[r]) / sum[r]);
    }, 1e-6f);
}

// -100 to 100 times scale
hermes::Tensor scaledTensor(const std::vector<size_t>& shape, float scale) {
    hermes::Tensor t = randomTensor(shape, 1);
    for (size_t i = 0; i < hermes::Tensor::numel(shape); ++i) {
        t.dataPtr()[i] *= scale;
    }
    return t;
}

} // namespace anon

// Row lengths around the number of threads in a block, 1024 is GPT-2's max sequence length
TEST(CUDASoftmax, MatchesFormula) {
    for (size_t cols : std::vector<size_t>{1, 10, 127, 128, 129, 300, 1024}) {
        for (size_t rows : std::vector<size_t>{1, 20}) {
            hermes::Tensor a = scaledTensor({12, rows, cols}, 0.02f);
            checkSoftmax(a, toDevice(a));
        }
    }
}

// exp overflows a float past about 88, so this fails without subtracting the max
TEST(CUDASoftmax, LargeValues) {
    hermes::Tensor a = scaledTensor({2, 20, 300}, 10.0f);
    checkSoftmax(a, toDevice(a));
}

// All negative with rows shorter than a block, so a thread with no elements must not win the max
TEST(CUDASoftmax, AllNegative) {
    hermes::Tensor a = scaledTensor({2, 20, 10}, 0.02f);
    for (size_t i = 0; i < hermes::Tensor::numel(a.shape()); ++i) {
        a.dataPtr()[i] -= 500.0f;
    }
    checkSoftmax(a, toDevice(a));
}

// Masked entries are -inf and must get probability 0
TEST(CUDASoftmax, Masked) {
    for (size_t tokens : std::vector<size_t>{1, 7, 150}) {
        hermes::Tensor a = scaledTensor({12, tokens, tokens}, 0.02f);
        for (size_t i = 0; i < hermes::Tensor::numel(a.shape()); ++i) {
            if (i % tokens > (i / tokens) % tokens) {
                a.dataPtr()[i] = -INFINITY;
            }
        }
        checkSoftmax(a, toDevice(a));
    }
}

TEST(CUDASoftmax, Views) {
    hermes::Tensor a = scaledTensor({3, 150, 40}, 0.02f);
    hermes::Tensor da = toDevice(a);
    checkSoftmax(a.transpose(1, 2), da.transpose(1, 2));
    checkSoftmax(a.slice(1, 7, 15), da.slice(1, 7, 15));
    checkSoftmax(a.slice(2, 3, 20), da.slice(2, 3, 20));
}

namespace {

// a and b are the same views as da and db, on the CPU and the GPU
void checkMatmul(const hermes::Tensor& a, const hermes::Tensor& b, const hermes::Tensor& da, const hermes::Tensor& db) {
    SCOPED_TRACE(testing::Message() << "a " << testing::PrintToString(a.shape()) << " b " << testing::PrintToString(b.shape()));
    hermes::Tensor out = hermes::cuda::matmul(da, db);
    EXPECT_EQ(out.device(), hermes::DeviceType::CUDA);
    // absTol because positive and negative terms can cancel out to a sum close to 0
    expectElements(toHost(out), {a.shape()[0], b.shape()[1]}, 1e-5f, [&](const std::vector<size_t>& index) {
        double sum = 0.0;
        for (size_t k = 0; k < a.shape()[1]; ++k) {
            sum += static_cast<double>(a.at({index[0], k})) * static_cast<double>(b.at({k, index[1]}));
        }
        return static_cast<float>(sum);
    }, 1e-4f);
}

// -1 to 1
hermes::Tensor matmulInput(const std::vector<size_t>& shape, unsigned seed) {
    hermes::Tensor t = randomTensor(shape, seed);
    for (size_t i = 0; i < hermes::Tensor::numel(shape); ++i) {
        t.dataPtr()[i] *= 0.01f;
    }
    return t;
}

} // namespace anon

// {M, K, N}, mostly non-square to catch mixed up dimensions
TEST(CUDAMatmul, MatchesFormula) {
    for (const std::vector<size_t>& dims : std::vector<std::vector<size_t>>{
             {1, 1, 1},
             {2, 3, 4},
             {37, 53, 29},
             {64, 64, 64},
             {130, 5, 7},
             {5, 7, 130},
             {9, 1, 11},       // K of 1, an outer product
             {7, 300, 1},      // a single output column
             {1, 768, 3072}}) { // one token through the MLP, like decoding with the cache
        hermes::Tensor a = matmulInput({dims[0], dims[1]}, 1);
        hermes::Tensor b = matmulInput({dims[1], dims[2]}, 2);
        checkMatmul(a, b, toDevice(a), toDevice(b));
    }
}

TEST(CUDAMatmul, Views) {
    hermes::Tensor a = matmulInput({53, 37}, 1);
    hermes::Tensor b = matmulInput({29, 53}, 2);
    hermes::Tensor da = toDevice(a);
    hermes::Tensor db = toDevice(b);
    checkMatmul(a.transpose(0, 1), b.transpose(0, 1), da.transpose(0, 1), db.transpose(0, 1));
    // (53, 8) * (8, 53)
    checkMatmul(a.slice(1, 3, 11), b.slice(0, 5, 13), da.slice(1, 3, 11), db.slice(0, 5, 13));
}

// M of 1 has its own kernel. Sizes around a warp, and K smaller than the number of threads that could be sharing a column
TEST(CUDAMatmul, SingleRow) {
    for (size_t K : std::vector<size_t>{1, 2, 7, 8, 9, 31, 32, 33, 100}) {
        for (size_t N : std::vector<size_t>{1, 2, 31, 32, 33, 64, 100, 257}) {
            hermes::Tensor a = matmulInput({1, K}, 1);
            hermes::Tensor b = matmulInput({K, N}, 2);
            checkMatmul(a, b, toDevice(a), toDevice(b));
        }
    }
}

// The shapes used for each token in decode, (1, 768) * (768, 3072) is in MatchesFormula
TEST(CUDAMatmul, SingleRowDecodeShapes) {
    for (const std::vector<size_t>& dims : std::vector<std::vector<size_t>>{
             {768, 2304},     // qkv projection
             {768, 768},      // attention projection
             {3072, 768},     // MLP down
             {16, 50257}}) {  // as wide as the logits, smaller K to keep the test fast
        hermes::Tensor a = matmulInput({1, dims[0]}, 1);
        hermes::Tensor b = matmulInput({dims[0], dims[1]}, 2);
        checkMatmul(a, b, toDevice(a), toDevice(b));
    }
}

TEST(CUDAMatmul, SingleRowViews) {
    hermes::Tensor a = matmulInput({5, 53}, 1);
    hermes::Tensor b = matmulInput({45, 53}, 2);
    hermes::Tensor da = toDevice(a);
    hermes::Tensor db = toDevice(b);
    // one row out of the middle, (1, 53) * (53, 45)
    checkMatmul(a.slice(0, 3, 4), b.transpose(0, 1), da.slice(0, 3, 4), db.transpose(0, 1));
    // one column turned into a row, (1, 5) * (5, 53)
    checkMatmul(a.slice(1, 7, 8).transpose(0, 1), b.slice(0, 2, 7), da.slice(1, 7, 8).transpose(0, 1), db.slice(0, 2, 7));
}

TEST(CUDAMatmul, IncompatibleShapes) {
    hermes::Tensor a = toDevice(matmulInput({2, 3}, 1));
    hermes::Tensor b = toDevice(matmulInput({4, 5}, 2));
    hermes::Tensor c = toDevice(matmulInput({2, 3, 4}, 3));
    EXPECT_THROW(hermes::cuda::matmul(a, b), std::runtime_error); // 3 != 4
    EXPECT_THROW(hermes::cuda::matmul(a, c), std::runtime_error); // not 2D
}

namespace {

// a and b are the same views as da and db, on the CPU and the GPU
void checkBmm(const hermes::Tensor& a, const hermes::Tensor& b, const hermes::Tensor& da, const hermes::Tensor& db) {
    SCOPED_TRACE(testing::Message() << "a " << testing::PrintToString(a.shape()) << " b " << testing::PrintToString(b.shape()));
    size_t ndims = a.shape().size();
    std::vector<size_t> outShape = a.shape();
    outShape.back() = b.shape().back();

    hermes::Tensor out = hermes::cuda::bmm(da, db);
    EXPECT_EQ(out.device(), hermes::DeviceType::CUDA);
    expectElements(toHost(out), outShape, 1e-5f, [&](const std::vector<size_t>& index) {
        std::vector<size_t> aIndex = index; // (..., row, k)
        std::vector<size_t> bIndex = index; // (..., k, col)
        double sum = 0.0;
        for (size_t k = 0; k < a.shape().back(); ++k) {
            aIndex[ndims - 1] = k;
            bIndex[ndims - 2] = k;
            sum += static_cast<double>(a.at(aIndex)) * static_cast<double>(b.at(bIndex));
        }
        return static_cast<float>(sum);
    }, 1e-4f);
}

} // namespace anon

TEST(CUDABmm, MatchesFormula) {
    auto check = [](const std::vector<size_t>& ashape, const std::vector<size_t>& bshape) {
        hermes::Tensor a = matmulInput(ashape, 1);
        hermes::Tensor b = matmulInput(bshape, 2);
        checkBmm(a, b, toDevice(a), toDevice(b));
    };

    check({1, 1, 1}, {1, 1, 1});
    check({2, 3, 4}, {2, 4, 5});
    check({5, 37, 11}, {5, 11, 29});
    check({37, 53}, {53, 29});             // no leading dims, the same as matmul
    check({2, 3, 7, 5}, {2, 3, 5, 9});     // two leading dims
    check({12, 50, 64}, {12, 64, 50});     // q * k^T in prefill
    check({12, 1, 64}, {12, 64, 200});     // q * k^T in decode
    check({12, 1, 200}, {12, 200, 64});    // attention weights * v in decode
}

TEST(CUDABmm, Views) {
    hermes::Tensor a = matmulInput({30, 12, 64}, 1);
    hermes::Tensor b = matmulInput({40, 12, 64}, 2);
    hermes::Tensor da = toDevice(a);
    hermes::Tensor db = toDevice(b);
    // like attention: (T, heads, head_dim) -> (heads, T, head_dim), and k transposed again
    checkBmm(a.transpose(0, 1), b.transpose(0, 1).transpose(1, 2), da.transpose(0, 1), db.transpose(0, 1).transpose(1, 2));

    // (4, 12, 64) * (4, 64, 12)
    checkBmm(a.slice(0, 3, 7), b.slice(0, 5, 9).transpose(1, 2), da.slice(0, 3, 7), db.slice(0, 5, 9).transpose(1, 2));
}

TEST(CUDABmm, IncompatibleShapes) {
    auto check = [](const std::vector<size_t>& ashape, const std::vector<size_t>& bshape) {
        SCOPED_TRACE(testing::Message() << "a " << testing::PrintToString(ashape) << " b " << testing::PrintToString(bshape));
        hermes::Tensor a = toDevice(matmulInput(ashape, 1));
        hermes::Tensor b = toDevice(matmulInput(bshape, 2));
        EXPECT_THROW(hermes::cuda::bmm(a, b), std::runtime_error);
    };

    check({4}, {4});                 // not enough dims
    check({2, 3, 4}, {4, 5});        // different number of dims
    check({2, 3, 4}, {3, 4, 5});     // leading dims differ
    check({1, 3, 4}, {2, 4, 5});     // leading dims don't broadcast
    check({2, 3, 4}, {2, 5, 4});     // inner dims differ
}

TEST(CUDAEmbedding, LooksUpRows) {
    constexpr size_t vocab = 1000;
    auto check = [&](const std::vector<size_t>& ids, size_t n_embed) {
        SCOPED_TRACE(testing::Message() << ids.size() << " tokens, n_embed " << n_embed);
        hermes::Tensor table = randomTensor({vocab, n_embed}, 1);
        hermes::Tensor x(std::vector<size_t>{ids.size()});
        for (size_t i = 0; i < ids.size(); ++i) {
            x.dataPtr()[i] = static_cast<float>(ids[i]);
        }

        hermes::Tensor out = hermes::cuda::embedding(toDevice(x), toDevice(table));
        EXPECT_EQ(out.device(), hermes::DeviceType::CUDA);
        expectElements(toHost(out), {ids.size(), n_embed}, 0.0f, [&](const std::vector<size_t>& index) {
            return table.at({ids[index[0]], index[1]});
        });
    };

    check({0, vocab - 1, 5, 5, 42}, 7);  // first and last row, a repeated token
    check({123}, 768);                   // one token, like decoding with the cache

    std::vector<size_t> ids(200);        // more tokens than threads in a block
    for (size_t i = 0; i < ids.size(); ++i) {
        ids[i] = (i * 37) % vocab;
    }
    check(ids, 768);
}

// Everything above the diagonal of each head becomes -inf, the rest is unchanged
TEST(CUDAMask, MasksAboveDiagonal) {
    auto check = [](const hermes::Tensor& view, hermes::Tensor deviceView) {
        SCOPED_TRACE(testing::Message() << "shape " << testing::PrintToString(view.shape()));
        hermes::cuda::mask(deviceView);
        EXPECT_EQ(deviceView.device(), hermes::DeviceType::CUDA);
        ASSERT_TRUE(deviceView.isContiguous()); // toHost copies raw memory, so it needs this
        expectElements(toHost(deviceView), view.shape(), 0.0f, [&](const std::vector<size_t>& index) {
            return index[2] > index[1] ? -INFINITY : view.at(index);
        });
    };

    for (size_t tokens : std::vector<size_t>{1, 2, 7, 64, 129}) {
        hermes::Tensor a = randomTensor({12, tokens, tokens}, 1);
        check(a, toDevice(a));
    }

    hermes::Tensor b = randomTensor({3, 17, 17}, 2);
    check(b.transpose(1, 2), toDevice(b).transpose(1, 2));
}

// Puts a single largest element at different positions, 50257 is GPT-2's vocab size
TEST(CUDAArgmax, FindsLargest) {
    for (size_t n : std::vector<size_t>{1, 2, 127, 128, 129, 1000, 50257}) {
        for (size_t expected : std::vector<size_t>{0, n / 3, n / 2, n - 1}) {
            SCOPED_TRACE(testing::Message() << "n " << n << " largest at " << expected);
            hermes::Tensor a = randomTensor({1, n}, 1); // -100 to 100
            a.dataPtr()[expected] = 200.0f;
            EXPECT_EQ(hermes::cuda::argmax(toDevice(a)), expected);
        }
    }
}

TEST(CUDAArgmax, AllNegative) {
    constexpr size_t n = 50257;
    constexpr size_t expected = 31234;
    hermes::Tensor a = randomTensor({1, n}, 1);
    for (size_t i = 0; i < n; ++i) {
        a.dataPtr()[i] -= 500.0f;
    }
    a.dataPtr()[expected] = -1.0f;
    EXPECT_EQ(hermes::cuda::argmax(toDevice(a)), expected);
}

// How generate() calls it: the last row of (T, vocab_size), the index is relative to that row
TEST(CUDAArgmax, LastRow) {
    constexpr size_t n = 1000;
    hermes::Tensor a = randomTensor({5, n}, 1);
    a.dataPtr()[2 * n + 10] = 300.0f; // larger, but in another row
    a.dataPtr()[4 * n + 777] = 200.0f;
    EXPECT_EQ(hermes::cuda::argmax(toDevice(a).slice(0, 4, 5)), 777u);
}

TEST(CUDAContiguous, AlreadyContiguous) {
    hermes::Tensor a = randomTensor({37, 53}, 1);
    checkContiguous(a, toDevice(a));
}

TEST(CUDAContiguous, Transposed) {
    hermes::Tensor a = randomTensor({37, 53}, 1);
    checkContiguous(a.transpose(0, 1), toDevice(a).transpose(0, 1));

    hermes::Tensor b = randomTensor({5, 7, 11}, 2);
    hermes::Tensor db = toDevice(b);
    checkContiguous(b.transpose(0, 1), db.transpose(0, 1));
    checkContiguous(b.transpose(1, 2), db.transpose(1, 2));
    checkContiguous(b.transpose(0, 2), db.transpose(0, 2));
    checkContiguous(b.transpose(0, 1).transpose(1, 2), db.transpose(0, 1).transpose(1, 2));
}

TEST(CUDAContiguous, Sliced) {
    hermes::Tensor a = randomTensor({20, 16}, 1);
    hermes::Tensor da = toDevice(a);
    checkContiguous(a.slice(0, 7, 15), da.slice(0, 7, 15));     // rows, normal strides but a nonzero offset
    checkContiguous(a.slice(1, 3, 8), da.slice(1, 3, 8));       // columns, gaps between rows
    checkContiguous(a.slice(1, 4, 5), da.slice(1, 4, 5));       // a single column
}

TEST(CUDAContiguous, SlicedAndTransposed) {
    hermes::Tensor a = randomTensor({6, 20, 16}, 1);
    hermes::Tensor da = toDevice(a);
    checkContiguous(a.slice(1, 3, 11).transpose(0, 2), da.slice(1, 3, 11).transpose(0, 2));
    checkContiguous(a.transpose(0, 1).slice(2, 5, 9), da.transpose(0, 1).slice(2, 5, 9));
}
