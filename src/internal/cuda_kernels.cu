#include "internal/cuda_kernels.h"

#include <vector>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <cmath>
#include <memory>

#include "hermes/Tensor.h"
#include "internal/Allocator.h"
#include "internal/Storage.h"

namespace hermes {

namespace {

constexpr size_t maxDims = 16;
constexpr size_t threadsPerBlock = 128;
constexpr size_t rowMatmulThreads = 256; // threads per block for rowMatmulKernel

struct Strides {
    size_t strides[maxDims];
    size_t astrides[maxDims];
    size_t bstrides[maxDims];
    size_t ndims;
};

void checkMaxDims(size_t ndims) {
    if (ndims > maxDims) {
        throw std::runtime_error("CUDA Backend does not support more than " + std::to_string(maxDims) + " dimensions");
    }
}

// Number of blocks needed to have at least the given number of threads
unsigned numBlocks(size_t threads) {
    return static_cast<unsigned>((threads + threadsPerBlock - 1) / threadsPerBlock);
}

// Call right after launching a kernel, throws if the launch failed
void checkLaunch() {
    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }
}

/**
 * Maps a flat index into the output to the offset of the same logical element in an input
 * outStrides are the contiguous strides of the output, inStrides are the strides of the input
 */
__device__ size_t inputIndex(size_t idx, const size_t* outStrides, const size_t* inStrides, size_t ndims) {
    size_t inIdx = 0;
    for (size_t i = 0; i < ndims; ++i) {
        size_t j = idx / outStrides[i]; // recover index along that dim
        idx -= (j * outStrides[i]);
        inIdx += inStrides[i] * j; // based on the logical index, compute actual offset for that dim
    }
    return inIdx;
}

template<typename Op>
__global__ void binaryOp(const float* a, const float* b, float* c, Strides s, size_t N, Op op) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N) {
        return;
    }

    // same as inputIndex, but recovers the index into a and b in one pass to avoid dividing twice
    size_t tempIdx = idx;
    size_t aIdx = 0;
    size_t bIdx = 0;
    for (size_t i = 0; i < s.ndims; ++i) {
        size_t j = tempIdx / s.strides[i];
        tempIdx -= (j * s.strides[i]);
        aIdx += s.astrides[i] * j;
        bIdx += s.bstrides[i] * j;
    }
    c[idx] = op(a[aIdx], b[bIdx]);
}

template<typename Op>
__global__ void binaryScalarOp(const float* a, float b, float* c, Strides s, size_t N, Op op) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N) {
        return;
    }

    c[idx] = op(a[inputIndex(idx, s.strides, s.astrides, s.ndims)], b);
}

template<typename Op>
__global__ void binaryReverseScalarOp(float a, const float* b, float* c, Strides s, size_t N, Op op) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N) {
        return;
    }

    c[idx] = op(a, b[inputIndex(idx, s.strides, s.bstrides, s.ndims)]);
}

__global__ void contiguousKernel(const float* a, float* a_cont, Strides s, size_t N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N) {
        return;
    }

    a_cont[idx] = a[inputIndex(idx, s.strides, s.astrides, s.ndims)];
}

__global__ void fillKernel(float* data, size_t N, float value) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N) {
        return;
    }

    data[idx] = value;
}

__global__ void geluKernel(const float* a, float* out, Strides s, size_t N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N) {
        return;
    }

    constexpr float k = 0.7978845608f; // sqrt(2/pi)
    float x = a[inputIndex(idx, s.strides, s.astrides, s.ndims)];
    out[idx] = 0.5f * x * (1.0f + tanhf(k * (x + 0.044715f * x * x * x)));
}


__global__ void maxReductionKernel(const float* input, float* vals, size_t* indexes, size_t N) {
    __shared__ float input_s[threadsPerBlock];
    __shared__ size_t indexes_s[threadsPerBlock];
    size_t segment = 2 * threadsPerBlock * blockIdx.x;
    size_t idx = segment + threadIdx.x;

    if (idx >= N) {
        // don't return, other threads read this slot in the reduction below
        input_s[threadIdx.x] = -INFINITY;
        indexes_s[threadIdx.x] = 0;
    }
    else {
        size_t partnerIdx = (idx + threadsPerBlock >= N) ? idx : idx + threadsPerBlock;
        if (input[idx] > input[partnerIdx]) {
            input_s[threadIdx.x] = input[idx];
            indexes_s[threadIdx.x] = idx;
        }
        else {
            input_s[threadIdx.x] = input[partnerIdx];
            indexes_s[threadIdx.x] = partnerIdx;
        }
    }

    // input_s is bigger val of the pairs, indexes_s is the index of the bigger val
    for (unsigned int stride = threadsPerBlock / 2; stride >= 1; stride /= 2){
        __syncthreads();
        if (threadIdx.x < stride && input_s[threadIdx.x] < input_s[threadIdx.x + stride]) {
            input_s[threadIdx.x] = input_s[threadIdx.x + stride];
            indexes_s[threadIdx.x] = indexes_s[threadIdx.x + stride];
        }
    }
    if (threadIdx.x == 0) {
        vals[blockIdx.x] = input_s[0];
        indexes[blockIdx.x] = indexes_s[0];
    }
}

/**
 * Adds up one value from each thread in the block, every thread gets the total back
 * Every thread in the block must call this, partial_s is shared memory with threadsPerBlock elements
 */
__device__ float blockSum(float value, float* partial_s) {
    partial_s[threadIdx.x] = value;
    for (unsigned int stride = threadsPerBlock / 2; stride >= 1; stride /= 2) {
        __syncthreads();
        if (threadIdx.x < stride) {
            partial_s[threadIdx.x] += partial_s[threadIdx.x + stride];
        }
    }
    __syncthreads(); // wait for thread 0 to write the total
    float total = partial_s[0];
    __syncthreads(); // wait for everyone to read it, so partial_s can be reused
    return total;
}

// One block per row, each thread handles the blockDim.x-th element of the row
__global__ void layerNormKernel(const float* a, const float* weight, const float* bias, float* out, size_t cols, float eps) {
    __shared__ float partial_s[threadsPerBlock];
    const float* row = a + blockIdx.x * cols;
    float* outRow = out + blockIdx.x * cols;

    // mean of the row
    float sum = 0.0f;
    for (size_t j = threadIdx.x; j < cols; j += blockDim.x) {
        sum += row[j];
    }
    float mean = blockSum(sum, partial_s) / static_cast<float>(cols);

    // variance of the row
    float squares = 0.0f;
    for (size_t j = threadIdx.x; j < cols; j += blockDim.x) {
        float diff = row[j] - mean;
        squares += diff * diff;
    }
    float var = blockSum(squares, partial_s) / static_cast<float>(cols);
    float rstd = sqrtf(var + eps);

    // apply layer norm to each entry
    for (size_t j = threadIdx.x; j < cols; j += blockDim.x) {
        float x = row[j];
        x -= mean;        // center
        x /= rstd;        // normalize
        x *= weight[j];   // scale
        x += bias[j];     // shift
        outRow[j] = x;
    }
}

// Same as blockSum, but for max
__device__ float blockMax(float value, float* partial_s) {
    partial_s[threadIdx.x] = value;
    for (unsigned int stride = threadsPerBlock / 2; stride >= 1; stride /= 2) {
        __syncthreads();
        if (threadIdx.x < stride) {
            partial_s[threadIdx.x] = fmaxf(partial_s[threadIdx.x], partial_s[threadIdx.x + stride]);
        }
    }
    __syncthreads(); // wait for thread 0 to write the max
    float largest = partial_s[0];
    __syncthreads(); // wait for everyone to read it, so partial_s can be reused
    return largest;
}

// One block per row, each thread handles the blockDim.x-th element of the row
__global__ void softmaxKernel(const float* a, float* out, size_t cols) {
    __shared__ float partial_s[threadsPerBlock];
    const float* row = a + blockIdx.x * cols;
    float* outRow = out + blockIdx.x * cols;

    // max of the row, starts at -INFINITY so that threads with no elements can't win
    float threadMax = -INFINITY;
    for (size_t j = threadIdx.x; j < cols; j += blockDim.x) {
        threadMax = fmaxf(threadMax, row[j]);
    }
    float rowMax = blockMax(threadMax, partial_s);

    // exp of each entry, and the sum of the row
    float threadSum = 0.0f;
    for (size_t j = threadIdx.x; j < cols; j += blockDim.x) {
        float e = expf(row[j] - rowMax); // subtract the max so that expf can't overflow
        outRow[j] = e;
        threadSum += e;
    }
    float rowSum = blockSum(threadSum, partial_s);

    // divide each entry by the sum
    for (size_t j = threadIdx.x; j < cols; j += blockDim.x) {
        outRow[j] /= rowSum;
    }
}

__global__ void matmulKernel(const float* a, const float* b, float* out, size_t M, size_t K, size_t N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= M * N) {
        return;
    }

    size_t row = idx / N;
    size_t col = idx % N;

    float sum = 0.0f;
    for (size_t k = 0; k < K; ++k) {
        sum += a[row * K + k] * b[k * N + col];
    }
    out[idx] = sum;
}

/**
 * (1, K) * (K, N) -> (1, N)
 * https://maharshi.bearblog.dev/optimizing-sgemv-cuda/
 * 
 * coalesced memory acceses, reductions
 * 
 * want warps to access the same rows
 * assign each block 32 columns to process, divide work among warps
 */
__global__ void rowMatmulKernel(const float* a, const float* b, float* out, size_t K, size_t N) {
    size_t lane = threadIdx.x % warpSize;
    size_t warp = threadIdx.x / warpSize;
    constexpr size_t warps = rowMatmulThreads / 32;
    size_t col = static_cast<size_t>(blockIdx.x) * warpSize + lane;
    if (col >= N) return;

    float partial = 0.0f;
    for (size_t i = warp; i < K; i += warps) {
        partial += a[i] * b[i * N + col];
    }

    // need to reduce across warps
    __shared__ float partial_s[rowMatmulThreads]; // 32 cols for the block, each has blockDim.x / 32 warps
    partial_s[lane * warps + warp] = partial; // store everything in the same col contiguously
    __syncthreads();
    if (warp == 0) {
        for (size_t i = 1; i < warps; ++i) {
            partial += partial_s[lane * warps + i];
        }
        out[col] = partial;
    }
}

__global__ void bmmKernel(const float* a, const float* b, float* out, size_t matrices, size_t M, size_t K, size_t N) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= matrices * M * N) {
        return;
    }

    size_t matrix = idx / (M * N);
    size_t row = (idx / N) % M;
    size_t col = idx % N;

    // the matrices this thread works on
    const float* aMatrix = a + matrix * M * K;
    const float* bMatrix = b + matrix * K * N;

    float sum = 0.0f;
    for (size_t k = 0; k < K; ++k) {
        sum += aMatrix[row * K + k] * bMatrix[k * N + col];
    }
    out[idx] = sum;
}

__global__ void embeddingKernel(float* out, const float* tokens, const float* table, size_t n_tokens, size_t n_embed) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= n_tokens * n_embed) {
        return;
    }

    size_t token = tokens[idx / n_embed];
    size_t embedding_dim = idx % n_embed;

    out[idx] = *(table + (token * n_embed) + embedding_dim);
}

__global__ void maskKernel(float* qkt, size_t N, size_t tokens, size_t head_stride) {
    size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= N) {
        return;
    }

    size_t row = (idx % head_stride) / tokens;
    size_t col = (idx % head_stride) % tokens;
    if (col > row) {
        qkt[idx] = -INFINITY;
    }
}

Tensor launchBinaryOp(const Tensor& a, const Tensor& b, const auto& op) {
    std::vector<size_t> shape = Tensor::computeBroadcastShape(a.shape(), b.shape());
    std::vector<size_t> strides = Tensor::computeStrides(shape);
    std::vector<size_t> astrides = Tensor::computeBroadcastStrides(a.shape(), shape, a.strides());
    std::vector<size_t> bstrides = Tensor::computeBroadcastStrides(b.shape(), shape, b.strides());

    checkMaxDims(shape.size());

    Strides s{};
    std::copy(strides.begin(), strides.end(), s.strides);
    std::copy(astrides.begin(), astrides.end(), s.astrides);
    std::copy(bstrides.begin(), bstrides.end(), s.bstrides);
    s.ndims = strides.size();

    Tensor c {shape, DeviceType::CUDA};
    size_t N = Tensor::numel(c.shape());
    unsigned blocks = numBlocks(N);
    binaryOp<<<blocks, threadsPerBlock>>>(a.dataPtr(), b.dataPtr(), c.dataPtr(), s, N, op);
    checkLaunch();
    return c;
}

Tensor launchBinaryScalarOp(const Tensor& a, float b, const auto& op) {
    checkMaxDims(a.shape().size());

    Tensor c {a.shape(), DeviceType::CUDA};
    Strides s{};
    std::copy(c.strides().begin(), c.strides().end(), s.strides);
    std::copy(a.strides().begin(), a.strides().end(), s.astrides);
    s.ndims = c.strides().size();

    size_t N = Tensor::numel(c.shape());
    unsigned blocks = numBlocks(N);
    binaryScalarOp<<<blocks, threadsPerBlock>>>(a.dataPtr(), b, c.dataPtr(), s, N, op);
    checkLaunch();
    return c;
}

Tensor launchBinaryReverseScalarOp(float a, const Tensor& b, const auto& op) {
    checkMaxDims(b.shape().size());

    Tensor c {b.shape(), DeviceType::CUDA};
    Strides s{};
    std::copy(c.strides().begin(), c.strides().end(), s.strides);
    std::copy(b.strides().begin(), b.strides().end(), s.bstrides);
    s.ndims = c.strides().size();

    size_t N = Tensor::numel(c.shape());
    unsigned blocks = numBlocks(N);
    binaryReverseScalarOp<<<blocks, threadsPerBlock>>>(a, b.dataPtr(), c.dataPtr(), s, N, op);
    checkLaunch();
    return c;
}

} // namespace anon

namespace cuda {

Tensor add(const Tensor& a, const Tensor& b) {
    return launchBinaryOp(a, b, []__device__(float x, float y){return x + y;});
}

Tensor add(const Tensor& a, float b) {
    return launchBinaryScalarOp(a, b, []__device__(float x, float y){return x + y;});
}

Tensor add(float a, const Tensor& b) {
    return launchBinaryReverseScalarOp(a, b, []__device__(float x, float y){return x + y;});
}

Tensor sub(const Tensor& a, const Tensor& b) {
    return launchBinaryOp(a, b, []__device__(float x, float y){return x - y;});
}

Tensor sub(const Tensor& a, float b) {
    return launchBinaryScalarOp(a, b, []__device__(float x, float y){return x - y;});
}

Tensor sub(float a, const Tensor& b) {
    return launchBinaryReverseScalarOp(a, b, []__device__(float x, float y){return x - y;});
}

Tensor mul(const Tensor& a, const Tensor& b) {
    return launchBinaryOp(a, b, []__device__(float x, float y){return x * y;});
}

Tensor mul(const Tensor& a, float b) {
    return launchBinaryScalarOp(a, b, []__device__(float x, float y){return x * y;});
}

Tensor mul(float a, const Tensor& b) {
    return launchBinaryReverseScalarOp(a, b, []__device__(float x, float y){return x * y;});
}

Tensor div(const Tensor& a, const Tensor& b) {
    return launchBinaryOp(a, b, []__device__(float x, float y){return x / y;});
}

Tensor div(const Tensor& a, float b) {
    return launchBinaryScalarOp(a, b, []__device__(float x, float y){return x / y;});
}

Tensor div(float a, const Tensor& b) {
    return launchBinaryReverseScalarOp(a, b, []__device__(float x, float y){return x / y;});
}

Tensor contiguous(const Tensor& a) {
    if (a.isContiguous()) {
        return a;
    }

    checkMaxDims(a.shape().size());

    Tensor a_cont {a.shape(), DeviceType::CUDA};
    Strides s{};
    std::copy(a_cont.strides().begin(), a_cont.strides().end(), s.strides);
    std::copy(a.strides().begin(), a.strides().end(), s.astrides);
    s.ndims = a_cont.strides().size();
    size_t N = Tensor::numel(a_cont.shape());

    unsigned blocks = numBlocks(N);
    contiguousKernel<<<blocks, threadsPerBlock>>>(a.dataPtr(), a_cont.dataPtr(), s, N);
    checkLaunch();
    return a_cont;
}

void fill(float* data, size_t count, float value) {
    if (count == 0) return; // launching 0 blocks is an error

    unsigned blocks = numBlocks(count);
    fillKernel<<<blocks, threadsPerBlock>>>(data, count, value);
    checkLaunch();
}

Tensor gelu(const Tensor& a) {
    checkMaxDims(a.shape().size());

    Tensor out {a.shape(), DeviceType::CUDA};
    Strides s{};
    std::copy(out.strides().begin(), out.strides().end(), s.strides);
    std::copy(a.strides().begin(), a.strides().end(), s.astrides);
    s.ndims = out.strides().size();

    size_t N = Tensor::numel(out.shape());
    unsigned blocks = numBlocks(N);
    geluKernel<<<blocks, threadsPerBlock>>>(a.dataPtr(), out.dataPtr(), s, N);
    checkLaunch();
    return out;
}

Tensor layerNorm(const Tensor& a, const Tensor& weight, const Tensor& bias, float eps) {
    Tensor ac = a.contiguous();
    Tensor wc = weight.contiguous();
    Tensor bc = bias.contiguous();
    size_t cols = ac.shape().back();
    size_t rows = Tensor::numel(ac.shape()) / cols;
    Tensor out {ac.shape(), DeviceType::CUDA};

    unsigned blocks = static_cast<unsigned>(rows); // one block per row
    layerNormKernel<<<blocks, threadsPerBlock>>>(ac.dataPtr(), wc.dataPtr(), bc.dataPtr(), out.dataPtr(), cols, eps);
    checkLaunch();
    return out;
}

Tensor softmax(const Tensor& a) {
    Tensor ac = a.contiguous();
    size_t cols = ac.shape().back();
    size_t rows = Tensor::numel(ac.shape()) / cols;
    Tensor out {ac.shape(), DeviceType::CUDA};

    unsigned blocks = static_cast<unsigned>(rows); // one block per row
    softmaxKernel<<<blocks, threadsPerBlock>>>(ac.dataPtr(), out.dataPtr(), cols);
    checkLaunch();
    return out;
}

Tensor matmul(const Tensor& a, const Tensor& b) {
    if (a.shape().size() != 2 || b.shape().size() != 2) {
        throw std::runtime_error("Tensors are not 2D");
    }
    if (a.shape()[1] != b.shape()[0]) {
        throw std::runtime_error("Tensors are incompatible for matmul");
    }

    Tensor ac = a.contiguous();
    Tensor bc = b.contiguous();
    size_t M = ac.shape()[0];
    size_t K = ac.shape()[1];
    size_t N = bc.shape()[1];
    Tensor out {std::vector<size_t>{M, N}, DeviceType::CUDA};

    if (M == 1) {
        // figure out the params
        unsigned blocks = (N + 31) / 32; // each block takes 32 cols
        rowMatmulKernel<<<blocks, rowMatmulThreads>>>(ac.dataPtr(), bc.dataPtr(), out.dataPtr(), K, N);
    } else {
        unsigned blocks = numBlocks(M * N);
        matmulKernel<<<blocks, threadsPerBlock>>>(ac.dataPtr(), bc.dataPtr(), out.dataPtr(), M, K, N);
    }
    checkLaunch();
    return out;
}

Tensor bmm(const Tensor& a, const Tensor& b) {
    size_t ndims = a.shape().size();
    if (ndims < 2) {
        throw std::runtime_error("Tensors do not have enough dimensions");
    }
    if (ndims != b.shape().size()) {
        throw std::runtime_error("Number of dimensions is not equal");
    }
    for (size_t i = 0; i < ndims - 2; ++i) {
        if (a.shape()[i] != b.shape()[i]) {
            throw std::runtime_error("Leading dimensions are not equal");
        }
    }
    if (a.shape()[ndims - 1] != b.shape()[ndims - 2]) {
        throw std::runtime_error("Tensors are incompatible for matmul");
    }

    Tensor ac = a.contiguous();
    Tensor bc = b.contiguous();
    size_t M = ac.shape()[ndims - 2];
    size_t K = ac.shape().back();
    size_t N = bc.shape().back();

    std::vector<size_t> outShape = ac.shape();
    outShape.back() = N;
    Tensor out {outShape, DeviceType::CUDA};
    size_t matrices = Tensor::numel(outShape) / (M * N); // leading dims flattened into one

    unsigned blocks = numBlocks(matrices * M * N);
    bmmKernel<<<blocks, threadsPerBlock>>>(ac.dataPtr(), bc.dataPtr(), out.dataPtr(), matrices, M, K, N);
    checkLaunch();
    return out;
}

Tensor embedding(const Tensor& x, const Tensor& table) {
    Tensor xc = x.contiguous();
    Tensor tc = table.contiguous();
    size_t tokens = xc.shape()[0];
    size_t n_embed = tc.shape()[1];
    Tensor out {std::vector<size_t>{tokens, n_embed}, DeviceType::CUDA};

    unsigned blocks = numBlocks(tokens * n_embed);
    embeddingKernel<<<blocks, threadsPerBlock>>>(out.dataPtr(), xc.dataPtr(), tc.dataPtr(), tokens, n_embed);
    checkLaunch();
    
    return out;
}

void mask(Tensor& qkt) {
    qkt = qkt.contiguous();
    size_t heads = qkt.shape()[0];
    size_t tokens = qkt.shape()[1];
    size_t head_stride = Tensor::numel(qkt.shape()) / heads;

    size_t N = Tensor::numel(qkt.shape());
    unsigned blocks = numBlocks(N);
    maskKernel<<<blocks, threadsPerBlock>>>(qkt.dataPtr(), N, tokens, head_stride);
    checkLaunch();
}

size_t argmax(const Tensor& logits) {
    size_t N = Tensor::numel(logits.shape());
    unsigned blocks = numBlocks((N + 1) / 2);
    // go back to the allocator on their own when these go out of scope
    std::shared_ptr<Storage> valsStorage = alloc::cuda().allocate(blocks * sizeof(float));
    std::shared_ptr<Storage> idxsStorage = alloc::cuda().allocate(blocks * sizeof(size_t));
    float* maxVals_d = valsStorage->data;
    size_t* maxIdxs_d = reinterpret_cast<size_t*>(idxsStorage->data);

    maxReductionKernel<<<blocks, threadsPerBlock>>>(logits.dataPtr(), maxVals_d, maxIdxs_d, N);
    checkLaunch();

    std::vector<float> maxVals_h(blocks);
    std::vector<size_t> maxIdxs_h(blocks);

    cudaError_t err = cudaMemcpy(maxVals_h.data(), maxVals_d, blocks * sizeof(float), cudaMemcpyDeviceToHost);
    if (err == cudaSuccess) {
        err = cudaMemcpy(maxIdxs_h.data(), maxIdxs_d, blocks * sizeof(size_t), cudaMemcpyDeviceToHost);
    }
    if (err != cudaSuccess) {
        throw std::runtime_error(cudaGetErrorString(err));
    }

    float maxVal = maxVals_h[0];
    size_t maxIdx = maxIdxs_h[0];
    for (size_t i = 1; i < blocks; ++i) {
        if (maxVals_h[i] > maxVal) {
            maxVal = maxVals_h[i];
            maxIdx = maxIdxs_h[i];
        }
    }

    return maxIdx;
}

} // namespace cuda
} // namespace hermes
