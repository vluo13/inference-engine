#include <memory>
#include <cuda_runtime.h>

#include "internal/Allocator.h"
#include "internal/Storage.h"
#include "hermes/DeviceType.h"

namespace hermes {

namespace {

class CUDAAllocator : public Allocator {
public:
    std::shared_ptr<Storage> allocate(size_t bytes) override;
    void deallocate(void* ctx) override;
};

std::shared_ptr<Storage> CUDAAllocator::allocate(size_t bytes) {
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes > 0 ? bytes : 1) != cudaSuccess) throw std::bad_alloc();
    return std::make_shared<Storage>(static_cast<float*>(ptr), ptr, this, DeviceType::CUDA);
}

void CUDAAllocator::deallocate(void* ctx) {
    cudaFree(ctx);
}

} // namespace anon

namespace alloc {

Allocator& cuda() {
    static Allocator* allocator = new CUDAAllocator();
    return *allocator;
}

} // namespace alloc
} // namespace hermes