#include "CPUAllocator.h"

#include <memory>
#include <cstdlib>
#include <stdexcept>

#include "Storage.h"
#include "hermes/DeviceType.h"

namespace hermes {

std::shared_ptr<Storage> CPUAllocator::allocate(size_t bytes) {
    size_t rounded = (bytes + 127) & ~static_cast<size_t>(127);
    void* ptr = std::aligned_alloc(128, rounded);
    if (!ptr) throw std::bad_alloc();
    return std::make_shared<Storage>(static_cast<float*>(ptr), ptr, this, DeviceType::CPU);
}

void CPUAllocator::deallocate(void* ctx) {
    std::free(ctx);
}

namespace alloc {

Allocator& cpu() {
    static Allocator* allocator = new CPUAllocator();
    return *allocator;
}

} // namespace alloc
} // namespace hermes