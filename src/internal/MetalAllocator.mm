#import <Metal/Metal.h>

#include <memory>
#include <new>
#include <stdexcept>

#include "internal/Allocator.h"
#include "internal/Storage.h"
#include "hermes/DeviceType.h"

namespace hermes {

namespace {

class MetalAllocator : public Allocator {
public:
    MetalAllocator();
    std::shared_ptr<Storage> allocate(size_t bytes) override;
    void deallocate(void* ctx) override;

private:
    id<MTLDevice> device_;
};

MetalAllocator::MetalAllocator()
    : device_{MTLCreateSystemDefaultDevice()} {
    if (!device_) {
        throw std::runtime_error("Metal: no GPU device available");
    }
}

std::shared_ptr<Storage> MetalAllocator::allocate(size_t bytes) {
    NSUInteger length = bytes > 0 ? bytes : 1;

    id<MTLBuffer> buffer = [device_ newBufferWithLength:length
                                                options:MTLResourceStorageModeShared];
    if (!buffer) {
        throw std::bad_alloc();
    }

    void* data = [buffer contents];

    // Increment the retain count of the buffer and pass its ownership from ARC to void*
    void* ctx = (__bridge_retained void*)buffer;

    return std::make_shared<Storage>(static_cast<float*>(data), ctx, this, DeviceType::METAL);
}

void MetalAllocator::deallocate(void* ctx) {
    // return ownership of +1 count to ARC, the temporary is released at the end of the statement
    (void)(__bridge_transfer id<MTLBuffer>)ctx;
}

} // anonymous namespace

namespace alloc {

Allocator& metal() {
    static Allocator* allocator = new MetalAllocator();
    return *allocator;
}

} // namespace alloc
} // namespace hermes