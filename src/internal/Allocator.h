#ifndef HERMES_ALLOCATOR_H
#define HERMES_ALLOCATOR_H

#include <memory>

#include "hermes/DeviceType.h"

namespace hermes {

struct Storage;

class Allocator {
public:
    virtual std::shared_ptr<Storage> allocate(size_t bytes) = 0;
    virtual void deallocate(void* ctx) = 0;
    virtual ~Allocator() = default;
};

namespace alloc {

Allocator& cpu();
Allocator& metal();
Allocator& cuda();
Allocator& get(DeviceType device);

} // namespace alloc
} // namespace hermes

#endif