#ifndef HERMES_CPU_ALLOCATOR_H
#define HERMES_CPU_ALLOCATOR_H

#include <memory>

#include "Allocator.h"

namespace hermes {

struct Storage;

class CPUAllocator : public Allocator {
public:
    std::shared_ptr<Storage> allocate(size_t bytes) override;
    void deallocate(void* ctx) override;
};

} // namespace hermes

#endif