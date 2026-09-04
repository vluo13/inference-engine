#include "Storage.h"

namespace hermes {

Storage::~Storage() {
    if (allocator && ctx) {
        allocator->deallocate(ctx);
    }
}

} // namespace hermes