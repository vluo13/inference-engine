#include "Allocator.h"

#include <stdexcept>

#include "hermes/DeviceType.h"

namespace hermes {

namespace alloc {

Allocator& get(DeviceType device) {
    if (device == DeviceType::CPU) {
        return cpu();
    }
#ifdef __APPLE__
    else if (device == DeviceType::METAL) {
        return metal();
    }
#endif
    else {
        throw std::runtime_error("Unsupported device");
    }
}

} // namespace alloc
} // namespace hermes