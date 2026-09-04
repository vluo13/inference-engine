#include "Backend.h"

#include "hermes/DeviceType.h"

namespace hermes {

namespace backend {

Backend& get(DeviceType device) {
    if (device == DeviceType::CPU) {
        return cpu();
    }
    else if (device == DeviceType::METAL) {
        return metal();
    }
}

} // namespace alloc
} // namespace hermes