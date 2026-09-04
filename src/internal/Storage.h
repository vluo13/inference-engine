#ifndef HERMES_STORAGE_H
#define HERMES_STORAGE_H

#include "hermes/DeviceType.h"

#include "Allocator.h"

namespace hermes {

    struct Storage {
        float* data;
        void* ctx;
        Allocator* allocator;
        DeviceType device;

        ~Storage();
    };

} // namespace hermes

#endif