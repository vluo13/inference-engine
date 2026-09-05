#include "internal/utils.h"

#include <vector>
#include <fstream>
#include <iostream>
#include <string>
#include <memory>

#include "hermes/Tensor.h"

namespace hermes {

void incrementOdometer(std::vector<size_t>& indices, const std::vector<size_t>& shape, size_t ndim) {
    ++indices[ndim - 1];
    size_t cur = ndim - 1;
    while (indices[cur] == shape[cur]) {
        indices[cur] = 0;
        cur--; 
        ++indices[cur];
    }
}

void checkSameDevice(const Tensor& a, const Tensor& b, std::string_view op) {
    if (a.device() != b.device()) {
        throw std::runtime_error(std::string(op) + ": tensors are on different devices");
    }
}

}