#ifndef HERMES_UTILS_H
#define HERMES_UTILS_H

#include "hermes/Tensor.h"

#include <vector>
#include <string_view>

namespace hermes {

void incrementOdometer(std::vector<size_t>& indices, const std::vector<size_t>& shape, size_t ndim);
Tensor embedding(const Tensor& x, const Tensor& table);
void checkSameDevice(const Tensor& a, const Tensor& b, std::string_view op);

}

#endif