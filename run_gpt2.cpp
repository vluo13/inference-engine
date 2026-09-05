#include <iostream>
#include <chrono>

#include "hermes/model.h"
#include "hermes/DeviceType.h"

int main() {
    hermes::GPT2 model = hermes::GPT2::load("/Users/vincentluo/projects/inference-engine/weights/weights.bin", hermes::DeviceType::METAL); // /Users/admin/Desktop/inference-engine/weights/weights.bin
    std::vector<int> tokens {15496, 11, 314, 1101, 257, 3303, 2746, 11};
    auto t0 = std::chrono::steady_clock::now();
    model.generate(tokens, 100);
    auto t1 = std::chrono::steady_clock::now();
    // std::cout << std::endl;
    // model.generate(tokens, 100, false);
    // auto t2 = std::chrono::steady_clock::now();
    auto cached_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t1 - t0).count();
    // auto uncached_ms = std::chrono::duration_cast<std::chrono::milliseconds>(t2 - t1).count();
    std::cout << "cached:   " << cached_ms << " ms\n";
    // std::cout << "uncached: " << uncached_ms << " ms\n";
    return 0;
}