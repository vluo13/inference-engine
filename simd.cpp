#include <arm_neon.h>
#include <iostream>

int main() {
    float32x4_t v1 = { 1.0, 2.0, 3.0, 4.0 }, v2 = { 1.0, 2.0, 3.0, 4.0 };
    float32x4_t prod = vmulq_f32(v1, v2);
    float values[4];
    vst1q_f32(values, prod);
    for (int i = 0; i < 4; ++i) {
        std::cout << values[i] << " ";
    }
}