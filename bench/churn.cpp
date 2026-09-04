// churn.cpp — shows how freeing large vs small blocks affects page faults.
//
// Build:  clang++ -O2 -std=c++20 churn.cpp -o churn
// Run:    /usr/bin/time -l ./churn <bytes> <iterations> [reuse]
//
// Compare the "page reclaims" (minor faults) line across runs:
//   ./churn 16384 1000           small block, freed every iteration
//   ./churn 8388608 1000         large block, freed every iteration
//   ./churn 8388608 1000 reuse   large block, allocated once and reused

#include <cstdio>
#include <cstdlib>
#include <cstring>

static volatile unsigned char sink;

// Write every byte so every page is actually touched (and faulted in if unmapped).
static void touch(unsigned char* p, size_t bytes, int iteration) {
    std::memset(p, iteration & 0xff, bytes);
    sink = p[bytes - 1];  // use the result so the compiler can't drop the work
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <bytes> <iterations> [reuse]\n", argv[0]);
        return 1;
    }

    size_t bytes = std::strtoull(argv[1], nullptr, 10);
    int iterations = std::atoi(argv[2]);
    bool reuse = argc > 3 && std::strcmp(argv[3], "reuse") == 0;

    if (reuse) {
        auto* p = static_cast<unsigned char*>(std::malloc(bytes));
        for (int i = 0; i < iterations; ++i) {
            touch(p, bytes, i);
        }
        std::free(p);
    }
    else {
        for (int i = 0; i < iterations; ++i) {
            auto* p = static_cast<unsigned char*>(std::malloc(bytes + i * 3072));
            touch(p, bytes + i * 3072, i);
            std::free(p);
        }
    }

    std::printf("%zu bytes x %d iterations (%s)\n", bytes, iterations, reuse ? "reuse" : "malloc/free each time");
    return 0;
}