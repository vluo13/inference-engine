// bench.cpp — basic GEMM benchmark: naive vs hermes::gemm6
//
// Build (adjust include/lib paths to your project):
//   clang++ -O3 -std=c++20 -Xpreprocessor -fopenmp \
//     -I/opt/homebrew/opt/libomp/include -L/opt/homebrew/opt/libomp/lib -lomp \
//     -I<your_project>/include \
//     bench.cpp <your_project>/build/libhermes.a -o bench
//
// If gemm6 isn't exposed in a header, just paste its declaration below or
// #include the header that declares it. Signature assumed:
//   void hermes::gemm6(const float* a, const float* b, float* out,
//                      size_t M, size_t K, size_t N);
//
// Run:
//   OMP_NUM_THREADS=8 ./bench
//   OMP_NUM_THREADS=1 ./bench

#include <cstdio>
#include <cstdlib>
#include <vector>
#include <chrono>
#include <algorithm>
#include <random>
#include <cmath>
#include <hermes/kernels.h>

// ---- Naive reference GEMM (row-major, C = A*B) ----
static void gemm_naive(const float* a, const float* b, float* out,
                       size_t M, size_t K, size_t N) {
    for (size_t i = 0; i < M; ++i)
        for (size_t j = 0; j < N; ++j) {
            float acc = 0.f;
            for (size_t k = 0; k < K; ++k)
                acc += a[i * K + k] * b[k * N + j];
            out[i * N + j] = acc;
        }
}

using Clock = std::chrono::steady_clock;

static double time_ms(const std::function<void()>& fn, int reps) {
    // warmup
    fn();
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        auto t0 = Clock::now();
        fn();
        auto t1 = Clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        best = std::min(best, ms);
    }
    return best;
}

static double gflops(size_t M, size_t K, size_t N, double ms) {
    double flop = 2.0 * (double)M * (double)N * (double)K;
    return flop / (ms * 1e-3) / 1e9;
}

int main() {
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.f, 1.f);

    size_t sizes[] = {256, 512, 1024};
    int reps = 5;

    printf("%-8s %-14s %-14s %-10s\n", "size", "naive GFLOP/s", "gemm6 GFLOP/s", "speedup");
    printf("---------------------------------------------------------\n");

    for (size_t n : sizes) {
        size_t M = n, K = n, N = n;
        std::vector<float> A(M * K), B(K * N), C1(M * N, 0.f), C2(M * N, 0.f);
        for (auto& x : A) x = dist(rng);
        for (auto& x : B) x = dist(rng);

        double naive_ms = time_ms([&]{ gemm_naive(A.data(), B.data(), C1.data(), M, K, N); }, reps);
        // gemm6 accumulates (+=) into out, so zero it each rep inside the lambda
        double gemm6_ms = time_ms([&]{
            std::fill(C2.begin(), C2.end(), 0.f);
            hermes::gemm6(A.data(), B.data(), C2.data(), M, K, N);
        }, reps);

        // sanity: compare a few entries
        double maxerr = 0.0;
        for (size_t i = 0; i < M * N; i += (M * N / 97 + 1))
            maxerr = std::max(maxerr, (double)std::fabs(C1[i] - C2[i]));

        double ng = gflops(M, K, N, naive_ms);
        double gg = gflops(M, K, N, gemm6_ms);
        printf("%-8zu %-14.2f %-14.2f %-10.2fx   (maxerr=%.2e)\n",
               n, ng, gg, ng > 0 ? gg / ng : 0.0, maxerr);
    }

    // ---- % of NEON peak (edit these for your chip) ----
    // peak = P_cores * 4 lanes * 2 (FMA) * clock_GHz
    // e.g. M-series Air: ~4 P-cores * 4 * 2 * ~3.2 GHz  (adjust!)
    double p_cores = 4, clock_ghz = 3.2;
    double peak = p_cores * 4 * 2 * clock_ghz;
    printf("\nApprox NEON FP32 peak (edit values in source): %.1f GFLOP/s\n", peak);
    printf("Divide your best gemm6 GFLOP/s above by this for %% of peak.\n");
    return 0;
}