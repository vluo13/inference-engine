// bench.cpp — self-contained GEMM benchmark: naive vs 7 (ARM NEON)
//
// Build (with OpenMP, Homebrew libomp):
//   clang++ -O3 -std=c++20 -Xpreprocessor -fopenmp \
//     -I/opt/homebrew/opt/libomp/include -L/opt/homebrew/opt/libomp/lib -lomp \
//     bench/gemm_bench.cpp -o gemm_bench
//
// Build (no OpenMP, single-threaded):
//   clang++ -O3 -std=c++20 bench.cpp -o bench
//
// Run:
//   OMP_NUM_THREADS=8 ./gemm_bench
//   OMP_NUM_THREADS=1 ./gemm_bench

#include <arm_neon.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <random>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

// C += A * B, row-major. A: MxK, B: KxN, C: MxN.
// aPack/bPack are caller-allocated workspaces so allocation stays out of the timed region.
void gemm7(const float* a, const float* b, float* out, size_t M, size_t K, size_t N, float* aPack, float* bPack) {
    size_t mc = std::min<size_t>(1024, M);
    size_t kc = std::min<size_t>(1024, K);
    size_t nc = std::min<size_t>(1024, N);
    constexpr size_t nr = 8;
    constexpr size_t mr = 8;

    for (size_t jc = 0; jc < N; jc += nc) {
        for (size_t pc = 0; pc < K; pc += kc) {
            // pack b
            // columns are jc to jc + nc - 1
            // rows are pc to pc + kc - 1
            // how do you pack this
            const float* bBlock = b + (pc * N) + jc;
            size_t dst = 0;
            for (size_t jr = 0; jr < nc; jr += nr) {
                for (size_t kr = 0; kr < kc; ++kr) {
                    for (size_t l = 0; l < nr; ++l) {
                        if (jr + l + jc < N && kr + pc < K) {
                            bPack[dst++] = bBlock[jr + (kr * N) + l];
                        }
                        else {
                            bPack[dst++] = 0.f;
                        }
                    }
                }
            }

            for (size_t ic = 0; ic < M; ic += mc) {
                // pack stuff into a
                // rows are ic to ic + mc - 1
                // columns are pc to pc + kc - 1
                // how do you pack this
                const float* aBlock = a + (pc) + (ic * K);
                dst = 0;
                for (size_t ir = 0; ir < mc; ir += mr) {
                    for (size_t kr = 0; kr < kc; ++kr) {
                        for (size_t l = 0; l < mr; ++l) {
                            if (pc + kr < K && ir + l + ic < M) {
                                aPack[dst++] = aBlock[ir * K + kr + (l * K)];
                            }
                            else {
                                aPack[dst++] = 0.f;
                            }
                        }
                    }
                }
                
                #pragma omp parallel for collapse(2)
                for (size_t jr = 0; jr < nc; jr += nr) {
                    for (size_t ir = 0; ir < mc; ir += mr) {
                        // each two is a col of the outer product
                        float32x4_t c0 = vmovq_n_f32(0.f);
                        float32x4_t c1 = vmovq_n_f32(0.f);
                        float32x4_t c2 = vmovq_n_f32(0.f);
                        float32x4_t c3 = vmovq_n_f32(0.f);
                        float32x4_t c4 = vmovq_n_f32(0.f);
                        float32x4_t c5 = vmovq_n_f32(0.f);
                        float32x4_t c6 = vmovq_n_f32(0.f);
                        float32x4_t c7 = vmovq_n_f32(0.f);
                        float32x4_t c8 = vmovq_n_f32(0.f);
                        float32x4_t c9 = vmovq_n_f32(0.f);
                        float32x4_t c10 = vmovq_n_f32(0.f);
                        float32x4_t c11 = vmovq_n_f32(0.f);
                        float32x4_t c12 = vmovq_n_f32(0.f);
                        float32x4_t c13 = vmovq_n_f32(0.f);
                        float32x4_t c14 = vmovq_n_f32(0.f);
                        float32x4_t c15 = vmovq_n_f32(0.f);

                        for (size_t kr = 0; kr < kc; ++kr) {
                            float32x4_t aCol1 = vld1q_f32(aPack + (ir * kc + kr * mr)); // ir indexes into the row block, kr goes across
                            float32x4_t aCol2 = vld1q_f32(aPack + (ir * kc + kr * mr) + 4); // + 4 to get the next few floats
                            float32x4_t bRow1 = vld1q_f32(bPack + (jr * kc + kr * nr));  // jr indexes into the B column
                            float32x4_t bRow2 = vld1q_f32(bPack + (jr * kc + kr * nr) + 4);  // + 4 for the next 4

                            c0 = vfmaq_laneq_f32(c0, aCol1, bRow1, 0);
                            c1 = vfmaq_laneq_f32(c1, aCol2, bRow1, 0);
                            c2 = vfmaq_laneq_f32(c2, aCol1, bRow1, 1);
                            c3 = vfmaq_laneq_f32(c3, aCol2, bRow1, 1);
                            c4 = vfmaq_laneq_f32(c4, aCol1, bRow1, 2);
                            c5 = vfmaq_laneq_f32(c5, aCol2, bRow1, 2);
                            c6 = vfmaq_laneq_f32(c6, aCol1, bRow1, 3);
                            c7 = vfmaq_laneq_f32(c7, aCol2, bRow1, 3);
                            c8 = vfmaq_laneq_f32(c8, aCol1, bRow2, 0);
                            c9 = vfmaq_laneq_f32(c9, aCol2, bRow2, 0);
                            c10 = vfmaq_laneq_f32(c10, aCol1, bRow2, 1);
                            c11 = vfmaq_laneq_f32(c11, aCol2, bRow2, 1);
                            c12 = vfmaq_laneq_f32(c12, aCol1, bRow2, 2);
                            c13 = vfmaq_laneq_f32(c13, aCol2, bRow2, 2);
                            c14 = vfmaq_laneq_f32(c14, aCol1, bRow2, 3);
                            c15 = vfmaq_laneq_f32(c15, aCol2, bRow2, 3);
                        }

                        // write these out
                        float cij[nr][mr];
                        vst1q_f32(cij[0], c0); 
                        vst1q_f32(cij[0] + 4, c1); 
                        vst1q_f32(cij[1], c2); 
                        vst1q_f32(cij[1] + 4, c3); 
                        vst1q_f32(cij[2], c4); 
                        vst1q_f32(cij[2] + 4, c5); 
                        vst1q_f32(cij[3], c6); 
                        vst1q_f32(cij[3] + 4, c7); 
                        vst1q_f32(cij[4], c8); 
                        vst1q_f32(cij[4] + 4, c9); 
                        vst1q_f32(cij[5], c10); 
                        vst1q_f32(cij[5] + 4, c11); 
                        vst1q_f32(cij[6], c12); 
                        vst1q_f32(cij[6] + 4, c13); 
                        vst1q_f32(cij[7], c14); 
                        vst1q_f32(cij[7] + 4, c15); 

                        for (size_t j = 0; j < nr; ++j) {
                            for (size_t i = 0; i < mr; ++i) {
                                if (ic + ir + i < M && jc + jr + j < N) {
                                    out[(ic + ir + i) * N + (jc + jr + j)] += cij[j][i];
                                }
                            }
                        } 
                    }
                }
            }
        }
    }

}

// ---- Naive reference GEMM (row-major, C = A*B) ----
static void gemm_naive(const float* a, const float* b, float* out,
                       size_t M, size_t K, size_t N) {
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            float acc = 0.f;
            for (size_t k = 0; k < K; ++k) {
                acc += a[i * K + k] * b[k * N + j];
            }
            out[i * N + j] = acc;
        }
    }
}

using Clock = std::chrono::steady_clock;

// setup (optional) runs before every call to fn, outside the timed region.
static double time_ms(const std::function<void()>& fn, int reps,
                      const std::function<void()>& setup = nullptr) {
    if (setup) setup();
    fn(); // warmup
    double best = 1e30;
    for (int r = 0; r < reps; ++r) {
        if (setup) setup();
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

#ifdef _OPENMP
    printf("OpenMP threads: %d\n\n", omp_get_max_threads());
#else
    printf("OpenMP disabled (single-threaded)\n\n");
#endif

    size_t sizes[] = {128, 256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096};
    int reps = 5;

    printf("%-8s %-14s %-14s %-10s\n", "size", "naive GFLOP/s", "7 GFLOP/s", "speedup");
    printf("---------------------------------------------------------\n");

    for (size_t n : sizes) {
        size_t M = n, K = n, N = n;
        std::vector<float> A(M * K), B(K * N), C1(M * N, 0.f), C2(M * N, 0.f);
        for (auto& x : A) {
            x = dist(rng);
        }
        for (auto& x : B) {
            x = dist(rng);
        }

        // Same sizes gemm7 used to allocate internally, now allocated outside the timed region
        size_t mc = std::min<size_t>(1024, M);
        size_t kc = std::min<size_t>(1024, K);
        size_t nc = std::min<size_t>(1024, N);
        size_t nr = 8;
        size_t mr = 8;
        std::vector<float> bPack(((nc + nr - 1) / nr) * nr * kc);
        std::vector<float> aPack(((mc + mr - 1) / mr) * mr * kc);

        double naive_ms = time_ms([&] {
            gemm_naive(A.data(), B.data(), C1.data(), M, K, N);
        }, reps);

        // gemm7 accumulates (+=), so zero output before each rep (untimed)
        double gemm7_ms = time_ms([&] {
            gemm7(A.data(), B.data(), C2.data(), M, K, N, aPack.data(), bPack.data());
        }, reps, [&] {
            std::fill(C2.begin(), C2.end(), 0.f);
        });

        double maxerr = 0.0;
        for (size_t i = 0; i < M * N; ++i) {
            maxerr = std::max(maxerr, (double)std::fabs(C1[i] - C2[i]));
        }

        double ng = gflops(M, K, N, naive_ms);
        double gg = gflops(M, K, N, gemm7_ms);
        printf("%-8zu %-14.2f %-14.2f %-10.2fx   (maxerr=%.2e)\n",
               n, ng, gg, ng > 0 ? gg / ng : 0.0, maxerr);
    }

    // peak = P_cores * 4 lanes * 2 (FMA) * clock_GHz — edit for your chip
    double p_cores = 4, fma_pipes = 4, clock_ghz = 3.2;   // set clock for your chip
    double peak = p_cores * fma_pipes * 4 * 2 * clock_ghz;
    printf("\nApprox NEON FP32 peak (P-cores only): %.1f GFLOP/s\n", peak);
    printf("Divide best gemm7 GFLOP/s by this for %% of peak.\n");
    return 0;
}