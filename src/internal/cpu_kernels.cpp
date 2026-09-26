#include "internal/cpu_kernels.h"

#include <cmath>
#include <cassert>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <algorithm>
#ifdef __ARM_NEON
#include <arm_neon.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#include "hermes/Tensor.h"

namespace hermes {

namespace cpu {
    
Tensor gelu(const Tensor& a) {
    Tensor result {a.shape(), a.device()};
    size_t n = Tensor::numel(a.shape());
    constexpr float twoOverPi = 0.7978845608028654f;
    for (size_t i = 0; i < n; ++i) {
        float x = a.dataPtr()[i];
        result.dataPtr()[i] = 0.5 * x * (1.0 + std::tanh(twoOverPi * (x + 0.044715 * (x * x * x)) ));
    }
    return result;
}

/**
 * Apparetly can do this in two passes though
 * See:  https://github.com/karpathy/llm.c/blob/master/doc/layernorm/layernorm.md
 */
Tensor layerNorm(const Tensor& a, const Tensor& weight, const Tensor& bias, float eps) {
    if (!a.isContiguous()) {
        return layerNorm(a.contiguous(), weight, bias, eps);
    }
    
    size_t lastDim = a.shape().back();
    assert(lastDim == weight.shape()[0]);
    assert(weight.shape()[0] == bias.shape()[0]);
    
    size_t rows = Tensor::numel(a.shape()) / lastDim;
    Tensor result(a.shape(), a.device());
    std::memcpy(result.dataPtr(), a.dataPtr(), Tensor::numel(a.shape()) * sizeof(float));
    for (size_t i = 0; i < rows; ++i) {
        float sum = 0;
        for (size_t j = i * lastDim; j < (i + 1) * lastDim; ++j) {
            sum += result.dataPtr()[j];
        }

        float mean = sum / lastDim;
        for (size_t j = i * lastDim; j < (i + 1) * lastDim; ++j) {
            result.dataPtr()[j] -= mean;
        }
        
        float var = 0;
        for (size_t j = i * lastDim; j < (i + 1) * lastDim; ++j) {
            var += result.dataPtr()[j] * result.dataPtr()[j];
        }
        var /= lastDim;

        float rstd = std::sqrt(var + eps);
        for (size_t j = i * lastDim; j < (i + 1) * lastDim; ++j) {
            result.dataPtr()[j] /= rstd;
        }
        
        size_t currentOffset = i * lastDim;
        for (size_t j = i * lastDim; j < (i + 1) * lastDim; ++j) {
            result.dataPtr()[j] *= weight.dataPtr()[j - currentOffset];
            result.dataPtr()[j] += bias.dataPtr()[j - currentOffset];
        }
    }

    return result;
}

Tensor softmax(const Tensor& a) {
    if (!a.isContiguous()) {
        return softmax(a.contiguous());
    }
    
    size_t lastDim = a.shape().back();
    
    size_t rows = Tensor::numel(a.shape()) / lastDim;
    Tensor result(a.shape(), a.device());
    std::memcpy(result.dataPtr(), a.dataPtr(), Tensor::numel(a.shape()) * sizeof(float));
    for (size_t i = 0; i < rows; ++i) {
        float maxVal = -std::numeric_limits<float>::infinity();
        for (size_t j = i * lastDim; j < (i + 1) * lastDim; ++j) {
            maxVal = std::max(maxVal, result.dataPtr()[j]);
        }

        float sum = 0;
        for (size_t j = i * lastDim; j < (i + 1) * lastDim; ++j) {
            result.dataPtr()[j] = std::expf(result.dataPtr()[j] - maxVal);
            sum += result.dataPtr()[j];
        }

        for (size_t j = i * lastDim; j < (i + 1) * lastDim; ++j) {
            result.dataPtr()[j] /= sum;
        }
    }

    return result;
}

/**
 * Matmul along the last two dims
 */
void gemm(const float* a, const float* b, float* out, size_t M, size_t K, size_t N){
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = 0; j < N; ++j) {
            for (size_t k = 0; k < K; ++k) {
                out[i*N + j] += a[i*K + k] * b[k*N + j];
            }
        }
    }
}

/**
 * register blocking
 * allows us to avoid the compares and branch from the loop(cmp and jump) from the outer loops
 * unrolling also allows us to absorb adds into ldr, we get add ldr ldr ldr... instead of
 * add ldr add ldr add ldr..., these get folded into ldr instead of having to increment idxyeah 
 * 
 * we need to load a block of outs into a register and then accumuilate into those in parallel 
 * 
 * Can't accumiulate into out directly or else it will add into memory address and not register if it isn't proven safe, register promotion
 * 
 * Also with pointers, compiler can't guarante that writes to out don't invalidate stuff stored in registers for a and b
 * so a and b registers would be reloaded each time, loclas prevent that
 * 
 * restirct is not enough because compiler needs to guarantee that nothing reads from out before its written out from the register
 * 
 * maybe add restrict though to give compimler more flexibility in reordering, so it knows it can reorder writes to out of current tile
 * with loads of a and b in the next
 * 
 * https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_revision.pdf
 * https://github.com/flame/blislab/tree/master/step0
 * https://www.cs.utexas.edu/~flame/pubs/GotoTOMS_revision.pdf
 * https://dl.acm.org/doi/epdf/10.1145/2764454
 */
void gemm2(const float* a, const float* b, float* out, size_t M, size_t K, size_t N) {
    for (size_t i = 0; i+4 <= M; i += 4) {
        for (size_t j = 0; j+4 <= N; j += 4) {
            float c00=0, c01=0, c02=0, c03=0;
            float c10=0, c11=0, c12=0, c13=0;
            float c20=0, c21=0, c22=0, c23=0;
            float c30=0, c31=0, c32=0, c33=0;

            for (size_t k = 0; k < K; ++k) {
                float a0 = a[i*K + k];
                float a1 = a[(i+1)*K + k];
                float a2 = a[(i+2)*K + k];
                float a3 = a[(i+3)*K + k];
                float b0 = b[k*N + j];
                float b1 = b[k*N + (j+1)];
                float b2 = b[k*N + (j+2)];
                float b3 = b[k*N + (j+3)];

                c00 += a0*b0; c01 += a0*b1; c02 += a0*b2; c03 += a0*b3;
                c10 += a1*b0; c11 += a1*b1; c12 += a1*b2; c13 += a1*b3;
                c20 += a2*b0; c21 += a2*b1; c22 += a2*b2; c23 += a2*b3;
                c30 += a3*b0; c31 += a3*b1; c32 += a3*b2; c33 += a3*b3;
            }

            out[i*N + j]     = c00; out[i*N + (j+1)]     = c01; out[i*N + (j+2)]     = c02; out[i*N + (j+3)]     = c03;
            out[(i+1)*N + j] = c10; out[(i+1)*N + (j+1)] = c11; out[(i+1)*N + (j+2)] = c12; out[(i+1)*N + (j+3)] = c13;
            out[(i+2)*N + j] = c20; out[(i+2)*N + (j+1)] = c21; out[(i+2)*N + (j+2)] = c22; out[(i+2)*N + (j+3)] = c23;
            out[(i+3)*N + j] = c30; out[(i+3)*N + (j+1)] = c31; out[(i+3)*N + (j+2)] = c32; out[(i+3)*N + (j+3)] = c33;
        }
    }
}

/**
 * naive cache blocking
 * 
 * Not good because of access pattern of bkj's
 */
void gemm3(const float* a, const float* b, float* out, size_t M, size_t K, size_t N) {
    for (size_t ic = 0; ic + 32 <= M; ic += 32) {
        for (size_t jc = 0; jc + 32 <= N; jc += 32) {
            // block Cij is sum over Aik * Bkj
            // out is Cij, 
            // need another loop over K to do all the block mults
            float* cij = out + (ic * N) + jc; // top left corner of the block we accum into
            for (size_t pc = 0; pc + 32 <= K; pc += 32) {
                const float* aik = a + (ic * K) + pc; // whattop left corner of the block in A
                const float* bkj = b + (pc * N) + jc; // top left corner of the block in B

                for (size_t i = 0; i+4 <= 32; i += 4) {
                    for (size_t j = 0; j+4 <= 32; j += 4) {
                        float c00=0, c01=0, c02=0, c03=0;
                        float c10=0, c11=0, c12=0, c13=0;
                        float c20=0, c21=0, c22=0, c23=0;
                        float c30=0, c31=0, c32=0, c33=0;

                        for (size_t k = 0; k < 32; ++k) {
                            float a0 = aik[i*K + k];
                            float a1 = aik[(i+1)*K + k];
                            float a2 = aik[(i+2)*K + k];
                            float a3 = aik[(i+3)*K + k];
                            float b0 = bkj[k*N + j];
                            float b1 = bkj[k*N + (j+1)];
                            float b2 = bkj[k*N + (j+2)];
                            float b3 = bkj[k*N + (j+3)];

                            c00 += a0*b0; c01 += a0*b1; c02 += a0*b2; c03 += a0*b3;
                            c10 += a1*b0; c11 += a1*b1; c12 += a1*b2; c13 += a1*b3;
                            c20 += a2*b0; c21 += a2*b1; c22 += a2*b2; c23 += a2*b3;
                            c30 += a3*b0; c31 += a3*b1; c32 += a3*b2; c33 += a3*b3;
                        }
                        
                        // write these out
                        cij[i*N + j]     += c00; cij[i*N + (j+1)]     += c01; cij[i*N + (j+2)]     += c02; cij[i*N + (j+3)]     += c03;
                        cij[(i+1)*N + j] += c10; cij[(i+1)*N + (j+1)] += c11; cij[(i+1)*N + (j+2)] += c12; cij[(i+1)*N + (j+3)] += c13;
                        cij[(i+2)*N + j] += c20; cij[(i+2)*N + (j+1)] += c21; cij[(i+2)*N + (j+2)] += c22; cij[(i+2)*N + (j+3)] += c23;
                        cij[(i+3)*N + j] += c30; cij[(i+3)*N + (j+1)] += c31; cij[(i+3)*N + (j+2)] += c32; cij[(i+3)*N + (j+3)] += c33;
                    }
                }
            }
        }
    }
}

/**
 * packing + vectorization
 * 
 * goto inequality demonstrates that with sufficient register tile size, we are compute bound regardless of whether A is in L1 or L2
 * A block is large enough so that it is in L2, doesnt fit in L1. Based on algorithm, we only work on a small part of A at some time
 * while the rest is in L2. Due to temporal, B and C get referenced a lot so they stay in L1
 * 
 * 
 */
void gemm4(const float* a, const float* b, float* out, size_t M, size_t K, size_t N) {
    size_t mc = 256;
    size_t kc = 256;
    size_t nc = 256;
    size_t nr = 4;
    size_t mr = 4;
    float* cBound = out + (M * N);
    float* bPack = new float[kc * nc];
    float* aPack = new float[mc * kc];
    for (size_t jc = 0; jc + nc <= N; jc += nc) {
        for (size_t pc = 0; pc + kc <= K; pc += kc) {
            // pack b
            // columns are jc to jc + nc - 1
            // rows are pc to pc + kc - 1
            // how do you pack this ho
            const float* bBlock = b + (pc * N)+ jc;
            size_t dst = 0;
            for (size_t jr = 0; jr + nr <= nc; jr += nr) {
                for (size_t kr = 0; kr < kc; ++kr) {
                    for (size_t l = 0; l < nr; ++l) {
                        bPack[dst++] = bBlock[jr + (kr * N) + l];
                    }
                }
            }

            for (size_t ic = 0; ic + mc <= M; ic += mc) {
                // pack stuff into a
                // rows are ic to ic + mc - 1
                // columns are pc to pc + kc - 1
                // how do you pack this ho
                const float* aBlock = a + (pc) + (ic * K);
                dst = 0;
                for (size_t ir = 0; ir + mr <= mc; ir += mr) {
                    for (size_t kr = 0; kr < kc; ++kr) {
                        for (size_t l = 0; l < mr; ++l) {
                            aPack[dst++] = aBlock[ir * K + kr + (l * K)];
                        }
                    }
                }

                for (size_t jr = 0; jr + nr <= nc; jr += nr) {
                    for (size_t ir = 0; ir + mr <= mc; ir += mr) {
                        float c00=0, c01=0, c02=0, c03=0;
                        float c10=0, c11=0, c12=0, c13=0;
                        float c20=0, c21=0, c22=0, c23=0;
                        float c30=0, c31=0, c32=0, c33=0;
                        for (size_t kr = 0; kr < kc; ++kr) {
                            float a0 = aPack[ir * kc + kr * mr]; // ir indexes into the row block, kr goes across
                            float a1 = aPack[ir * kc + kr * mr + 1];
                            float a2 = aPack[ir * kc + kr * mr + 2];
                            float a3 = aPack[ir * kc + kr * mr + 3];
                            float b0 = bPack[jr * kc + kr * nr]; // jr indexes into the B column
                            float b1 = bPack[jr * kc + kr * nr + 1];
                            float b2 = bPack[jr * kc + kr * nr + 2];
                            float b3 = bPack[jr * kc + kr * nr + 3];

                            c00 += a0*b0; c01 += a0*b1; c02 += a0*b2; c03 += a0*b3;
                            c10 += a1*b0; c11 += a1*b1; c12 += a1*b2; c13 += a1*b3;
                            c20 += a2*b0; c21 += a2*b1; c22 += a2*b2; c23 += a2*b3;
                            c30 += a3*b0; c31 += a3*b1; c32 += a3*b2; c33 += a3*b3;
                        }
                        // write these out
                        float* Cj = out + jc;
                        float* Ci = Cj + ic * N;
                        float* cij = Ci + ir * N + jr;
                        size_t bound = static_cast<size_t>(cBound - cij);
                        cij[std::min(0*N + 0, bound)]   += c00; cij[std::min(0*N + (1), bound)] += c01; cij[std::min(0*N + (2), bound)]     += c02; cij[std::min(0*N + (3), bound)]   += c03;
                        cij[std::min((1)*N + 0, bound)] += c10; cij[std::min((1)*N + (1), bound)] += c11; cij[std::min((1)*N + (2), bound)] += c12; cij[std::min((1)*N + (3), bound)] += c13;
                        cij[std::min((2)*N + 0, bound)] += c20; cij[std::min((2)*N + (1), bound)] += c21; cij[std::min((2)*N + (2), bound)] += c22; cij[std::min((2)*N + (3), bound)] += c23;
                        cij[std::min((3)*N + 0, bound)] += c30; cij[std::min((3)*N + (1), bound)] += c31; cij[std::min((3)*N + (2), bound)] += c32; cij[std::min((3)*N + (3), bound)] += c33;
                    }
                }
            }
        }
    }
    delete[] aPack;
    delete[] bPack;
}

/**
 * General shapes
 */
void gemm5(const float* a, const float* b, float* out, size_t M, size_t K, size_t N) {
    size_t mc = std::min<size_t>(256, M);
    size_t kc = std::min<size_t>(256, K);
    size_t nc = std::min<size_t>(256, N);
    size_t nr = 4;
    size_t mr = 4;
    float* bPack = new float[((nc + nr - 1) / nr) * nr * kc]; // round up to the next multiple, packing pads to nr
    float* aPack = new float[((mc + mr - 1) / mr) * mr * kc]; // round up to the next multiple, packing pads to mr
    for (size_t jc = 0; jc < N; jc += nc) {
        for (size_t pc = 0; pc < K; pc += kc) {
            // pack b
            // columns are jc to jc + nc - 1
            // rows are pc to pc + kc - 1
            // how do you pack this ho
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
                // how do you pack this ho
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

                for (size_t jr = 0; jr < nc; jr += nr) {
                    for (size_t ir = 0; ir < mc; ir += mr) {
                        float c00=0, c01=0, c02=0, c03=0;
                        float c10=0, c11=0, c12=0, c13=0;
                        float c20=0, c21=0, c22=0, c23=0;
                        float c30=0, c31=0, c32=0, c33=0;
                        for (size_t kr = 0; kr < kc; ++kr) {
                            float a0 = aPack[ir * kc + kr * mr]; // ir indexes into the row block, kr goes across
                            float a1 = aPack[ir * kc + kr * mr + 1];
                            float a2 = aPack[ir * kc + kr * mr + 2];
                            float a3 = aPack[ir * kc + kr * mr + 3];
                            float b0 = bPack[jr * kc + kr * nr]; // jr indexes into the B column
                            float b1 = bPack[jr * kc + kr * nr + 1];
                            float b2 = bPack[jr * kc + kr * nr + 2];
                            float b3 = bPack[jr * kc + kr * nr + 3];

                            c00 += a0*b0; c01 += a0*b1; c02 += a0*b2; c03 += a0*b3;
                            c10 += a1*b0; c11 += a1*b1; c12 += a1*b2; c13 += a1*b3;
                            c20 += a2*b0; c21 += a2*b1; c22 += a2*b2; c23 += a2*b3;
                            c30 += a3*b0; c31 += a3*b1; c32 += a3*b2; c33 += a3*b3;
                        }
                        // write these out
                        out[std::min(M-1, ic + ir + 0)*N + std::min(N-1, jc + jr + 0)] += c00; out[std::min(M-1, ic + ir + 0)*N + std::min(N-1, jc + jr + 1)] += c01; out[std::min(M-1, ic + ir + 0)*N + std::min(N-1, jc + jr + 2)] += c02; out[std::min(M-1, ic + ir + 0)*N + std::min(N-1, jc + jr + 3)] += c03;
                        out[std::min(M-1, ic + ir + 1)*N + std::min(N-1, jc + jr + 0)] += c10; out[std::min(M-1, ic + ir + 1)*N + std::min(N-1, jc + jr + 1)] += c11; out[std::min(M-1, ic + ir + 1)*N + std::min(N-1, jc + jr + 2)] += c12; out[std::min(M-1, ic + ir + 1)*N + std::min(N-1, jc + jr + 3)] += c13;
                        out[std::min(M-1, ic + ir + 2)*N + std::min(N-1, jc + jr + 0)] += c20; out[std::min(M-1, ic + ir + 2)*N + std::min(N-1, jc + jr + 1)] += c21; out[std::min(M-1, ic + ir + 2)*N + std::min(N-1, jc + jr + 2)] += c22; out[std::min(M-1, ic + ir + 2)*N + std::min(N-1, jc + jr + 3)] += c23;
                        out[std::min(M-1, ic + ir + 3)*N + std::min(N-1, jc + jr + 0)] += c30; out[std::min(M-1, ic + ir + 3)*N + std::min(N-1, jc + jr + 1)] += c31; out[std::min(M-1, ic + ir + 3)*N + std::min(N-1, jc + jr + 2)] += c32; out[std::min(M-1, ic + ir + 3)*N + std::min(N-1, jc + jr + 3)] += c33;
                    }
                }
            }
        }
    }
    delete[] aPack;
    delete[] bPack;
}


#ifdef __ARM_NEON
/**
 * Vectorization + threading
 */
void gemm6(const float* a, const float* b, float* out, size_t M, size_t K, size_t N) {
    size_t mc = std::max<size_t>(256, M);
    size_t kc = std::max<size_t>(256, K);
    size_t nc = std::max<size_t>(256, N);
    size_t nr = 4;
    size_t mr = 4;
    float* bPack = new float[((nc + nr - 1) / nr) * nr * kc]; // round up to the next multiple, guarantees that bPack size is a multiple of nr
    float* aPack = new float[((mc + mr - 1) / mr) * mr * kc]; // guarantees a multiple of mr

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
                        float32x4_t c0 = vmovq_n_f32(0.f);
                        float32x4_t c1 = vmovq_n_f32(0.f);
                        float32x4_t c2 = vmovq_n_f32(0.f);
                        float32x4_t c3 = vmovq_n_f32(0.f);
                        for (size_t kr = 0; kr < kc; ++kr) {
                            float32x4_t aCol = vld1q_f32(aPack + (ir * kc + kr * mr)); // ir indexes into the row block, kr goes across
                            float32x4_t bRow = vld1q_f32(bPack + (jr * kc + kr * nr));  // jr indexes into the B column

                            c0 = vfmaq_laneq_f32(c0, aCol, bRow, 0);
                            c1 = vfmaq_laneq_f32(c1, aCol, bRow, 1);
                            c2 = vfmaq_laneq_f32(c2, aCol, bRow, 2);
                            c3 = vfmaq_laneq_f32(c3, aCol, bRow, 3);
                        }
                        // write these out
                        float cij[4][4];
                        vst1q_f32(cij[0], c0); 
                        vst1q_f32(cij[1], c1); 
                        vst1q_f32(cij[2], c2); 
                        vst1q_f32(cij[3], c3); 

                        for (size_t j = 0; j < 4; ++j) {
                            for (size_t i = 0; i < 4; ++i) {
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
    delete[] aPack;
    delete[] bPack;
}


/**
 * Larger register tile
 * 
 * Additional optimization to skip microkernel for padded values
 * Also can improve packing by vectorizing + packing
 */
void gemm7(const float* a, const float* b, float* out, size_t M, size_t K, size_t N) {
    size_t mc = std::min<size_t>(256, M);
    size_t kc = std::min<size_t>(256, K);
    size_t nc = std::min<size_t>(256, N);
    constexpr size_t nr = 8;
    constexpr size_t mr = 8;
    float* bPack = new float[((nc + nr - 1) / nr) * nr * kc]; // round up to the next multiple, guarantees that bPack size is a multiple of nr
    float* aPack = new float[((mc + mr - 1) / mr) * mr * kc]; // guarantees a multiple of mr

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
    delete[] aPack;
    delete[] bPack;
}
#endif // __ARM_NEON

namespace {

/**
 * Fastest gemm available on this target, gemm7 needs NEON so other targets use gemm5
 */
void gemmBest(const float* a, const float* b, float* out, size_t M, size_t K, size_t N) {
#ifdef __ARM_NEON
    gemm7(a, b, out, M, K, N);
#else
    gemm5(a, b, out, M, K, N);
#endif
}

} // namespace anon

Tensor matmul(const Tensor& a, const Tensor& b) {
    if (a.shape().size() != 2 || b.shape().size() != 2) {
        throw std::runtime_error("Tensors are not 2D");
    }
    if (a.shape()[1] != b.shape()[0]) {
        throw std::runtime_error("Tensors are incompatible for matmul");
    }

    std::vector<size_t> resultShape = a.shape();
    resultShape.back() = b.shape().back();
    Tensor result = Tensor::zeros(resultShape, a.device());
    Tensor ac = a.contiguous();
    Tensor bc = b.contiguous();
    gemmBest(ac.dataPtr(), bc.dataPtr(), result.dataPtr(), resultShape[0], ac.shape()[1], resultShape[1]);
    return result;
}

/**
 * Matmul along the last two dims
 */
Tensor bmm(const Tensor& a, const Tensor& b) {
    size_t ndims = a.shape().size();
    if (ndims < 2) {
        throw std::runtime_error("Tensors do not have enough dimensions");
    }
    if (ndims != b.shape().size()) {
        throw std::runtime_error("Number of dimensions is not equal");
    }
    for (size_t i = 0; i < ndims-2; ++i) {
        if (a.shape()[i] != b.shape()[i]) {
            throw std::runtime_error("Leading dimensions are not equal");
        }
    }
    if (a.shape()[ndims-1] != b.shape()[ndims-2]) {
        throw std::runtime_error("Tensors are incompatible for matmul");
    }

    std::vector<size_t> resultShape = a.shape();
    resultShape.back() = b.shape().back();
    Tensor result = Tensor::zeros(resultShape, a.device());
    Tensor ac = a.contiguous();
    Tensor bc = b.contiguous();

    size_t M = ac.shape()[ndims-2];
    size_t K = ac.shape().back();
    size_t N = bc.shape().back();
    size_t aElems = M * K;
    size_t bElems = K * N;
    size_t outElems = M * N;
    size_t matrices = Tensor::numel(resultShape) / outElems;
    for (size_t i = 0; i < matrices; ++i) {
        size_t aOffset = i * aElems;
        size_t bOffset = i * bElems;
        size_t resultOffset = i * outElems;
        gemmBest(ac.dataPtr() + aOffset, bc.dataPtr() + bOffset, result.dataPtr() + resultOffset, M, K, N);
    }
    
    return result;
}

} // namespace cpu
} // namespace hermes