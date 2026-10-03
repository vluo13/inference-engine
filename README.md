# hermes

GPT-2 (124M) inference engine in C++20. Runs on CPU, Metal and CUDA.

I wrote this to learn how inference works under the hood, so there's no PyTorch or BLAS in the engine. The one exception is Metal, which uses MPS for matmul and softmax.

## What's in it

- Tensor library with strided views, so slice and transpose don't copy
- Each op gets dispatched to a backend based on the tensor's device
- KV cache, preallocated for the max sequence length
- CPU GEMM with packing, register tiling, NEON and OpenMP
- Caching allocator for CUDA. Similar to the one in PyTorch: small and big pools, split blocks when allocating, merge neighbors when freeing
- Separate CUDA matmul for when there is only one row to optimize decode

## Speed

FP32, greedy, 8 token prompt and 92 new tokens. CPU and Metal are on an M1, CUDA is an RTX 4070 Laptop:

| | tok/s |
|---|---|
| CPU | 6 |
| Metal (MPS) | 17 |
| CUDA, naive kernels | 87 |
| + caching allocator | 128 |
| + single row matmul | 260 |

## Profiling

### CPU GEMM

Profiled on an M1 with Instruments. The final version gets about 75% of peak FP32 and is 175x faster than the naive triple loop. The older versions are still in `cpu_kernels.cpp`, from register tiling to packing to NEON and OpenMP.

Instruments also showed a lot of time going into tensor copies that weren't needed. Getting rid of those made generation 5x faster.

### Caching allocator

Nsight Systems showed a cudaMalloc and a cudaFree for every op. The kernels only added up to about 600 ms of a 1063 ms run, so the GPU was idle for almost half of it.

| | Before | After |
|---|---|---|
| cudaMalloc calls | 27,498 | 27 |
| cudaFree calls | 27,498 | 0 |
| tok/s | 87 | 128 |

### Single row matmul

With the KV cache, decode performs multiple matmuls that consist of one row times a matrix. These were 91% of GPU kernel time. The naive kernel has one thread per output, so a 768 wide output only used 768 threads, each doing one long dot product. Now 8 threads split each dot product and add up their parts at the end.

Every token has to read all the weights (~500 MB), so the matmul is mostly limited by memory bandwidth now. Tiling doesn't help here since with one row there is nothing to reuse.

## Build

Needs CMake 4.1+ and OpenMP. Leave out `ENABLE_CUDA` if you don't have an NVIDIA GPU.

```bash
cmake -B build -DENABLE_CUDA=ON
cmake --build build -j
```

Get the weights from Hugging Face:

```bash
python3 -m venv .venv
.venv/bin/pip install torch transformers numpy
mkdir -p weights
.venv/bin/python scripts/save_gpt.py
```

## Run

There's a small web page for trying it out:

```bash
.venv/bin/python frontend/server.py --device cuda   # or cpu, metal
```

Then open http://localhost:8000. Temperature 0 is greedy, which repeats itself a lot.

`build/generate` is what I used for the timings. Run it from the repo root. The device is hardcoded in `run_gpt2.cpp`.

## Tests

```bash
./build/hermes_test --gtest_filter='CUDA*'
```

The CPU and model tests compare against PyTorch, the scripts in `tests/scripts` generate the data for those.

## Not done

- Batching, it's one sequence at a time
- CUDA prefill still uses the naive matmul
- CPU decode still uses the GEMM instead of a GEMV, so it packs the whole matrix for just one row
