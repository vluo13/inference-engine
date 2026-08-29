#!/usr/bin/env python3
# bench_torch.py — Accelerate baseline via PyTorch matmul.
# Run in your d2k env:  python bench_torch.py
import time
import torch

def bench(n, reps=20):
    M = K = N = n
    A = torch.randn(M, K, dtype=torch.float32)
    B = torch.randn(K, N, dtype=torch.float32)
    torch.matmul(A, B)  # warmup
    best = float("inf")
    for _ in range(reps):
        t0 = time.perf_counter()
        torch.matmul(A, B)
        best = min(best, time.perf_counter() - t0)
    gflops = 2.0 * M * N * K / best / 1e9
    return gflops, best * 1e3

print(f"{'size':<8}{'GFLOP/s':<12}{'ms':<10}")
print("-" * 30)
for n in (256, 512, 1024):
    g, ms = bench(n)
    print(f"{n:<8}{g:<12.2f}{ms:<10.3f}")
print("\n(This is Accelerate — likely uses the AMX coprocessor, so it's a")
print(" ceiling, not a fair NEON-vs-NEON comparison.)")