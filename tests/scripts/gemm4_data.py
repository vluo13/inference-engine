import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path

torch.manual_seed(0)  # reproducible across runs

DATA = Path(__file__).parent.parent / 'data'
def export(arr, name):
    p = DATA / Path(name).name
    p.parent.mkdir(parents=True, exist_ok=True)
    arr = np.ascontiguousarray(arr.astype(np.float32))
    with open(p, 'wb') as f:
        f.write(np.int32(arr.ndim).tobytes())
        f.write(np.array(arr.shape, dtype=np.int32).tobytes())
        f.write(arr.tobytes())

# --- large random MATMUL cases, GPT-2 dims --------------------------------
# 2D and batched. Includes the packed-QKV projection (768 -> 2304) and the
# MLP up/down (768 -> 3072 -> 768) contraction dims.
matmul_shapes = [  # (M, K, N)
    (4096, 4096, 4096),
    (4096, 4096, 4096),
    (4096, 4096, 4096),
    (4096, 4096, 4096),
]
for i, (M, K, N) in enumerate(matmul_shapes):
    a = torch.randn(M, K) * 0.1
    b = torch.randn(K, N) * 0.1
    out = a @ b
    export(a.numpy(), f'gemm4_rand_{i}_a.bin')
    export(b.numpy(), f'gemm4_rand_{i}_b.bin')
    export(out.numpy(), f'gemm4_rand_{i}_out.bin')

print("done")