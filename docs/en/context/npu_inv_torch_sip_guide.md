# torch_sip.npu_inv Batched Real-Matrix Inversion — Integration Guide

Usage instructions for `torch_sip.npu_inv` / `torch_sip.npu_inv_backward` for PyTorch users. For the underlying pure C++ BLAS API (asdBlasSmatinvBatched), see [SmatinvBatched.md](../API_Reference/BLAS/SmatinvBatched.md).

- **Environment**: Atlas A2 series (Ascend910B3) / CANN 9.3.0 / torch 2.x + torch_npu / AscendSiPBoost 9.1.0
- **Source locations**: [sip_pta/](../../../sip_pta/) (PyTorch extension), [ops/blas/sgetri_batched/](../../../ops/blas/sgetri_batched/) and [ops/blas/smatinv_batched/](../../../ops/blas/smatinv_batched/) (device kernels)

---

## 1. Installation and Initialization

```bash
# Prerequisite: CANN environment has been sourced; torch + torch_npu are installed
# in the current python environment
cd sip_pta
bash build.sh --install        # Build the torch_sip whl and install it into the current environment
```

Verify the installation:

```python
import torch, torch_npu, torch_sip
a = torch.eye(8, dtype=torch.float32, device="npu:0")
y = torch_sip.npu_inv(a)
print(torch.allclose(y, a))    # True
```

## 2. Interface Signatures

| Interface | Semantics |
|---|---|
| `torch_sip.npu_inv(a, *, out=None)` | Batched square-matrix inversion, semantically aligned with `torch.linalg.inv`, with automatic differentiation support |
| `torch_sip.npu_inv_backward(y, grad_y)` | Manual analytic backward: `dA = -(Yᵀ dY) Yᵀ` (for complex inputs, conjugate transpose `-(Y^H dY) Y^H`) |

### Input Constraints

| Item | Constraint |
|---|---|
| shape | `(*, N, N)`, arbitrary batch dimensions; the last two dimensions must be square |
| dtype | `float32` / `float16` / `bfloat16` / `complex64` (`complex32` only for the CPU-construct-then-upload scenario) |
| N | Fast domain N≤256; N>256 automatically falls back to the torch LU blocked path |
| batch | Fast domain B≤3000; larger batches are automatically chunked |
| Memory layout | Contiguous tensors are optimal (non-contiguous inputs are automatically materialized, with copy overhead) |

### Routing Behavior (transparent to users)

```text
npu_inv(a):
  complex64            → fused cgetri kernel (native complex path)
  real, N<32           → Gauss-Jordan elimination kernel (smatinv_batched)
  real, 32≤N≤256       → LU inversion chain (sgetri_batched)
      N%16∈{0,8} and B≥2 (or N≤128) → per-core independent-matrix high-performance kernel (sgetri_p2_batched)
      otherwise        → same as above; host-side pads to a multiple of 8 and still uses the high-performance kernel
  real, N>256          → torch small-operator LU block fallback
```

Low-precision inputs (fp16/bf16) are internally computed in fp32 and converted back; padding is done automatically on the host side and is invisible to users.

## 3. Forward Usage

### 3.1 Automatic Differentiation (recommended, consistent with torch usage)

```python
a = torch.randn(8, 128, 128, dtype=torch.float32, device="npu:0")
a = a + 5.0 * torch.eye(128, device="npu:0")     # Ensure non-singularity
a.requires_grad_(True)

y = torch_sip.npu_inv(a)
y.backward(torch.randn_like(y))                  # dA is automatically written to a.grad
```

When `requires_grad=True`, the graph is built automatically (real inputs use the C++ autograd path, complex inputs use the composite path). `y.backward(dy)` produces the gradients directly; no hand-written backward is needed.

### 3.2 Manual Two-Phase (inference/training mixed scenarios, best performance)

No graph in the forward phase + purely analytic backward, avoiding autograd engine overhead:

```python
with torch.no_grad():                            # Forward phase: no graph
    y = torch_sip.npu_inv(a)
    # The caller keeps y for the backward phase
...
dy = <upstream dL/dy>                            # Backward phase
ga = torch_sip.npu_inv_backward(y, dy)           # dA = -(Y^H dY) Y^H (H is the conjugate transpose; degenerates to Y^T for real inputs)
```

For contiguous fp32 `[B,N,N]` inputs, `npu_inv_backward` takes the aten direct-dispatch fast path (`baddbmm + bmm`), which shares the same dispatch chain as the hand-written bare expression, with no custom-operator dispatch overhead.

### 3.3 out Parameter

```python
out = torch.empty_like(a)
torch_sip.npu_inv(a, out=out)                    # Semantically aligned with torch.linalg.inv(out=)
```

## 4. Migrating from torch.linalg.inv

```python
# Before migration
y = torch.linalg.inv(a)
# After migration (only the function name changes; semantics/gradient/out= are all aligned)
y = torch_sip.npu_inv(a)
```

Differences:

- `torch.linalg.inv` raises a `SingularMatrixError`-semantics error for singular matrices on the LU fallback path; in the fast domain the result for singular matrices is undefined (consistent with LAPACK getri behavior; business code must ensure non-singular inputs).

- Non-square inputs / dimensions<2 / unsupported dtypes raise `ValueError`/`TypeError`, consistent with torch.

## 5. Accuracy and Performance Reference

(For the full data see the performance/accuracy reports; the values below are typical.)

**Accuracy** (fp32, residual `max‖A·A⁻¹−I‖`):

| Scenario | Typical residual |
|---|---|
| Diagonally dominant random matrices N≤256 | ~1e-6 level |
| General random matrices | ~1e-5 level |

**Performance** (Atlas 800T A2, compared against the equivalent torch small-operator assembled GJ version):

| Scenario | Conclusion |
|---|---|
| Forward B≥2, N∈[8,256] (hitting the per-core independent-matrix kernel) | 4x~11x speedup over GJ (the smaller N, the larger the gain) |
| Forward other fast-domain shapes | Comparable to or better than GJ |
| Backward (fp32, all shapes) | Same band as the GJ bare expression or better (0.072~0.083 ms for common shapes) |

## 6. FAQ

**Q1: complex32 raises an error?** This torch_npu version does not support device-side copy/cast for c32. Construct on CPU, then call `.to(torch.complex64)` before uploading to the NPU.

**Q2: A batch slice produces misaligned results for the whole batch?** First-dimension slicing (`a[s:e]`) carries a storage_offset in the data base address; the extension layer already materializes it automatically. If you call the raw underlying BLAS API (asdBlasSmatinvBatched) directly, make sure the input tensor has `storage_offset()==0`.

**Q3: Does graph mode (torch.compile) work?** Verified fusable under npugraph_ex/aclgraph; inputs must be NPU-resident tensors.

**Q4: Does N>256 or B>3000 fail?** No. It automatically falls back to the torch LU blocked path / blocked batching; performance is lower than the fast domain but correctness is guaranteed.
