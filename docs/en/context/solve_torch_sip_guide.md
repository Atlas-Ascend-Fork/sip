# torch_sip.solve Batched Linear-System Solver — Integration Guide

Usage instructions for `torch_sip.solve` / `torch_sip.solve_backward` for PyTorch users. For the underlying pure C++ API (`AsdSip::solve`), see [solve.md](../API_Reference/base/solve.md).

- **Environment**: Atlas A2 series (Ascend910B3) / CANN 9.2.0 / torch 2.x + torch_npu / AscendSiPBoost 9.1.0
- **Source locations**: [sip_pta/](../../../sip_pta/) (PyTorch extension), [ops/base/solve/](../../../ops/base/solve/) (device kernel), [core/base/solve.cpp](../../../core/base/solve.cpp) (C API layer)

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
a = torch.tensor([[[4.0, 1.0, 0.0], [1.0, 3.0, 1.0], [0.0, 1.0, 2.0]]], device="npu:0")
b = torch.tensor([[[7.0, 12.0], [15.0, 20.0], [13.0, 16.0]]], device="npu:0")
x = torch_sip.solve(a, b)
print(x.cpu())                 # tensor([[[1., 2.], [3., 4.], [5., 6.]]])
```

## 2. Interface Signatures

| Interface | Semantics |
|---|---|
| `torch_sip.solve(A, B)` | Batch-solves A·X = B (fp32) and returns X with shape [batch, n, nrhs] (batch follows A) |
| `torch_sip.solve_backward(A, X, gX)` | Manual analytic backward, returns `(gB, gA)`: `gB = solve(Aᵀ, gX)`, `gA = -(gB·Xᵀ)`; when B is in broadcast form, gB is returned as a full batch and must be summed along batch by the caller |

### Input Constraints

| Item | Constraint |
|---|---|
| shape | `A [batch, n, n]`, `B [batch\1, n, nrhs]`, output `X [batch, n, nrhs]` (batch follows A); all 3-D |
| dtype | `float32` (only this dtype) |
| n | `[2, 256]` |
| nrhs | ≥ 1 |
| Memory layout | Contiguous tensors are optimal (non-contiguous inputs are automatically materialized, with copy overhead; callers of the C API directly must ensure contiguity themselves) |
| batch broadcast | B in `[1, n, nrhs]` broadcast form is supported: handled natively by the kernel without caller-side expansion; every matrix shares B[0] and the batch of X follows A; in all other cases the batch of B must match A |
| Singularity | A must be non-singular; the operator performs no singularity detection, and results for singular/near-singular matrices are unusable |

### Execution Paths (transparent to users)

| Condition | Path |
|---|---|
| n==2 and a small number of RHS columns | Cross-matrix vectorized path (64 matrices packed into 64 lanes) |
| 2 < n ≤ 64 | Monolithic LU (A/L resident in UB) |
| 64 < n ≤ 256 | Blocked LU (A copy resident in HBM, factored in 64-column panels) |

## 3. Forward Usage

```python
import torch, torch_npu, torch_sip

batch, n, nrhs = 196, 3, 16384
a = (torch.randn(batch, n, n) + torch.eye(n) * 3).npu()   # Diagonal boost to ensure invertibility
b = torch.randn(batch, n, nrhs).npu()

x = torch_sip.solve(a, b)                                  # [196, 3, 16384]
```

Semantically consistent with `torch.linalg.solve` (which likewise requires A to be invertible); the batch of B may match A or be 1 (broadcast form — the kernel natively shares B[0], see the "batch broadcast" constraint above); the difference is that this API always computes on the NPU and supports fp32 only; the `out=` parameter is not supported.

## 4. Backward Usage

The backward supports both **automatic differentiation** and the **manual two-phase** usage; both call the same backward implementation:

### 4.1 Automatic Differentiation (recommended, consistent with torch usage)

`torch_sip.solve` registers its backward via `torch.autograd.Function`: when either A or B has `requires_grad` set, gradients are computed automatically through `solve_backward`.

```python
a = a.requires_grad_(True)
b = b.requires_grad_(True)
x = torch_sip.solve(a, b)
x.backward(torch.randn_like(x))               # Upstream gradient dL/dX
# a.grad = gA [batch, n, n]
# b.grad = gB [1, n, nrhs] (when B is in broadcast form [1, n, nrhs], it is reduced along batch,
#          consistent with the ctx.b_bcast gate in the implementation;
#          when B has the same batch as A, it is [batch, n, nrhs])
```

### 4.2 Manual Two-Phase (inference/training mixed scenarios, saves one forward record)

```python
with torch.no_grad():
    x = torch_sip.solve(a, b)          # Forward (keeps X for the backward)

# Upstream gradient dL/dX (gX must be provided explicitly for manual backward calls)
gx = torch.randn_like(x)
with torch.no_grad():
    gb, ga = torch_sip.solve_backward(a, x, gx)   # gB has the same shape as X, gA [batch, n, n]
```

Formulas:

```text
gB = solve(Aᵀ, gX)          # Reuses the fused solve to solve Aᵀ·gB = gX
gA = -(gB @ Xᵀ)
```

The computation of `gA` is dispatched by matrix order: when n≤6 and the number of RHS columns is large, it uses broadcast multiply + last-dimension reduction (vector path); otherwise it uses ATen bmm (Cube path). This is transparent to users.

## 5. Migrating from torch.linalg.solve

```python
# Before migration
x = torch.linalg.solve(a, b)

# After migration (all-NPU, consistent semantics)
x = torch_sip.solve(a, b)
```

Differences:

- fp32 only; `float64`/`float16`/`bfloat16` raise errors.
- Only the 3-D batched form `[batch, n, n]` is supported; the broadcast combinations and arbitrary leading batch dimensions `[..., n, nrhs]` of `torch.linalg.solve` are not supported.
- Singular matrices: `torch.linalg.solve` raises `SingularMatrixError` on CPU; this API performs no detection and produces inf/nan, so business code must ensure non-singular inputs.

## 6. Accuracy and Performance Reference

(Data measured on a single idle Atlas 800T A2 card. The accuracy baseline is CPU fp32 `torch.linalg.solve`; the performance baseline is "small-operator assembly"; both are consistent with the in-repo UT/solidified suite.)

**Accuracy** (solidified suite 30/30 PASS; C++ UT 150/150; sip_pta solve 14/14. Criterion MERE < 1e-4, relaxed to 1e-3 for n>64):

| Scenario | Typical MERE |
|---|---|
| Requirement cases P0/P1/P2 (n=2~4) | 5.0e-8 ~ 2.8e-7 |
| Generalization n=32/48/64 | 6.2e-6 ~ 1.7e-5 |
| Generalization n=128/256 (blocked LU) | 5.0e-5 ~ 2.1e-4 |
| Backward gB / gA (n=3~64) | 6.4e-7 ~ 2.5e-3 |

**Performance** (device-event amortized values, forward/backward both `torch_sip` vs small-operator assembly; uniformly expressed as "time relative to the small-operator assembly baseline", acceptance line ≤50%):

| Scenario | torch_sip | Small-operator assembly baseline | Relative to baseline |
|---|---|---|---|
| P0 [196000,2,2]×1 forward | 156.9 µs | 4.8 ms | 3.3% |
| P1 [196,4,4]×4 forward | 30.9 µs | 4.2 ms | 0.7% |
| P1 [196,3,3]×16384 forward | 54.1 µs | 14.6 ms | 0.4% |
| P2 [196,3,3]×3 forward | 31.4 µs | 2.6 ms | 1.2% |
| P2 [196,3,3]×1000 forward | 26.4 µs | 2.6 ms | 1.0% |
| P0 [196000,2,2]×1 backward | 296.0 µs | 4.8 ms | 6.1% |
| P1 [196,4,4]×4 backward | 130.9 µs | 4.4 ms | 3.0% |
| P1 broadcast [196,3,3]×16384 backward | 311.5 µs | 15.9 ms | 2.0% |
| P2 [196,3,3]×3 backward | 123.4 µs | 2.7 ms | 4.6% |
| P2 [196,3,3]×1000 backward | 127.6 µs | 2.6 ms | 4.8% |

Backward baseline = assembled solve + bmm + neg (same layer as the backward op).

The backward also has an autograd end-to-end measurement (`x.backward()`, backward only): 365.6~411.7 µs across 5 cases, about 0.25 ms more than the manual `solve_backward`, which is the Python-side autograd wrapper and operator dispatch overhead. For performance-sensitive scenarios, use the manual two-phase in §4.2.

Large matrices use a correctness-first blocked implementation; time grows rapidly with n (solidified suite g-n* measurements): n=64 about 0.22 ms (batch=8), n=128 about 1.63 ms (batch=4), n=256 about 11.1 ms (batch=2).

## 7. FAQ

**Q1: Does float64/float16 raise an error?** The current version supports fp32 only; convert upstream before calling.

**Q2: Can B have 1 batch while A has batch?** Yes. Pass `B [1, n, nrhs]` directly; the kernel broadcasts natively (no expand needed). For automatic differentiation the gB is automatically reduced back to `[1, n, nrhs]`; when calling `solve_backward` manually, gB is a full batch and you must apply `gB.sum(dim=0, keepdim=True)` yourself.

**Q3: What about n>256?** Not supported; handle it on the business side by blocking or reducing the order.

**Q4: inf/nan in the result?** Check whether A is singular or severely ill-conditioned (this API performs no singularity detection). Diagonal boosting (e.g. `A + 3*I`) can significantly improve the condition number.

**Q5: Does the backward support automatic differentiation?** Yes. When either A or B has `requires_grad` set, `torch_sip.solve` automatically takes the autograd path (calling `solve_backward` internally); you may also call `torch_sip.solve_backward` yourself under `no_grad` for a manual backward.
