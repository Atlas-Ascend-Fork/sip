# torch_sip.asd_kaiser_window

## Function Description

Generates a 1-D Kaiser window on the NPU, supporting both periodic and symmetric windows. For the underlying C APIs and the formula, see [asdKaiserWindow](../API_Reference/base/asdKaiserWindow.md).

## Interface Prototype

```python
torch_sip.asd_kaiser_window(
    window_length, periodic=True, beta=12.0, *,
    dtype=None, layout=torch.strided, device=None, requires_grad=False
) -> torch.Tensor
```

## Parameter Description

| Parameter | Description |
| --- | --- |
| window_length | Window length, an integer in the range `[0, INT32_MAX]`. |
| periodic | Whether to generate a periodic window. The default is `True`; `False` generates a symmetric window. |
| beta | Parameter that controls the window shape. The default is `12.0`. |
| dtype | Output type: `torch.float16`, `torch.bfloat16`, or `torch.float32`. `None` selects float32 and does not follow the PyTorch global default type. |
| layout | Only `torch.strided` is supported; `None` also selects strided. |
| device | NPU device, such as `"npu"` or `"npu:0"`. `None` uses the current NPU. |
| requires_grad | The default is `False`. If it is `True`, the returned leaf tensor can accumulate gradients. |

Returns a contiguous NPU tensor with shape `[window_length]`. If the length is 0, an empty tensor is returned; if the length is 1, a tensor of shape `[1]` is returned. If the length is greater than 1 and `beta` is NaN or infinite, the output is NaN.

## Constraints

- Atlas A2, Atlas A3, and Ascend 950PR&950DT are supported. CANN, torch, torch_npu, and torch_sip that match the current SiP build version must be installed.
- CPU devices, non-strided layouts, and data types other than those in the preceding table are not supported. Device-side computation uses float32; if the absolute value of `beta` is not finite after being converted to float32, the output is NaN when the length is greater than 1.
- This API creates a leaf tensor. `requires_grad=True` means that subsequent operations can accumulate gradients into the output tensor, not that derivatives with respect to `window_length` or `beta` are supported.

## Calling Example

After a matched SiP and torch_sip have been built and installed, run:

```python
import torch
import torch_npu
import torch_sip

window = torch_sip.asd_kaiser_window(
    4096, periodic=True, beta=12.0, dtype=torch.float16, device="npu"
)
print(window.shape, window.dtype, window.device)

leaf = torch_sip.asd_kaiser_window(17, requires_grad=True)
leaf.sum().backward()
print(leaf.grad)
```

To build the interface in the `sip_pta` directory and run the in-repo unit test:

```bash
bash build.sh --install
python test/base/kaiser_window.py
```
