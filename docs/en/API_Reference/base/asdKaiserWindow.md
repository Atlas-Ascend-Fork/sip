# asdKaiserWindow

## Applicable Product

|Product             |  Supported  |
|:-------------------------|:----------:|
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>Atlas A3 training products/Atlas A3 inference products</term>   |     √    |
|  <term>Atlas A2 training products/Atlas A2 inference products</term>     |     √    |
|  <term>Ascend 950PR/Ascend 950DT</term>   |     √    |

## Function Description

- API function:\
`asdKaiserWindowGetWorkspaceSize`: computes the workspace size required by the `asdKaiserWindow` operator.\
`asdKaiserWindow`: generates a 1-D Kaiser window on the NPU.
- Formula:

  Let the window length be $N > 1$ and $M = N$ for a periodic window or $M = N - 1$ for a symmetric window. The output is:

  $$
  w[n] = \frac{I_0\left(\beta \sqrt{1 - \left(\frac{2n}{M} - 1\right)^2}\right)}{I_0(\beta)}, \quad 0 \le n < N
  $$

  Where: $I_0$ is the modified Bessel function of the first kind of order zero. The result is identical when `beta` is replaced by its opposite. `N=0` produces an empty output and `N=1` produces a single element 1. When `N>1` and `beta` is NaN or infinite, the output is NaN.

For the PyTorch interface and examples, see [torch_sip.asd_kaiser_window](../../context/asd_kaiser_window_torch_sip.md).

## Function Prototype

To use the `asdKaiserWindow` operator, call the `asdKaiserWindowGetWorkspaceSize` API first to obtain the workspace size, and then call the `asdKaiserWindow` API to perform the computation.

```Cpp
namespace AsdSip {
extern "C" {
AspbStatus asdKaiserWindowGetWorkspaceSize(size_t* workspaceSize);
AspbStatus asdKaiserWindow(aclTensor* outTensor, int64_t windowLength,
                           bool periodic, double beta, void* stream, void* workspace);
}
} // namespace AsdSip
```

Both APIs are declared in the `AsdSip` namespace in `base_api.h`.

## asdKaiserWindowGetWorkspaceSize

- **Parameter description:**

  <table style="undefined;table-layout: fixed; width: 880px"><colgroup>
    <col style="width: 250px">
    <col style="width: 120px">
    <col style="width: 510px">
    </colgroup>
    <thead>
      <tr>
        <th>Parameter</th>
        <th>Input/Output</th>
        <th>Description</th>
      </tr></thead>
    <tbody>
    <tr>
      <td>workspaceSize (size_t*)</td>
      <td>Output</td>
      <td>Non-null pointer that receives the workspace size. The current implementation returns 0 bytes.</td>
    </tr>
  </tbody>
  </table>

- **Return value:**

  For details about the return values, see [SiP Return Codes](../../context/sip_return_codes.md).

## `asdKaiserWindow`

- **Parameter description:**

  <table style="undefined;table-layout: fixed; width: 880px"><colgroup>
    <col style="width: 250px">
    <col style="width: 120px">
    <col style="width: 510px">
  </colgroup>
  <thead>
      <tr>
        <th>Parameter</th>
        <th>Input/Output</th>
        <th>Description</th>
      </tr></thead>
  <tbody>
    <tr>
      <td>outTensor (aclTensor*)</td>
      <td>Output</td>
      <td>Pre-created NPU <code>aclTensor</code> of the caller. It must be a 1-D tensor in <code>ND</code> format with shape <code>[windowLength]</code>, and its data type must be <code>ACL_FLOAT16</code>, <code>ACL_BF16</code>, or <code>ACL_FLOAT</code>. If the length is greater than 1, the tensor must be contiguous; a contiguous view with an offset within the storage range is allowed.</td>
    </tr>
    <tr>
      <td>windowLength (int64_t)</td>
      <td>Input</td>
      <td>Window length, in the range <code>[0, INT32_MAX]</code>. It must be consistent with the output shape.</td>
    </tr>
    <tr>
      <td>periodic (bool)</td>
      <td>Input</td>
      <td><code>true</code> generates a periodic window; <code>false</code> generates a symmetric window.</td>
    </tr>
    <tr>
      <td>beta (double)</td>
      <td>Input</td>
      <td>Parameter that controls the window shape. Device-side computation uses float32, and the output is converted to the data type of <code>outTensor</code>.</td>
    </tr>
    <tr>
      <td>stream (void *)</td>
      <td>Input</td>
      <td>NPU execution stream. If the length is non-zero, a valid stream is required.</td>
    </tr>
    <tr>
      <td>workspace (void *)</td>
      <td>Input</td>
      <td>No workspace is required in the current version. <code>nullptr</code> can be passed.</td>
    </tr>
  </tbody>
  </table>

- **Return value:**

  For details about the return values, see [SiP Return Codes](../../context/sip_return_codes.md).

## Constraints

- The output data and stream are managed by the caller. For a non-empty output, the device memory and tensor descriptor must remain valid during asynchronous execution.
- Only the preceding data types and the 1-D ND output are supported. No kernel is launched when `windowLength=0`.
- A finite `beta` is expected. The implementation converts its absolute value to float32; if the converted value is not finite, the output is NaN when the length is greater than 1.

## Calling Example

The following snippet assumes that ACL has been initialized, the device has been set, and a valid `stream` and an output tensor `output` meeting the parameter requirements have been created. Handle the status codes based on the actual application and synchronize the execution stream when appropriate.

```Cpp
#include "base_api.h"

size_t workspaceSize = 0;
auto status = AsdSip::asdKaiserWindowGetWorkspaceSize(&workspaceSize);
if (status == AsdSip::ErrorType::ACL_SUCCESS && workspaceSize == 0) {
    status = AsdSip::asdKaiserWindow(output, 4096, true, 12.0, stream, nullptr);
}
```
