# SmatinvBatched

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT series products</term>: Not supported
<!-- end id1 -->

<!-- npu="A3" id2 -->
- <term>Atlas A3 series products</term>: Supported
<!-- end id2 -->

<!-- npu="910b" id3 -->
- <term>Atlas A2 series products</term>: Supported
<!-- end id3 -->

<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2 inference products</term>: Not supported
<!-- end id4 -->

<!-- npu="310p" id5 -->
- <term>Atlas inference series products</term>: Not supported
<!-- end id5 -->

<!-- npu="910" id6 -->
- <term>Atlas training series products</term>: Not supported
<!-- end id6 -->

## Function Description

- Interface function:\
asdBlasMakeSmatinvBatchedPlan: Initializes the operator configuration corresponding to the handle\
asdBlasSmatinvBatched: Computes the inverse of a batch of single-precision real matrices (fp32).\
asdBlasHSmatinvBatched: Computes the inverse of a batch of half-precision real matrices (fp16). For details, see [HSmatinvBatched](HSmatinvBatched.md).
- Calculation formula:\
Computes the inverse matrix of each real matrix in a batch. Each real matrix must satisfy $A^{-1}A=I$, where A is a non-singular square matrix of size n*n and I is the identity matrix.

  Example:\
Input "A" is:\
[2, 1, 1, 1\
1, 2, 1, 1\
1, 1, 2, 1\
1, 1, 1, 2]\

  [3, 1, 1, 1\
1, 3, 1, 1\
1, 1, 3, 1\
1, 1, 1, 3]\
Input "n" is: 4\
Input "batchSize" is: 2\
After calling "asdBlasSmatinvBatched",\
output "Ainv" is:\
[0.8, -0.2, -0.2, -0.2\
-0.2, 0.8, -0.2, -0.2\
-0.2, -0.2, 0.8, -0.2\
-0.2, -0.2, -0.2, 0.8]

   [0.4167, -0.0833, -0.0833, -0.0833\
-0.0833, 0.4167, -0.0833, -0.0833\
-0.0833, -0.0833, 0.4167, -0.0833\
-0.0833, -0.0833, -0.0833, 0.4167]

## Function Prototype

```Cpp
AspbStatus asdBlasMakeSmatinvBatchedPlan(
  asdBlasHandle            handle,
  const int64_t            n,
  const int64_t            batchSize)
```

```Cpp
AspbStatus asdBlasSmatinvBatched(
  asdBlasHandle            handle,
  const int64_t            n,
  aclTensor *              A,
  const int64_t            lda,
  aclTensor *              Ainv,
  const int64_t            lda_inv,
  aclTensor *              info,
  int64_t                  batchSize)
```

## asdBlasMakeSmatinvBatchedPlan

- **Parameter Description:**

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
      <td>handle (asdBlasHandle)</td>
      <td>Input</td>
      <td>Operator handle</td>
    </tr>
    <tr>
      <td>n (int64_t)</td>
      <td>Input</td>
      <td>Number of rows of matrix A in a single batch.</td>
    </tr>
    <tr>
      <td>batchSize (int64_t)</td>
      <td>Input</td>
      <td>Number of matrices in the real matrix inversion.</td>
    </tr>
    </tbody>
    </table>

- **Return Value**:

  Returns a status code. For details, see [SiP Return Codes](../../context/sip_return_codes.md).

## asdBlasSmatinvBatched

- **Parameter Description:**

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
      <td>handle (asdBlasHandle)</td>
      <td>Input</td>
      <td>Operator handle</td>
    </tr>
    <tr>
      <td>n (int64_t)</td>
      <td>Input</td>
      <td>Number of rows of matrix A in a single batch.</td>
    </tr>
    <tr>
      <td>A (aclTensor *)</td>
      <td>Input</td>
      <td><ul><li>Input matrix, corresponding to 'A' in the formula.</li><li>Row-major order.</li><li>Data type: FLOAT.</li><li>Data format: ND.</li><li>Shape: [batchSize, n, n].</li></ul></td>
    </tr>
    <tr>
      <td>lda (int64_t)</td>
      <td>Input</td>
      <td>Memory address offset between adjacent elements of A (currently constrained to n).</td>
    </tr>
    <tr>
      <td>Ainv (aclTensor *)</td>
      <td>Output</td>
      <td><ul><li>Output inverse matrix.</li><li>Data type: FLOAT.</li><li>Data format: ND.</li><li>Shape: [batchSize, n, n].</li></ul></td>
    </tr>
    <tr>
      <td>lda_inv (int64_t)</td>
      <td>Input</td>
      <td>Memory address offset between adjacent elements of the output inverse matrix (currently constrained to n).</td>
    </tr>
    <tr>
      <td>info (aclTensor *)</td>
      <td>Input</td>
      <td><ul><li>Inversion result information of each batch matrix.</li><li>Data type: int32_t.</li><li>Data format: ND.</li><li>Shape: [batchSize].</li></ul></td>
    </tr>
    <tr>
      <td>batchSize (int64_t)</td>
      <td>Input</td>
      <td>Number of matrices in the real matrix inversion.</td>
    </tr>
    </tbody>
    </table>

- **Return Value**:

  Returns a status code. For details, see [SiP Return Codes](../../context/sip_return_codes.md).

## Constraints

- `lda` and `lda_inv` must be positive and equal to `n`; other leading dimensions are rejected with `ACL_ERROR_INVALID_PARAM`. The `info` parameter is reserved and is currently ignored.
- Input parameter `n` must satisfy `1 <= n <= 256`.
- Input parameter `batchSize` must satisfy `1 <= batchSize <= 3000`.
- The n and batchSize passed to the execution API must be identical to those used when creating the plan with asdBlasMakeSmatinvBatchedPlan (batchSize must also match when n >= 32); otherwise ACL_ERROR_INVALID_PARAM is returned and the plan must be re-created before execution.
- Internally, the implementation automatically dispatches by matrix size: Gauss-Jordan elimination kernel for n < 32, LU-decomposition-based inversion kernel for n >= 32 (with a high-performance per-core-matrix kernel for n%16 ∈ {0, 8} combined with batchSize >= 2 or n <= 128). This is transparent to users.

## Calling Example

The example code is as follows. This sample is intended to provide a minimal implementation for quick start, development, and basic verification of the operator. Its core goal is to demonstrate the core functionality of the operator using the simplest code, rather than providing production-grade security assurance. Users are advised not to directly use the example code for business purposes. If users apply the example code in their own real business scenarios and security issues occur, the users shall bear the consequences themselves.

For a complete executable project (including the build script and residual verification), see [example_smatinv_batched](../../../../example/A2/BLAS/smatinv_batched/README.md).

```Cpp
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <vector>
#include "asdsip.h"
#include "acl/acl.h"
#include "acl_meta.h"

using namespace AsdSip;

#define ASD_STATUS_CHECK(err)                                                \
    do {                                                                     \
        AsdSip::AspbStatus err_ = (err);                                     \
        if (err_ != AsdSip::ErrorType::ACL_SUCCESS) {                        \
            std::cout << "Execute failed." << std::endl;                     \
            exit(-1);                                                        \
        } else {                                                             \
            std::cout << "Execute successfully." << std::endl;               \
        }                                                                    \
    } while (0)

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(...) std::printf(__VA_ARGS__)

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t size = 1;
    for (auto dim : shape) {
        size *= dim;
    }
    return size;
}

void printTensor(const float *tensorData, int64_t batchSize, int64_t rows, int64_t cols)
{
    for(int64_t b = 0; b < batchSize; b++) {
        for (int64_t i = 0; i < rows; i++) {
            for (int64_t j = 0; j < cols; j++) {
                std::cout << tensorData[b * rows * cols + i * cols + j] << " ";
            }
            std::cout << std::endl;
        }
        std::cout << std::endl;
    }
}

int Init(int64_t deviceId, aclrtStream *stream)
{
    // Boilerplate: Initialize ACL.
    auto ret = aclInit(nullptr);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclInit failed. ERROR: %d\n", ret); return ret);
    ret = aclrtSetDevice(deviceId);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclrtSetDevice failed. ERROR: %d\n", ret); return ret);
    ret = aclrtCreateStream(stream);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclrtCreateStream failed. ERROR: %d\n", ret); return ret);
    return 0;
}

template <typename T>
int CreateAclTensor(const std::vector<T> &hostData, const std::vector<int64_t> &shape, void **deviceAddr,
    aclDataType dataType, aclTensor **tensor)
{
    auto size = GetShapeSize(shape) * sizeof(T);
    // Call `aclrtMalloc` to allocate device-side memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call `aclrtMemcpy` to copy the host-side data to the device-side memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Compute the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call the `aclCreateTensor` API to create an `aclTensor`.
    *tensor = aclCreateTensor(shape.data(),
        shape.size(),
        dataType,
        strides.data(),
        0,
        aclFormat::ACL_FORMAT_ND,
        shape.data(),
        shape.size(),
        *deviceAddr);
    return 0;
}

int main(int argc, char **argv)
{
    int deviceId = 0;

    aclrtStream stream;
    auto ret = Init(deviceId, &stream);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("Init acl failed. ERROR: %d\n", ret); return ret);

    int64_t batchSize = 3;
    int64_t n = 4;

    int64_t tensorASize = batchSize * n * n;
    std::vector<float> tensorInAData;
    std::vector<float> tensorInAinvData;
    std::vector<int32_t> tensorInInfoData;
    tensorInAData.resize(tensorASize);
    tensorInAinvData.resize(tensorASize);
    tensorInInfoData.resize(batchSize);

    for (int32_t batchIdx = 0; batchIdx < batchSize; batchIdx++) {
        for (int32_t i = 0; i < n; i++) {
            for (int32_t j = 0; j < n; j++) {
                if (i == j) {
                    tensorInAData[n * n * batchIdx + n * i + j] = 2.0f + batchIdx;
                } else {
                    tensorInAData[n * n * batchIdx + n * i + j] = 1.0f;
                }
            }
        }
    }

    for (int32_t batchIdx = 0; batchIdx < batchSize; batchIdx++) {
        for (int32_t i = 0; i < n; i++) {
            for (int32_t j = 0; j < n; j++) {
                tensorInAinvData[n * n * batchIdx + n * i + j] = -1.0f;
            }
        }
    }

    for (int32_t batchIdx = 0; batchIdx < batchSize; batchIdx++) {
        tensorInInfoData[batchIdx] = 0;
    }

    std::cout << "------- input TensorInA -------" << std::endl;
    printTensor(tensorInAData.data(), batchSize, n, n);
    std::cout << "------- input TensorInAinv -------" << std::endl;
    printTensor(tensorInAinvData.data(), batchSize, n, n);

    std::vector<int64_t> aShape = {batchSize, n, n};
    std::vector<int64_t> ainvShape = {batchSize, n, n};
    std::vector<int64_t> infoShape = {batchSize};
    aclTensor *inputA = nullptr;
    aclTensor *inputAinv = nullptr;
    aclTensor *inputInfo = nullptr;
    void *inputADeviceAddr = nullptr;
    void *inputAinvDeviceAddr = nullptr;
    void *inputInfoDeviceAddr = nullptr;
    ret = CreateAclTensor(tensorInAData, aShape, &inputADeviceAddr, aclDataType::ACL_FLOAT, &inputA);
    CHECK_RET(ret == ::ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tensorInAinvData, ainvShape, &inputAinvDeviceAddr, aclDataType::ACL_FLOAT, &inputAinv);
    CHECK_RET(ret == ::ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tensorInInfoData, infoShape, &inputInfoDeviceAddr, aclDataType::ACL_INT32, &inputInfo);
    CHECK_RET(ret == ::ACL_SUCCESS, return ret);

    asdBlasHandle handle;
    asdBlasCreate(handle);

    size_t lwork = 0;
    void *buffer = nullptr;
    asdBlasMakeSmatinvBatchedPlan(handle, n, batchSize);
    asdBlasGetWorkspaceSize(handle, lwork);
    std::cout << "lwork = " << lwork << std::endl;
    if (lwork > 0) {
        ret = aclrtMalloc(&buffer, static_cast<int64_t>(lwork), ACL_MEM_MALLOC_HUGE_FIRST);
        CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("allocate workspace failed. ERROR: %d\n", ret); return ret);
    }
    asdBlasSetWorkspace(handle, buffer);
    asdBlasSetStream(handle, stream);
    asdBlasSynchronize(handle);

    ASD_STATUS_CHECK(asdBlasSmatinvBatched(handle, n, inputA, n, inputAinv, n, inputInfo, batchSize));

    asdBlasSynchronize(handle);
    asdBlasDestroy(handle);
    if (buffer != nullptr) {
        aclrtFree(buffer);
    }

    ret = aclrtMemcpy(tensorInAinvData.data(),
        tensorASize * sizeof(float),
        inputAinvDeviceAddr,
        tensorASize * sizeof(float),
        ACL_MEMCPY_DEVICE_TO_HOST);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("copy Ainv from device to host failed. ERROR: %d\n", ret); return ret);

    std::cout << "------- output TensorInAinv -------" << std::endl;
    printTensor(tensorInAinvData.data(), batchSize, n, n);

    aclDestroyTensor(inputA);
    aclDestroyTensor(inputAinv);
    aclDestroyTensor(inputInfo);
    aclrtFree(inputADeviceAddr);
    aclrtFree(inputAinvDeviceAddr);
    aclrtFree(inputInfoDeviceAddr);

    aclrtDestroyStream(stream);
    aclrtResetDevice(deviceId);
    aclFinalize();

    return 0;
}
```
