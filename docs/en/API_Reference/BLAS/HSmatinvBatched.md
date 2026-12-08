# HSmatinvBatched

## Applicable Product

|Product             |  Supported  |
|:-------------------------|:----------:|
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>Atlas A3 training products/Atlas A3 inference products</term>   |     √    |
|  <term>Atlas A2 training products/Atlas A2 inference products</term>     |     √    |
|  <term>Ascend 950PR/Ascend 950DT</term>   |     ×    |

## Function Description

- API function:\
`asdBlasMakeSmatinvBatchedPlan`: initializes the operator configuration corresponding to the handle (shared by fp32/fp16).\
  `asdBlasHSmatinvBatched`: computes the inverse of a batch of half-precision (fp16) real matrices.
- Formula:
Computes the inverse matrices of a batch of real matrices. Each real matrix must satisfy the condition $A^{-1}A=I$, where A is a non-singular square matrix, A is an n*n input square matrix, and I is the identity matrix.

  Example:\
The input `A` is:\
[2, 1, 1, 1\
1, 2, 1, 1\
1, 1, 2, 1\
1, 1, 1, 2]\

  [3, 1, 1, 1\
1, 3, 1, 1\
1, 1, 3, 1\
1, 1, 1, 3]\
The input `n` is: 4\
The input `batchSize` is: 2\
After the `asdBlasHSmatinvBatched` operator is called,\
The output `Ainv` is:\
[0.8, -0.2, -0.2, -0.2\
-0.2, 0.8, -0.2, -0.2\
-0.2, -0.2, 0.8, -0.2\
-0.2, -0.2, -0.2, 0.8]\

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
AspbStatus asdBlasHSmatinvBatched(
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
      <td>handle (asdBlasHandle)</td>
      <td>Input</td>
      <td>Handle of the operator.</td>
    </tr>
    <tr>
      <td>n (int64_t)</td>
      <td>Input</td>
      <td>Number of rows of matrix <code>A</code> in a single batch.</td>
    </tr>
    <tr>
      <td>batchSize (int64_t)</td>
      <td>Input</td>
      <td>Number of matrices involved in real matrix inversion.</td>
    </tr>
    </tbody>
    </table>

- **Return value:**

  For details about the return values, see [SiP Return Codes](../../context/sip_return_codes.md).

  When the fp16 variant uses this shared plan, `n` must satisfy 1 <= n < 32.

## asdBlasHSmatinvBatched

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
      <td>handle (asdBlasHandle)</td>
      <td>Input</td>
      <td>Handle of the operator.</td>
    </tr>
    <tr>
      <td>n (int64_t)</td>
      <td>Input</td>
      <td>Number of rows of matrix A in a single batch.</td>
    </tr>
    <tr>
      <td>A (aclTensor *)</td>
      <td>Input</td>
      <td><ul><li>Input matrix, corresponding to "A" in the formula.</li><li>Row-major order.</li><li>Supported data type: <code>FLOAT16</code>.</li><li>Data format: <code>ND</code>.</li><li>shape: [batchSize, n, n].</li></ul></td>
    </tr>
    <tr>
      <td>lda (int64_t)</td>
      <td>Input</td>
      <td>Memory address offset between adjacent elements of A (constrained to n in the current version).</td>
    </tr>
    <tr>
      <td>Ainv (aclTensor *)</td>
      <td>Output</td>
      <td><ul><li>Output inverse matrix.</li><li>Supported data type: <code>FLOAT16</code>.</li><li>Data format: <code>ND</code>.</li><li>shape: [batchSize, n, n].</li></ul></td>
    </tr>
    <tr>
      <td>lda_inv (int64_t)</td>
      <td>Input</td>
      <td>Memory address offset between the left and right adjacent elements of the output inverse matrix (constrained to <code>n</code> in the current version).</td>
    </tr>
    <tr>
      <td>info (aclTensor *)</td>
      <td>Input</td>
      <td><ul><li>Inversion result information of each batch matrix.</li><li>Supported data type: <code>int32_t</code>.</li><li>Data format: <code>ND</code>.</li><li>shape: [batchSize].</li></ul></td>
    </tr>
    <tr>
      <td>batchSize (int64_t)</td>
      <td>Input</td>
      <td>Number of matrices involved in real matrix inversion.</td>
    </tr>
    </tbody>
    </table>

- **Return value:**

  For details about the return values, see [SiP Return Codes](../../context/sip_return_codes.md).

## Constraints

- The `lda` and `lda_inv` parameters must be positive and equal to `n`. The `info` parameter is not enabled in the current version and is ignored.
- The input parameter `n` must satisfy 1 <= n < 32 (the fp16 variant supports only small-scale matrices; for n >= 32 scenarios, use the fp32 `asdBlasSmatinvBatched` API).
- The input parameter `batchSize` must satisfy 1 <= batchSize <= 3000.
- The `n` value used by the execution API must match the value used to create the plan; the execution `batchSize` may differ from the plan value. If `n` does not match the plan, `ACL_ERROR_INVALID_PARAM` is returned and the plan must be recreated.

## Calling Example

The example code is as follows. This sample is intended to provide a minimal implementation for quick start, development, and debugging of the operator. Its core goal is to demonstrate the core functionality of the operator using the simplest code, rather than providing production-grade security assurance. Users are advised not to directly use the example code for business purposes. If users apply the example code in their own real business scenarios and security issues occur, the users shall bear the consequences themselves.

```Cpp
#include <iostream>
#include <vector>
#include "asdsip.h"
#include "acl/acl.h"
#include "acl_meta.h"

using namespace AsdSip;

#define ASD_STATUS_CHECK(err)                                                \
    do {                                                                     \
        AsdSip::AspbStatus err_ = (err);                                     \
        if (err_ != AsdSip::ErrorType::ACL_SUCCESS) {                                      \
            std::cout << "Execute failed." << std::endl; \
            exit(-1);                                                        \
        } else {                                                             \
            std::cout << "Execute successfully." << std::endl;               \
        }                                                                    \
    } while (0)

void printTensor(const op::fp16_t *tensorData, int64_t batch, int64_t rows, int64_t cols)
{
    for (int64_t b = 0; b < batch; b++) {
        for (int64_t i = 0; i < rows; i++) {
            for (int64_t j = 0; j < cols; j++) {
                std::cout << (float)tensorData[b * rows * cols + i * cols + j] << " ";
            }
            std::cout << std::endl;
        }
        std::cout << std::endl;
    }
}

#define CHECK_RET(cond, return_expr) \
    do {                             \
        if (!(cond)) {               \
            return_expr;             \
        }                            \
    } while (0)

#define LOG_PRINT(message, ...)         \
    do {                                \
        printf(message, ##__VA_ARGS__); \
    } while (0)

int64_t GetShapeSize(const std::vector<int64_t> &shape)
{
    int64_t shapeSize = 1;
    for (auto i : shape) {
        shapeSize *= i;
    }
    return shapeSize;
}

int Init(int32_t deviceId, aclrtStream *stream)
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
    // Call aclrtMalloc to allocate device-side memory.
    auto ret = aclrtMalloc(deviceAddr, size, ACL_MEM_MALLOC_HUGE_FIRST);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclrtMalloc failed. ERROR: %d\n", ret); return ret);
    // Call aclrtMemcpy to copy the host-side data to the device-side memory.
    ret = aclrtMemcpy(*deviceAddr, size, hostData.data(), size, ACL_MEMCPY_HOST_TO_DEVICE);
    CHECK_RET(ret == ::ACL_SUCCESS, LOG_PRINT("aclrtMemcpy failed. ERROR: %d\n", ret); return ret);

    // Compute the strides of the contiguous tensor.
    std::vector<int64_t> strides(shape.size(), 1);
    for (int64_t i = shape.size() - 2; i >= 0; i--) {
        strides[i] = shape[i + 1] * strides[i + 1];
    }

    // Call the aclCreateTensor API to create an aclTensor.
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
    std::vector<op::fp16_t> tensorInAData;
    std::vector<op::fp16_t> tensorInAinvData;
    std::vector<int32_t> tensorInInfoData;
    tensorInAData.resize(tensorASize);
    tensorInAinvData.resize(tensorASize);
    tensorInInfoData.resize(batchSize);

    for (int32_t batchIdx = 0; batchIdx < batchSize; batchIdx++) {
        for (int32_t i = 0; i < n; i++) {
            for (int32_t j = 0; j < n; j++) {
                if (i == j) {
                    tensorInAData[n * n * batchIdx + n * i + j] = op::fp16_t(2.0f + batchIdx);
                } else {
                    tensorInAData[n * n * batchIdx + n * i + j] = op::fp16_t(1.0f);
                }
            }
        }
    }

    for (int32_t batchIdx = 0; batchIdx < batchSize; batchIdx++) {
        for (int32_t i = 0; i < n; i++) {
            for (int32_t j = 0; j < n; j++) {
                tensorInAinvData[n * n * batchIdx + n * i + j] = op::fp16_t(-1.0f);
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
    ret = CreateAclTensor(tensorInAData, aShape, &inputADeviceAddr, aclDataType::ACL_FLOAT16, &inputA);
    CHECK_RET(ret == ::ACL_SUCCESS, return ret);
    ret = CreateAclTensor(tensorInAinvData, ainvShape, &inputAinvDeviceAddr, aclDataType::ACL_FLOAT16, &inputAinv);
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

    ASD_STATUS_CHECK(asdBlasHSmatinvBatched(handle, n, inputA, n, inputAinv, n, inputInfo, batchSize));

    asdBlasSynchronize(handle);
    asdBlasDestroy(handle);
    if (buffer != nullptr) {
        aclrtFree(buffer);
    }

    ret = aclrtMemcpy(tensorInAinvData.data(),
        tensorASize * sizeof(op::fp16_t),
        inputAinvDeviceAddr,
        tensorASize * sizeof(op::fp16_t),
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
