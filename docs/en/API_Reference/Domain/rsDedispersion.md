# rsDedispersion

## Applicable Product

|Product             |  Supported  |
|:-------------------------|:----------:|
|  <term>Atlas 200I/500 A2 inference products</term>    |     ×    |
|  <term>Atlas inference products</term>    |     ×    |
|  <term>Atlas training products</term>    |     ×    |
|  <term>Atlas A3 training products/Atlas A3 inference products</term>   |     ×    |
|  <term>Atlas A2 training products/Atlas A2 inference products</term>     |     √    |
|  <term>Ascend 950PR/Ascend 950DT</term>   |     ×  |

## Function Description

- API function:\
`rsDedispersionGetWorkspaceSize`: Computes the workspace size required by the `rsDedispersion` operator.\
`rsDedispersion`: Performs incoherent dedispersion (delay-and-sum alignment by frequency offset). It takes a multi-channel time-frequency spectrum and a dispersion measure (DM) sequence as inputs, and outputs the integrated time series for each DM.
- Formula:

  $$
  out(d,t)=\sum_{i=0}^{nF-1} data\bigl(i,\ t+off(d,i)\bigr)
  $$

  $$
  off(d,i)=trunc\left(\frac{4150 \cdot dm(d) \cdot \left(\frac{1}{f_i^2}-\frac{1}{f_{ref}^2}\right)}{timeReso \cdot downTimeRate}\right)
  $$

  where `i` is the frequency channel index, `d` is the dispersion measure (DM) index, `f_i` is the center frequency (MHz) of channel i,
  `f_ref` is `freq[nF-1]` (the highest-frequency channel), `timeReso` is the sampling time interval (ms), and `downTimeRate` is the time downsampling factor.\
  Only terms satisfying `0 <= t + off(d,i) < nT` are accumulated; out-of-range terms are clipped (equivalent to zero-padding at both ends).

- Example:\
The input `data` is (nF=2, nT=4):

  ```text
  [[1, 2, 3, 4],
   [5, 6, 7, 8]]
  ```

  The input `freq` is `[1000, 1750]`, the input `dm` is `[0, 62]`, timeReso=0.1, and downTimeRate=1.\
  With f_ref=1750 as the reference, the offset of channel 0 is off(d=1,i=0) = trunc(4150*62*(1/1e6-1/3062500)/0.1) = 1,
  and the offset of channel 1 is always 0. Therefore, the output `out` is (nDm=2, nT=4):

  ```text
  [[1+5, 2+6, 3+7, 4+8],
   [2+5, 3+6, 4+7, 0+8]]
  ```

## Function Prototype

To use the `rsDedispersion` operator, first call `rsDedispersionGetWorkspaceSize` to obtain the required workspace size, and then call `rsDedispersion` to execute the computation.

```cpp
AspbStatus rsDedispersionGetWorkspaceSize(
  size_t &                   workspaceSize)
```

```cpp
AspbStatus rsDedispersion(
  const aclTensor *          data,
  const aclTensor *          freq,
  const aclTensor *          dm,
  aclTensor *                out,
  float                      timeReso,
  float                      downTimeRate,
  void *                     stream,
  void *                     workSpace = nullptr)
```

## rsDedispersionGetWorkspaceSize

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
      <td>workspaceSize (size_t &)</td>
      <td>Output</td>
      <td>Address of the workspace. This operator does not use a workspace, and the return value is 0.</td>
    </tr>
  </tbody>
    </table>
- **Return value:**

  For details about the return values, see [SiP Return Codes](../../context/sip_return_codes.md).

## rsDedispersion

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
      <td>data (aclTensor *)</td>
      <td>Input</td>
      <td>Time-frequency data to be dedispersed, with a shape of (nF, nT). Supported data type: FLOAT32. Non-contiguous tensors are not supported.</td>
    </tr>
    <tr>
      <td>freq (aclTensor *)</td>
      <td>Input</td>
      <td>Center frequency of each channel, with a shape of (nF). Supported data type: FLOAT32. The values must be monotonically non-decreasing by channel index and all positive.</td>
    </tr>
    <tr>
      <td>dm (aclTensor *)</td>
      <td>Input</td>
      <td>Dispersion measure sequence, with a shape of (nDm). Supported data type: FLOAT32. Unit: pc·cm<sup>-3</sup>. dm must be finite values; NaN/Inf are invalid inputs, for which the entire corresponding DM row of the output is 0.</td>
    </tr>
    <tr>
      <td>out (aclTensor *)</td>
      <td>Output</td>
      <td>Dedispersion result, with a shape of (nDm, nT). Supported data type: FLOAT32. Non-contiguous tensors are not supported.</td>
    </tr>
    <tr>
      <td>timeReso (float)</td>
      <td>Input</td>
      <td>Sampling time interval, in ms. The value must be greater than 0.</td>
    </tr>
    <tr>
      <td>downTimeRate (float)</td>
      <td>Input</td>
      <td>Time downsampling factor. Values less than or equal to 0 are treated as 1.</td>
    </tr>
    <tr>
      <td>stream (void *)</td>
      <td>Input</td>
      <td>Operator execution stream.</td>
    </tr>
    <tr>
      <td>workSpace (void *)</td>
      <td>Input</td>
      <td>Address of the workspace, which can be nullptr (this operator does not require a workspace).</td>
    </tr>
  </tbody>
    </table>
- **Return value:**

  For details about the return values, see [SiP Return Codes](../../context/sip_return_codes.md).

## Constraints

- nF, nT, and nDm must be greater than or equal to 1; the shape of out must be consistent with (nDm, nT).
- The data types of data, freq, dm, and out must be the same and set to FLOAT32; FLOAT16/BFLOAT16 are not supported in the current version.
- freq must be monotonically non-decreasing by channel index; otherwise, the computation result is physically meaningless. The reference channel is fixed to freq[nF-1].
- dm must be finite values (NaN/Inf are invalid inputs): when dm contains NaN/Inf, the frequency-channel offsets of the corresponding DM row are undefined; the entire row of the output is 0 and the API still returns success. Callers must ensure the input values are valid.
- Offsets are rounded by truncation and out-of-range parts are clipped. Callers should keep the same rounding convention as other implementations (such as PRESTO/dedisperse).
- A single invocation uses at most all vector cores of the chip (40 for Atlas A2 training products). blockDim is automatically selected by tiling and does not need to be specified in parameters.
- This operator does not use a workspace.

## Calling Example

```cpp
size_t workspaceSize = 0;
auto ret = AsdSip::rsDedispersionGetWorkspaceSize(workspaceSize);
// ... Create four aclTensors: data(nF,nT) / freq(nF) / dm(nDm) / out(nDm,nT) ...
ret = AsdSip::rsDedispersion(data, freq, dm, out, /*timeReso=*/0.1f,
                             /*downTimeRate=*/1.0f, stream, nullptr);
```

For the complete runnable example, see `example/A2/Domain/rsDedispersion/example_rsDedispersion.cpp`.
