# rsDedispersion

## 产品支持情况

<!-- npu="950" id1 -->
- <term>Ascend 950PR&950DT系列产品</term>：不支持
<!-- end id1 -->

<!-- npu="A3" id2 -->
- <term>Atlas A3系列产品</term>：不支持
<!-- end id2 -->

<!-- npu="910b" id3 -->
- <term>Atlas A2系列产品</term>：支持
<!-- end id3 -->

<!-- npu="310b" id4 -->
- <term>Atlas 200I/500 A2推理产品</term>：不支持
<!-- end id4 -->

<!-- npu="310p" id5 -->
- <term>Atlas推理系列产品</term>：不支持
<!-- end id5 -->

<!-- npu="910" id6 -->
- <term>Atlas训练系列产品</term>：不支持
<!-- end id6 -->

## 功能说明

- 接口功能：\
rsDedispersionGetWorkspaceSize：计算rsDedispersion算子所需的workspace大小。\
rsDedispersion：实现非相干去色散（incoherent dedispersion，即按频率错位对齐求和），
输入多通道时频谱与色散量序列，输出各色散量下的时间序列积分结果。
- 计算公式：

  $$
  out(d,t)=\sum_{i=0}^{nF-1} data\bigl(i,\ t+off(d,i)\bigr)
  $$

  $$
  off(d,i)=trunc\left(\frac{4150 \cdot dm(d) \cdot \left(\frac{1}{f_i^2}-\frac{1}{f_{ref}^2}\right)}{timeReso \cdot downTimeRate}\right)
  $$

  其中，`i` 为频率通道索引，`d` 为色散量（DM）索引，`f_i` 为第 i 个通道的中心频率（MHz），
  `f_ref` 取 `freq[nF-1]`（最高频通道），`timeReso` 为采样时间间隔（ms），`downTimeRate` 为时间降采样倍数。\
  仅累加满足 `0 <= t + off(d,i) < nT` 的项，越界部分裁剪（等价于在两端补零）。

- 示例：\
输入“data”为（nF=2, nT=4）：

  ```text
  [[1, 2, 3, 4],
   [5, 6, 7, 8]]
  ```

  输入“freq”为 `[1000, 1750]`，输入“dm”为 `[0, 62]`，timeReso=0.1，downTimeRate=1。\
  以 f_ref=1750 为参考，通道 0 的偏移 off(d=1,i=0) = trunc(4150*62*(1/1e6-1/3062500)/0.1) = 1，
  通道 1 偏移恒为 0，因此输出“out”为（nDm=2, nT=4）：

  ```text
  [[1+5, 2+6, 3+7, 4+8],
   [2+5, 3+6, 4+7, 0+8]]
  ```

## 函数原型

若需使用“rsDedispersion”算子，需先调用“rsDedispersionGetWorkspaceSize”接口获取计算所需workspace大小，
再调用“rsDedispersion”接口执行计算。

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

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 880px"><colgroup>
    <col style="width: 250px">
    <col style="width: 120px">
    <col style="width: 510px">
  </colgroup>
  <thead>
      <tr>
        <th>参数名</th>
        <th>输入/输出</th>
        <th>描述</th>
      </tr></thead>
  <tbody>
    <tr>
      <td>workspaceSize（size_t &）</td>
      <td>输出</td>
      <td>workspace的地址。本算子不使用workspace，返回值为0。</td>
    </tr>
  </tbody>
    </table>
- **返回值**：

  返回状态码，具体参见[SiP返回码](../../context/sip_return_codes.md)。

## rsDedispersion

- **参数说明：**

  <table style="undefined;table-layout: fixed; width: 880px"><colgroup>
    <col style="width: 250px">
    <col style="width: 120px">
    <col style="width: 510px">
  </colgroup>
  <thead>
      <tr>
        <th>参数名</th>
        <th>输入/输出</th>
        <th>描述</th>
      </tr></thead>
  <tbody>
    <tr>
      <td>data（aclTensor *）</td>
      <td>输入</td>
      <td>待去色散的时频数据，形状为(nF, nT)，数据类型支持FLOAT32，不支持非连续的Tensor。</td>
    </tr>
    <tr>
      <td>freq（aclTensor *）</td>
      <td>输入</td>
      <td>各通道中心频率，形状为(nF)，数据类型支持FLOAT32，要求按通道索引单调不减且均为正数。</td>
    </tr>
    <tr>
      <td>dm（aclTensor *）</td>
      <td>输入</td>
      <td>色散量序列，形状为(nDm)，数据类型支持FLOAT32，单位为pc·cm<sup>-3</sup>。dm 需为有限值（NaN/Inf 为非法输入）：对应 DM 行的输出整行为 0 且接口返回成功。</td>
    </tr>
    <tr>
      <td>out（aclTensor *）</td>
      <td>输出</td>
      <td>去色散结果，形状为(nDm, nT)，数据类型支持FLOAT32，不支持非连续的Tensor。</td>
    </tr>
    <tr>
      <td>timeReso（float）</td>
      <td>输入</td>
      <td>采样时间间隔，单位ms，需大于0。</td>
    </tr>
    <tr>
      <td>downTimeRate（float）</td>
      <td>输入</td>
      <td>时间降采样倍数，小于等于0时按1处理。</td>
    </tr>
    <tr>
      <td>stream（void *）</td>
      <td>输入</td>
      <td>算子执行流。</td>
    </tr>
    <tr>
      <td>workSpace（void *）</td>
      <td>输入</td>
      <td>workspace地址，可为nullptr（本算子不需要workspace）。</td>
    </tr>
  </tbody>
    </table>
- **返回值**：

  返回状态码，具体参见[SiP返回码](../../context/sip_return_codes.md)。

## 约束说明

- nF、nT、nDm 均需大于等于1；out 的形状需与 (nDm, nT) 一致。
- data、freq、dm、out 的数据类型必须一致且为FLOAT32；当前版本不支持FLOAT16/BFLOAT16。
- freq 需按通道索引单调不减，否则计算结果无物理意义；参考通道固定取 freq[nF-1]。
- freq 各元素需为正有限值（含参考通道 freq[nF-1]）；宿主入口不校验 freq 取值，以下情形接口
  均返回成功：freq 元素为 0 或 NaN（含数值下溢使平方积为 0）时该通道被静默跳过，参考通道
  freq[nF-1] 为 0 或 NaN 时所有通道均被跳过、输出整体为全零；freq 元素为负值时不会被跳过，
  会按错误偏移参与累加、静默输出错误结果。
- dm 需为有限值（NaN/Inf 为非法输入）：dm 为 NaN/Inf 时对应 DM 行的全部频率通道偏移无定义，
  输出该行整行为 0 且接口返回成功，调用方需保证输入数值域合法。
- 偏移量按截断（trunc）取整，越界部分裁剪；调用方应与其它实现（如 PRESTO/dedisperse）保持同一取整口径。
- 单次最多使用该芯片的全部向量核（Atlas A2训练系列产品为40个），blockDim 由 tiling 自动选取，无需在参数中指定。
- 本算子不使用workspace。

## 调用示例

```cpp
size_t workspaceSize = 0;
auto ret = AsdSip::rsDedispersionGetWorkspaceSize(workspaceSize);
// ... 创建 data(nF,nT) / freq(nF) / dm(nDm) / out(nDm,nT) 四个 aclTensor ...
ret = AsdSip::rsDedispersion(data, freq, dm, out, /*timeReso=*/0.1f,
                             /*downTimeRate=*/1.0f, stream, nullptr);
```

完整可运行示例见 `example/A2/Domain/rsDedispersion/example_rsDedispersion.cpp`。
