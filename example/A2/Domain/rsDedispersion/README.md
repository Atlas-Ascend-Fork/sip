# rsDedispersion 示例（非相干去色散）

## 功能

脉冲星搜索里的非相干去色散（incoherent dedispersion），本质是对每个色散量做一次"按频率错位的对齐求和"：

```text
out[d, t] = sum_i data[i, t + off(d, i)]        (仅累加 0 <= t + off < nT 的部分)
off(d, i) = trunc(4.15e3 * dm[d] * (1/f_i^2 - 1/f_ref^2) / timeReso / downTimeRate)
f_ref     = freq[nF-1]                           (最高频通道)
```

- 输入 `data`：`(nF, nT)` float32，行是频率通道、列是时间采样
- 输入 `freq`：`(nF)` float32，单位 MHz，按 `i` 单调不减
- 输入 `dm`：`(nDm)` float32，色散量序列，单位 pc·cm⁻³
- 输出 `out`：`(nDm, nT)` float32

## 接口

```c
AspbStatus rsDedispersion(const aclTensor *data, const aclTensor *freq, const aclTensor *dm,
                          aclTensor *out, float timeReso, float downTimeRate,
                          void *stream, void *workSpace = nullptr);
AspbStatus rsDedispersionGetWorkspaceSize(size_t &workspaceSize);
```

`rsDedispersionGetWorkspaceSize` 返回 0：输出按 (DM 组 × 时间片) 唯一归属，每个输出元素只由一个 block 写，
不需要部分和数组，也不使用原子加。

## 运行

```bash
# 先编译安装 SiP（见仓库根 README），并 source 环境变量
export ASDSIP_HOME_PATH=<sip 安装目录>
bash build.sh                 # 默认形状 128 × 4096 × 128, dmMax=3500
bash build.sh 128 4096 128 3500   # 也可显式指定 nF nT nDm dmMax
```

示例会打印 `max_abs_diff / max_rel_diff / tolerance / PASS|FAIL` 以及中位耗时与吞吐（Gelem/s）。
容差取 `1e-5 * sqrt(nF)`：顺序累加 nF 个 float 的真实误差随 √nF 增长。

## 性能参考（Atlas A2 / CANN 9.1.0，median，单算子）

| 形状 nF×nT×nDm | 耗时 | 吞吐 | 有效带宽 |
|---|---|---|---|
| 967×1024×64 | 0.296 ms | 214 Gelem/s | 856 GB/s |
| 1024×4096×128 | 0.777 ms | 691 Gelem/s | 2765 GB/s |
| 1000×4096×1000 | 3.158 ms | 1297 Gelem/s | 5186 GB/s |

有效带宽可以超过显存带宽峰值，是因为目标芯片 L2 有 192 MB，中等规模下 data 整块驻留在 L2。
