# SiP UT、Host UT 与 Presmoke 重构说明

## 1. 目标与边界

测试执行分为三类职责：

- Host UT：在 Linux Host 上验证选例、脚本、数值比较工具和测试框架本身，不依赖 NPU。
- C++ UT：执行已编译的参数校验、负向回归和功能用例，支持 PR 定向与全量回退。
- Presmoke：依次执行 Host UT、C++ UT、Example 接口兼容测试和 ST 基础精度测试。

Example 的进程成功只代表接口兼容，不能代替 ST 数值校验。基础精度用例在
`tests/st/`，声明集中在 `tests/common/cases.json`。每个公开算子对应一个小规模、确定性
Host golden 或等价残差/排列判据。

## 2. PR 变更驱动选例

CI 的 OBS 下载步骤将变更文件写入 checkout 根目录的 `pr_filelist.txt`，构建脚本以仓库
根目录定位该清单。三类设备测试共用 `tests/common/pr_test_selection.py`，
按声明的源码前缀关联算子：

- UT 执行相关完整 GTest suite，包括负向回归；
- ST 执行声明的精确基础精度用例；
- Example 执行关联的示例源码。若所选接口缺少 Example，则 Example 回退全量，ST 仍可定向；
- 公共头文件、构建文件、未知路径、歧义路径、清单缺失或损坏均回退全量；
- 仅明确识别的文档变更可跳过设备测试，且必须有机器可读的显式记录。

UT 的 suite 过滤使用 `Suite.*`，ST 的用例过滤使用完整 `Suite.Case`。不能混用这两种粒度。

## 3. 真实执行与 XML 门禁

UT 先通过 `--gtest_list_tests` 和最终 GTest 过滤器生成预期用例清单，然后执行分片。
新执行开始前删除旧的成功汇总，失败或未执行时不能遗留上一轮报告。
`tests/ut/merge_reports.py` 对每个分片的 XML 与预期清单逐一对账，检查：

1. XML 存在且可解析；
2. 用例执行集合与预期完全一致，不缺失、不越界、不重复；
3. 用例恰好执行一次；
4. `failure`、`error`、`skipped`、`notrun` 均失败；
5. 非架构原因的零预期用例不能冒充通过；只有正向过滤确实发现已编译用例、最终全部被非目标架构过滤时，才允许显式空计划。

UT 分片并行失败不再用串行复跑覆盖原结果。只有首次执行的所有记录满足门禁才通过。

ST 默认在一个 GTest 进程中执行当前选中的全部精确用例，并按 XML 拆分每例结果、XML、
标准输出、标准错误和实际耗时。每轮执行先清理对应报告的 `st_logs`，不沿用旧轮次 XML。
批量 XML 必须与预期集合完全一致，缺失、额外、重复、
`failure`、`error`、`skipped`、`notrun` 子节点，以及 GTest 的 `status="notrun"` 或非
`completed` 的 `result` 属性均不能计为通过；进程返回非零时，即使某条 XML
记录没有失败子节点，该用例也判定失败。ST 报告中的 `results` 才是实际执行记录，只有这些
记录可计入真实精度通过数；`execution_mode` 和 `process_count` 记录实际执行方式与进程数。
`--fail-fast` 保留逐例独立进程、首错停止语义，不能通过批量执行继续运行失败后的用例。
默认批量模式沿用每例超时上限并按用例数求和，不通过缩短单例时限换取提速。

## 4. 架构门控

- `arch22` 对应 910B/910_93 系列；`arch35` 对应 Ascend 950。
- runner 依次探测：请求设备的 `npu-smi` Chip Name（Board ID 后备）、其余设备号、
  `npu-smi info` 聚合表、最后回退 `build.sh` 设备探针导出的 `ASDSIP_SOC_VERSION`
  （CI 容器内 npu-smi 与 ACL 设备号可能不一致，UT 作业曾因此报 215）；
  `ASDSIP_ARCH` 可显式覆盖。
- 探测失败、未知芯片、未知架构标签均 fail-closed。
- 算子级 `requires_arch` 和 UT 精确用例级 `ut_arch_cases` 在执行前过滤。
- 非目标架构用例显式跳过并返回成功，不计入真实执行/精度通过数。
- 所有选中用例均为非目标架构时，同样显式跳过并返回成功。
- C++ 内部的防御性 `GTEST_SKIP` 保留，但执行计划应提前排除已声明的架构用例；其他内部
  skip 仍会导致 UT/ST 失败。

当前仓库的 FftShift/IfftShift 基础精度用例要求 arch35。补充半精度批量求逆覆盖后，910B
全量 ST 的合法报告应为 51 个真实精度用例通过、2 个架构跳过，不能描述为 53 个真实通过。

## 5. 构建与执行提效

- 测试构建默认复用 CMake 对象缓存，`SIP_CLEAN_BUILD=1` 可强制干净构建；
- UT 测试源码不使用 `<filesystem>`：Presmoke 作业使用 devtoolset-7（GCC 7.3），
  其标准库不提供该头文件，目录探测统一走 `test_common.h` 的 POSIX `PathExists`；
- UT/ST 共用一次工程构建，新增基础精度源文件由 `sip_precision_sources` 对象库复用；
- 测试构建不生成 release `.run` 安装包，Example 直接使用 `output/` 中的头文件和库；
- UT 保留用例间设备上下文，默认使用两个 GTest 分片；`UT_SHARDS` 可调整；
- ST 默认复用一次 GTest 进程，保留已有用例内显式设备复位；快速失败模式仍逐例执行；
- 所有分片和批量 XML 仍执行严格对账，性能优化不能降低拦截强度；
- Presmoke 三级裁剪（910B 目标）：
  1. **内核目标裁剪**：`fn_smoke_prune_kernel_targets` 在设备环境解析后、构建前，
     按 SoC 删除非在位架构的内核 CMake 目标（`SMOKE_PRUNE_KERNELS=off` 逃生）；
  2. **示例编译并行**：`scripts/build_test.sh` 对 Example 编译改用并行 make；
  3. **移除内嵌 UT**：C++ UT 是独立 CI 作业，presmoke 不再重复执行（issue:
     presmoke 与 UT 为不同任务），Host UT 保留为秒级门禁。
- 泛化冒烟用例（每算子 20 条 ST）通过 `cases.json` 的 `st_tests` 列表声明，
  runner 将全部精确用例名并入单进程 gtest 批；`ut_arch_cases` 的用例级架构
  门控同样在批前过滤为显式 `architecture_skips`，避免 GTest SKIP 被 XML 门禁记失败。

## 6. 常用命令

```bash
# Host UT
python3 tests/host/run_host_ut.py

# PR 清单驱动的 C++ UT；缺失/非法清单回退全量
bash build.sh ut

# 强制全量 C++ UT
UT_FILTER_MODE=full bash build.sh ut

# 全量 ST
bash build.sh st

# PR 定向 Presmoke：Host UT + C++ UT + Example + ST
bash build.sh smoke_pr

# 全量 Presmoke
bash build.sh smoke_all
```

提交前必须运行完整 pre-commit。新增或修改 Python 测试框架代码时，Host UT 钩子也会执行，
避免只在本地手工运行而遗漏回归。

## 7. 本地验证基线（910B，CANN 9.3）

泛化用例落地后的最新基线：全量 ST 1036 个真实精度用例通过（51 个 golden +
约 985 条泛化 sweep）、3 个 arch35 用例显式跳过，单进程 332 秒（910B，CANN 9.3）。

- 本轮冒烟覆盖与 ST 提效使用同一新构建制品对照：51 个真实精度用例通过、2 个
  arch35 用例显式跳过；逐例模式 51 个执行进程、142.013 秒，默认批量模式 1 个执行
  进程、17.690 秒，节省 124.323 秒（约 87.5%）。该对照不是端到端 Presmoke 耗时。
  批量逐例的 `time`/`wall_time` 采用 GTest 单例执行时间，完整进程耗时单独保存在
  `st_logs/batch_metadata.json`，不能把整批墙钟时间重复累计到每例。
- 两条最终 Presmoke 的 Host UT 均为 206 passed、2 subtests passed；
- PR Presmoke：269 个真实 C++ UT 通过，10 个精确架构排除，0 failure/error/skip；
  53 个 Example 通过、0 失败；49 个 ST 真实精度通过，2 个 arch35 用例显式跳过；总耗时 617 秒；
- 全量 Presmoke：490 个真实 C++ UT 通过，10 个精确架构排除，0 failure/error/skip；
  53 个 Example 通过、0 失败；49 个 ST 真实精度通过，2 个 arch35 用例显式跳过；总耗时 610 秒；
- 冻结构建脚本后的复用构建全量 UT 为 69 秒，只构建并执行一轮 UT。
- 原始 CI 日志的作业起止耗时：UT 1459.836 秒，Presmoke 1244.277 秒。该口径包含第三方依赖下载、
  完整工程构建和安装，不能与本地增量 UT 时间直接计算同环境加速比。

并行 UT 中两次出现 `TestBlasStrmmPositive.TriUpperLeftMultiTileM130` 的 NaN 相对误差失败，
单用例连续 20 次及后续完整链路执行通过。首次失败报告已保留，失败轮次不会作为通过结论；
未通过自动复跑、扩大容差或修改生产代码消除该记录，保留为并行稳定性观察项。

以上数字仅对本次列出的设备与环境有效。950 用例和 CI 其他 CANN 版本仍需在对应环境验证，
不能用架构跳过替代真实精度结论。
