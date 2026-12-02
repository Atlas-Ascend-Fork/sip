# 信号处理加速库AsdInterpWithCoeffOperation C++ Demo

## 介绍

该目录下为信号处理加速库AsdInterpWithCoeffOperation C++调用示例。

## 功能说明

- 算子功能：支持向量插值操作能力，主要用于数据符号的信道估计，或者均衡系数插值。
- 计算公式：
    $$
    y[b,i,j] = \sum_{k=0}^{nRs-1} \text{coefficient}[b,i,k] \cdot x[b,k,j]
    $$

    其中 $x$ 的shape为 `[batch, nRs, totalSubcarrier]`，
    $\text{coefficient}$ 的shape为 `[batch, 14-nRs, nRs]`，
    $y$ 的shape为 `[batch, 14-nRs, totalSubcarrier]`。求和沿参考信号维 $nRs$ 进行。
    - $b = 0, 1, \dots, batch-1$ 为批次索引
    - $i = 0, 1, \dots, 14-nRs-1$ 为输出位置索引
    - $j = 0, 1, \dots, totalSubcarrier-1$ 为子载波索引
    - $k = 0, 1, \dots, nRs-1$ 为参考信号索引

## 使用说明

### 环境配置

 - 配置CANN环境变量

    ```sh
    source [CANN安装路径]/set_env.sh
    ```

    默认：source /usr/local/Ascend/ascend-toolkit/set_env.sh

### SiP编译

 - 用户应进入SiP根目录，执行如下指令进行信号处理加速库的编译，并设置加速库环境变量。

    ```sh
    SiP_root_path="$(git rev-parse --show-toplevel)" || exit 1
    cd "${SiP_root_path:?Set the repository root path first}" || exit 1
    bash build.sh
    source output/set_env.sh
    ```

    特别说明：
    - 上述编译方式仅支持编译通过git下载的加速库，以zip压缩包方式下载的加速库不支持该编译方式；
    - 由于编译过程需要联网下载依赖库，因此编译环境需要联网；
    - 该编译过程包括获取ascend-boost-comm（昇腾分布式通信加速库）组件并编译该组件，和编译信号加速库两个步骤。更多命令介绍可查看SiP仓库的[build.sh](../../../../build.sh)文件。

 - 更多编译命令说明请参考[编译与构建](../../../../docs/compilation_build.md)

### 运行demo

- 进入 `example` 目录并执行构建脚本。

    ```sh
    cd  ${示例所在目录}
    bash build.sh
    ```

## 额外说明

示例中生成的数据不代表实际场景，可根据具体使用场景进行数据修改。

## 产品支持情况

适用于Atlas A2/A3 训练系列产品、Atlas 800I A2 推理产品、Atlas A3 推理系列产品。
