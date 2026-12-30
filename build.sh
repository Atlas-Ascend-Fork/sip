#!/bin/bash
#
# Copyright (c) 2025 Huawei Technologies Co., Ltd.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#

set -e

function fn_init_use_cxx11_abi()
{
    res=$(python3 -c "import torch" &> /dev/null || echo "torch_not_exist")
    if [ "$res" == "torch_not_exist" ]; then
        echo "Warning: Torch is not installed!"
        [[ "$USE_CXX11_ABI" == "" ]] && USE_CXX11_ABI=ON
        echo "USE_CXX11_ABI=$USE_CXX11_ABI"
        return 0
    fi

    if [ "$USE_CXX11_ABI" == "" ]; then
        if [ "$(python3 -c 'import torch; print(torch.compiled_with_cxx11_abi())')" == "True" ]; then
            USE_CXX11_ABI=ON
        else
            USE_CXX11_ABI=OFF
        fi
    fi
    echo "USE_CXX11_ABI=$USE_CXX11_ABI"
}

function fn_build_mki()
{
    cd $MKI_ROOT
    [[ -d "$MKI_ROOT"/build ]] && rm -rf "$MKI_ROOT/build"
    [[ -d "$MKI_ROOT"/output ]] && rm -rf "$MKI_ROOT/output"

    echo  "current commid id of ascend-boost-comm: $(git rev-parse HEAD)"

    build_options="--use_cxx11_abi=0"
    bash scripts/build.sh $build_options
}

function fn_build_ops_fft_from_src()
{
    # ops-fft 源码级联编译, 联合构建的唯一制品来源:
    #   源码仓默认 3rdparty/ops-fft-src (缺失自动 clone, OPS_FFT_SRC_DIR 可指定外部源码),
    #   产物收编回 3rdparty/ops-fft/ 布局, 不入库, 每次由源码重新产出
    local soc=$1
    local src_dir=${OPS_FFT_SRC_DIR:-${THIRD_PARTY_DIR}/ops-fft-src}
    local pkg=${THIRD_PARTY_DIR}/ops-fft

    local url_proto=https://
    local url_host=gitcode.com
    local src_url=${OPS_FFT_SRC_URL:-${url_proto}${url_host}/cann/ops-fft.git}
    local src_ref=${OPS_FFT_SRC_REF:-master}
    # 来源白名单: 仅允许官方 gitcode/cann 命名空间, 拒绝任意仓库;
    # 顺带消除 src_url 以'-'开头被 git 当作选项解析的参数注入面
    case "${src_url}" in
        https://gitcode.com/cann/*) ;;
        *) echo "[ERROR] ops-fft: refused non-official src_url=${src_url}"; return 1 ;;
    esac
    # 注意: url/ref 的 local 声明从原 if 块内移出, 复用已有目录的路径也需要这两个变量
    if [ ! -f ${src_dir}/build.sh ]; then
        if [ ${src_dir} != ${THIRD_PARTY_DIR}/ops-fft-src ]; then
            echo "[ERROR] ops-fft: OPS_FFT_SRC_DIR=${OPS_FFT_SRC_DIR} 无 build.sh"
            return 1
        fi
        echo "ops-fft: clone source repo (${src_url} @ ${src_ref}) -> ${src_dir}"
        git clone -b ${src_ref} ${src_url} ${src_dir} || return 1
    fi
    # 留痕回显: 显示实际使用的来源/分支/提交(仅记录不拦截; 非 git 目录显示 unknown)
    echo "ops-fft: source url=${src_url} ref=${src_ref} branch=$(git -C ${src_dir} rev-parse --abbrev-ref HEAD 2>/dev/null || echo unknown) head=$(git -C ${src_dir} rev-parse --short HEAD 2>/dev/null || echo unknown) commit=$(git -C ${src_dir} log -1 --format=%s HEAD 2>/dev/null || echo unknown)"

    # 兼容补丁: 部分 CANN 的 bisheng 不含 tikcfw 内部头文件路径, 上游修复前由本仓携带, 已含修复时跳过
    local patch=${CODE_ROOT}/scripts/patches/ops-fft-tikcfw-include.patch
    if [ -f ${patch} ] && ! grep -q "sip-joint v2" ${src_dir}/CMakeLists.txt; then
        git -C ${src_dir} apply ${patch} || return 2
        echo "ops-fft: applied tikcfw include patch v2"
    fi

    # 旧 build 缓存跨 CANN 版本复用会混用编译器与头文件, 每次全量重配;
    # 子构建 cmake 配置/编译器路径对齐当前 ASCEND_HOME_PATH
    rm -rf "${src_dir}/build"
    local ascend_cmake_prefix=""
    local cmake_dir
    for cmake_dir in ${ASCEND_HOME_PATH}/lib64/cmake ${ASCEND_HOME_PATH}/${HOSTTYPE}-linux/lib64/cmake; do
        if [ -d ${cmake_dir} ]; then
            ascend_cmake_prefix=${ascend_cmake_prefix}:${cmake_dir}
        fi
    done

    echo "ops-fft: build from source (soc=${soc}, head=$(git -C ${src_dir} rev-parse --short HEAD 2>/dev/null || echo unknown))"
    ( cd ${src_dir} && \
        CMAKE_PREFIX_PATH=${ascend_cmake_prefix#:}${CMAKE_PREFIX_PATH} \
        PATH=${ASCEND_HOME_PATH}/bin:${PATH} \
        bash build.sh --soc=${soc} -j${BUILD_JOBS:-$(nproc)} ) || return 1

    local so=${src_dir}/build/libcann_ops_fft.so
    if [ ! -f ${so} ]; then
        echo "[ERROR] ops-fft: source build finished but ${so} not found"
        return 1
    fi

    rm -rf "${pkg}/lib/${soc}"   # 清理历史残留 so/悬空软链, 防混入收编制品与 filelist.csv
    mkdir -p ${pkg}/lib/${soc} ${pkg}/include
    cp -af ${src_dir}/build/libcann_ops_fft.so* ${pkg}/lib/${soc}/ || return 1
    cp -f ${src_dir}/include/cann_ops_fft.h ${pkg}/include/ || return 1

    local cann_ver=$(sed -n 's/^Version=//p' ${ASCEND_HOME_PATH}/compiler/version.info 2>/dev/null || echo unknown)
    cat > ${pkg}/lib/${soc}/manifest.info <<EOF
soc=${soc}
abi=${USE_CXX11_ABI}
cann_version=${cann_ver}
cann_path=${ASCEND_HOME_PATH}
source_head=$(git -C ${src_dir} rev-parse HEAD 2>/dev/null || echo unknown)
so_md5sum=$(md5sum ${pkg}/lib/${soc}/libcann_ops_fft.so | awk '{print $1}')
EOF
    echo "ops-fft: artifacts -> ${pkg}/lib/${soc}/"
    return 0
}

function fn_select_ops_fft_soc()
{
    # 自动推导 ops-fft 编译目标 SoC (不提供手动开关):
    #   仅启用 910b/950 之一 → 跟随该目标; 均启用 → 按构建机架构 (aarch64→910B, x86_64→950); 均未启用 → 输出空, 跳过联合构建
    local targets
    targets=$(python3 -c "import sys; sys.path.insert(0, '${CODE_ROOT}/scripts'); \
import build_util; print(' '.join(build_util.get_build_target_list()))" 2>/dev/null)
    local has_910b=0
    local has_950=0
    [[ ${targets} == *"ascend910b"* ]] && has_910b=1
    [[ ${targets} == *"ascend950"* ]] && has_950=1

    if [ ${has_910b} -eq 1 ] && [ ${has_950} -eq 0 ]; then
        echo "Ascend910B"
    elif [ ${has_950} -eq 1 ] && [ ${has_910b} -eq 0 ]; then
        echo "Ascend950"
    elif [ ${has_910b} -eq 1 ] && [ ${has_950} -eq 1 ]; then
        if [ ${HOSTTYPE} = aarch64 ]; then
            echo "Ascend910B"
        else
            echo "Ascend950"
        fi
    fi
}

function fn_prepare_ops_fft_package()
{
    # ops-fft 联合构建为显式开启(--use_ops_fft), 默认不构建;
    # 制品由源码级联编译产出 (fn_build_ops_fft_from_src), 失败即报错终止
    if [ ${USE_OPS_FFT} != ON ]; then
        echo "ops-fft: 未开启联合构建 (需要时加 --use_ops_fft)"
        export OPS_FFT_PKG_VALID=0
        return 0
    fi
    local pkg=${THIRD_PARTY_DIR}/ops-fft
    local soc
    soc=$(fn_select_ops_fft_soc)
    if [ -z ${soc} ]; then
        echo "[ERROR] ops-fft: --use_ops_fft 但 build targets 不含 ascend910b/ascend950"
        exit 1
    fi
    export OPS_FFT_SOC=${soc}   # 导出供 cmake 选择制品目录

    # 前置依赖检查: cmake 命令与 ASC cmake 模块 (asc-config) 仅部分 CANN 环境提供, 缺失即报错终止
    local prereq_missing=0
    local prereq_msg=""
    if ! command -v cmake > /dev/null 2>&1; then
        prereq_missing=1
        prereq_msg="当前环境无 cmake 命令"
    else
        local asc_cfg=0
        local cfg_dir
        for cfg_dir in ${ASCEND_HOME_PATH}/lib64/cmake ${ASCEND_HOME_PATH}/${HOSTTYPE}-linux/lib64/cmake; do
            if [ -f ${cfg_dir}/asc-config.cmake ]; then
                asc_cfg=1
                break
            fi
        done
        if [ ${asc_cfg} -eq 0 ]; then
            prereq_missing=1
            prereq_msg="当前 CANN (${ASCEND_HOME_PATH}) 未提供 ASC cmake 模块"
        fi
    fi
    if [ ${prereq_missing} -ne 0 ]; then
        echo "================================================================================"
        echo "[ERROR] ops-fft: ${prereq_msg}, 无法执行源码级联编译"
        echo "================================================================================"
        exit 1
    fi

    local rc=0
    fn_build_ops_fft_from_src ${soc} || rc=$?
    if [ ${rc} -ne 0 ]; then
        echo "================================================================================"
        echo "[ERROR] ops-fft: source build failed, 排查 OPS_FFT_SRC_DIR/网络后重试"
        echo "================================================================================"
        exit 1
    fi

    local so=${pkg}/lib/${soc}/libcann_ops_fft.so
    local manifest=${pkg}/lib/${soc}/manifest.info

    # 逐项校验: soc/arch 为硬门禁; cann_version/abi 仅信息性记录 (ABI 向后兼容, 不影响二进制兼容)
    local host_arch=${HOSTTYPE}
    local so_arch="unknown"
    # 读 ELF 头 e_machine 判定制品架构 (偏移 18, 小端: b7 00 -> AArch64, 3e 00 -> x86-64), 读不到保持 unknown
    case $(od -An -tx1 -j18 -N2 ${so} 2>/dev/null | tr -d ' \n') in
        b700) so_arch="aarch64" ;;
        3e00) so_arch="x86_64" ;;
    esac
    local mismatch=""
    if [ ! -f ${so} ]; then
        mismatch="so 缺失: ${so}"
    elif [ ! -f ${manifest} ]; then
        mismatch="manifest 缺失: ${manifest}"
    elif ! grep -q "^soc=${soc}$" ${manifest}; then
        mismatch="soc 不匹配 (需 ${soc}, manifest: $(grep '^soc=' ${manifest}))"
    elif [ ${so_arch} != unknown ] && [ ${so_arch} != ${host_arch} ]; then
        mismatch="arch 不匹配 (本机 ${host_arch}, 制品 ${so_arch}: ${so})"
    fi

    if [ ${#mismatch} -eq 0 ]; then
        echo "ops-fft package ready (source build): ${so} (soc=${soc}, arch=${so_arch})"
        export OPS_FFT_PKG_VALID=1
        return 0
    fi

    echo "================================================================================"
    echo "[ERROR] ops-fft package validation failed: ${mismatch}"
    echo "================================================================================"
    exit 1
}

function fn_collect_ops_fft_artifacts()
{
    local pkg=${THIRD_PARTY_DIR}/ops-fft
    local soc=${OPS_FFT_SOC}
    if [ ${OPS_FFT_PKG_VALID} != 1 ]; then
        return
    fi
    mkdir -p ${OUTPUT_DIR}/lib ${OUTPUT_DIR}/include
    cp -af ${pkg}/lib/${soc}/libcann_ops_fft.so* ${OUTPUT_DIR}/lib/
    cp -f ${pkg}/include/cann_ops_fft.h ${OUTPUT_DIR}/include/
    echo "collect ops-fft artifacts: libcann_ops_fft.so, cann_ops_fft.h -> ${OUTPUT_DIR}"
}

function fn_make_run_package()
{
    if [ $( uname -a | grep -c -i "x86_64" ) -ne 0 ]; then
        echo "it is system of x86_64"
        ARCH="x86_64"
    elif [ $( uname -a | grep -c -i "aarch64" ) -ne 0 ]; then
        echo "it is system of aarch64"
        ARCH="aarch64"
    else
        echo "it is not system of aarch64 or x86_64"
        exit 1
    fi
    branch=$(git symbolic-ref -q --short HEAD || git describe --tags --exact-match 2> /dev/null || echo $branch)
    commit_id=$(git rev-parse HEAD)
    touch $OUTPUT_DIR/version.info
    cat>$OUTPUT_DIR/version.info<<EOF
    Ascend-cann-asdsip : ${VERSION}
    Ascend-cann-asdsip Version : ${VERSION_B}
    Platform : ${ARCH}
    branch : ${branch}
    commit id : ${commit_id}
EOF

    rm -rf "${CODE_ROOT}/output/host"
    rm -rf "${CODE_ROOT}/output/device/"

    cp $CODE_ROOT/scripts/install.sh $CODE_ROOT/output/
    cp $CODE_ROOT/scripts/set_env.sh $CODE_ROOT/output/
    chmod 755 -R $CODE_ROOT/output

    ARCH=`uname -m`

    mkdir -p $OUTPUT_DIR/scripts
    cp $CODE_ROOT/scripts/uninstall.sh $OUTPUT_DIR/scripts
    cp $CODE_ROOT/scripts/filelist.csv $OUTPUT_DIR/scripts
    # 收编的 ops-fft 制品登记进 filelist.csv, 否则 --uninstall 按 csv 清理会遗留孤儿文件
    if ls ${OUTPUT_DIR}/lib/libcann_ops_fft.so* > /dev/null 2>&1; then
        for f in ${OUTPUT_DIR}/lib/libcann_ops_fft.so*; do
            echo "lib/$(basename ${f})"
        done >> ${OUTPUT_DIR}/scripts/filelist.csv
        if [ -f ${OUTPUT_DIR}/include/cann_ops_fft.h ]; then
            echo "include/cann_ops_fft.h" >> ${OUTPUT_DIR}/scripts/filelist.csv
        fi
    fi
    sed -i "s/ASDSIPPKGARCH/${ARCH}/" $OUTPUT_DIR/install.sh
    sed -i "s!VERSION_PLACEHOLDER!${VERSION}!" $OUTPUT_DIR/install.sh
    sed -i "s!LOG_PATH_PLACEHOLDER!${LOG_PATH}!" $OUTPUT_DIR/install.sh
    sed -i "s!LOG_NAME_PLACEHOLDER!${LOG_NAME}!" $OUTPUT_DIR/install.sh
    sed -i "s!VERSION_PLACEHOLDER!${VERSION}!" $OUTPUT_DIR/scripts/uninstall.sh
    sed -i "s!LOG_PATH_PLACEHOLDER!${LOG_PATH}!" $OUTPUT_DIR/scripts/uninstall.sh
    sed -i "s!LOG_NAME_PLACEHOLDER!${LOG_NAME}!" $OUTPUT_DIR/scripts/uninstall.sh

    local run_file=$RUN_OUTPUT_DIR/Ascend-cann-SIP_${VERSION}_linux-${ARCH}.run
    makeself_dir=${ASCEND_HOME_PATH}/toolkit/tools/op_project_templates/ascendc/customize/cmake/util/makeself
    (
        # Keep spaces and wildcards in --output literal only while writing the archive.
        IFS=
        set -f
        mkdir -p -- $RUN_OUTPUT_DIR
        $makeself_dir/makeself.sh --header $makeself_dir/makeself-header.sh \
            --help-header $CODE_ROOT/scripts/help.info --pigz --complevel 4 --nomd5 --sha256 --chown \
            $OUTPUT_DIR $run_file ASCEND_SIP_RUN_PACKAGE ./install.sh
    )

    echo "Run package generated at $run_file"
}

function fn_compile_and_pack()
{
    # Only the archive destination is configurable. CMake installs to output/.
    RUN_OUTPUT_DIR=$OUTPUT_DIR
    OUTPUT_DIR=$CODE_ROOT/output
    cmake $1 $2
    # 并行度: 默认 CPU 全核; ccec kernel 编译内存占用较高, 可用 BUILD_JOBS 显式上限保护
    local jobs="${BUILD_JOBS:-$(nproc)}"
    if [ "$USE_VERBOSE" == "ON" ];then
        VERBOSE=1 make -j"${jobs}"
    else
        make -j"${jobs}"
    fi
    make install
    fn_collect_ops_fft_artifacts
    # Test jobs consume output/ directly; constructing a release .run archive is redundant.
    if [ "$TEST_TYPE" != "UT" ] && [ "$TEST_TYPE" != "ST" ]; then
        fn_make_run_package
    fi
}

function fn_install_lcov()
{
    LCOV_PACK_PATH=${CODE_ROOT}/lcov-1.16
    LCOV_BIN_PATH=${CODE_ROOT}/lcov
    if [ ! -d $LCOV_BIN_PATH ]; then
        if [ ! -d $LCOV_PACK_PATH ]; then
            git clone --branch v1.16 --depth 1 https://gitcode.com/gh_mirrors/lc/lcov.git $LCOV_PACK_PATH
        fi
        cd ${LCOV_PACK_PATH}
        make -j
        make PREFIX=${LCOV_BIN_PATH} install
    fi
}

function fn_build_googletest()
{
    THIRD_PARTY_DIR_PATH=${THIRD_PARTY_DIR}
    GTEST_DIR=$THIRD_PARTY_DIR_PATH/googletest
    if [ ! -d $GTEST_DIR ]; then
        [[ ! -d $THIRD_PARTY_DIR_PATH ]] && mkdir -p $THIRD_PARTY_DIR_PATH
        cd $THIRD_PARTY_DIR_PATH
        # 完整性锚点: sha256 与 GitHub google/googletest 官方 v1.14.0 tag 归档逐字节一致(已实测)
        # 升级版本 = 同时更新 URL/文件名/SHA256 三处并核对官方哈希
        local gtest_tar_name="googletest-1.14.0.tar.gz"
        local gtest_url="https://gitcode.com/cann-src-third-party/googletest/releases/download/v1.14.0/${gtest_tar_name}"
        local gtest_sha256="8ad598c73ad796e0d8280b082cebd82a630d73e73cd3c70057938a6501bba5d7"
        wget -q -O ${gtest_tar_name} ${gtest_url}
        if ! echo "${gtest_sha256}  ${gtest_tar_name}" | sha256sum -c --quiet -; then
            echo "FATAL: googletest checksum mismatch, abort build" >&2
            rm -f ${gtest_tar_name}
            exit 1
        fi
        tar -xf ${gtest_tar_name}
        rm ${gtest_tar_name}
    fi
    cd $CODE_ROOT
}

function fn_supplement_driver_lib_path()
{
    # 补充 Ascend 驱动库路径: 部分 CI 环境未配置驱动侧库路径时, 运行时打开设备失败
    # (aclrtSetDevice 报 107001/507033 等)。按既证有效的顺序前置以下路径;
    # 目录存在才追加, 不影响未按此部署的环境(如自装路径不同的开发机)。
    local driver_libs=""
    local dl
    for dl in /usr/local/Ascend/driver/lib64 /usr/local/Ascend/driver/lib64/common /usr/local/Ascend/driver/lib64/driver; do
        if [ -d "${dl}" ]; then
            driver_libs="${driver_libs}:${dl}"
        fi
    done
    if [ -n "${driver_libs}" ]; then
        export LD_LIBRARY_PATH="${driver_libs#:}:${LD_LIBRARY_PATH}"
        echo "supplement driver library path: ${driver_libs#:}"
    fi
}

function fn_smoke_prune_kernel_targets()
{
    # 冒烟唯一目的是在“本机在位芯片”上验证行为, 内核双 SoC 全量编译只服务发布产物。
    # 依据 fn_resolve_device_env 探测导出的 ASDSIP_SOC_VERSION 裁剪内核目标:
    # 910B 机器跳过 ascend950(实测省 ~12min 内核编译), 950 机器跳过 ascend910b。
    # 探测不出/无法归一映射时保持全量目标(fail-safe, 不因裁剪引入漏编译);
    # SMOKE_PRUNE_KERNELS=0 可显式关闭该裁剪(逃生开关)。
    if [ "${SMOKE_PRUNE_KERNELS:-1}" != "1" ]; then
        echo "smoke kernel pruning disabled (SMOKE_PRUNE_KERNELS=0); building all configured targets"
        return 0
    fi
    if [ -n "${BUILD_CONFIG_DIR:-}" ]; then
        echo "smoke kernel pruning skipped: BUILD_CONFIG_DIR already set by caller"
        return 0
    fi
    local soc="${ASDSIP_SOC_VERSION:-}"
    local keep=""
    case "${soc}" in
        *910b*|*910B*|*910_93*) keep="ascend910b" ;;
        *950*|*910_95*) keep="ascend950" ;;
        *) echo "smoke kernel pruning skipped: device SoC '${soc:-unknown}' not recognized; building all configured targets"
           return 0 ;;
    esac
    export SMOKE_PRUNE_KEEP="${keep}"
    export BUILD_CONFIG_DIR="${CACHE_DIR}/smoke_target_${keep}"
    fn_smoke_write_prune_config
    echo "smoke kernel pruning: detected SoC '${soc}' -> BUILD_CONFIG_DIR=${BUILD_CONFIG_DIR} (only ${keep} kernels)"
}

function fn_smoke_write_prune_config()
{
    # 写入 BUILD_CONFIG_DIR/build_config.json(mki build_util.get_build_target_list 读取)。
    # 独立成函数: fn_build 干净构建会 rm -rf build, 把先写入的配置一并删除, 故在
    # fn_build 的 mkdir -p build 之后再次幂等写入, 保证 CMake 配置阶段文件必然在位。
    if [ -z "${SMOKE_PRUNE_KEEP:-}" ]; then
        return 0
    fi
    local keep="${SMOKE_PRUNE_KEEP}"
    local dir="${BUILD_CONFIG_DIR}"
    mkdir -p "${dir}"
    cat > "${dir}/build_config.json" <<EOF
{
    "targets": {
        "ascend310b": false,
        "ascend310p": false,
        "ascend910b": $([ "${keep}" = "ascend910b" ] && echo true || echo false),
        "ascend950": $([ "${keep}" = "ascend950" ] && echo true || echo false)
    }
}
EOF
}

function fn_resolve_device_env()
{
    # 运行设备解析(不依赖 ASCEND_RT_VISIBLE_DEVICES: 老版本 CANN 运行时在设置该变量时
    # 设备打开存在缺陷, 实测 device 0 与映射物理卡号均报 107001。本脚本不设置该变量,
    # 环境已设置时解析出卡列表后立即剥离; 统一以物理卡号注入 ASDSIP_DEVICE_ID,
    # 由 UT 公共框架(OpTestInit/OpTestEnd)与 example 示例读取, 未注入时默认 0 卡):
    #   1) --device_id=<n> 显式指定物理卡号, 支持列表(如 4,5);
    #   2) 环境变量 ASCEND_RT_VISIBLE_DEVICES(CI 分配的卡, 可能是列表)解析后剥离;
    #   3) 自动探测 /dev/davinciN 设备节点(容器/调度器映射的卡即任务分配, 排除
    #      davinci_manager 等非卡节点), 映射卡不含 0 卡时生效;
    #   4) 均无 -> 默认 0 卡(与历史行为一致)。
    # 解析后用最小 ACL 探针实测可用 deviceId(fn_probe_device_ids), 导出实测首个可用卡
    # ASDSIP_DEVICE_ID 供 UT/example 使用; UT 分片在 fn_run_unittest 内按实测集合摊卡。
    local device_opt="${DEVICE_ID_OPT}"
    RESOLVED_CARDS=()
    DEVICE_ENV_SOURCE="none"
    if [ -n "${device_opt}" ]; then
        device_opt=$(echo "${device_opt}" | tr -d '[:space:]')
        if ! [[ "${device_opt}" =~ ^[0-9]+(,[0-9]+)*$ ]]; then
            echo "================================================================================"
            echo "[ERROR] invalid --device_id value: '${DEVICE_ID_OPT}' (expect <deviceId> or <deviceIdList>, e.g. 5 or 4,5)"
            echo "================================================================================"
            exit 1
        fi
        read -ra RESOLVED_CARDS <<< "${device_opt//,/ }"
        DEVICE_ENV_SOURCE="explicit"
    elif [ -n "${ASCEND_RT_VISIBLE_DEVICES}" ]; then
        local visible="${ASCEND_RT_VISIBLE_DEVICES// /}"
        local card_list=()
        local card
        read -ra card_list <<< "${visible//,/ }"
        for card in "${card_list[@]}"; do
            if [[ "${card}" =~ ^[0-9]+$ ]]; then
                RESOLVED_CARDS+=("${card}")
            fi
        done
        DEVICE_ENV_SOURCE="env"
        echo "note: ASCEND_RT_VISIBLE_DEVICES parsed (${RESOLVED_CARDS[*]:-none}) and will be unset (old CANN runtime sets it defectively)"
    else
        # 探测结果打印(含 davinci_manager 等非卡节点), 便于 CI 环境定位:
        # none -> 当前环境无可见 NPU 设备节点(如未映射设备的容器, 需检查 CI 作业的设备挂载);
        # 含 davinci0 -> 0 卡节点在列(保持默认; 若实际不可用需进一步健康度排查)
        local probed_nodes=""
        probed_nodes=$(ls /dev/davinci* 2>/dev/null | tr '\n' ' ' || true)
        echo "probed /dev/davinci* nodes: ${probed_nodes:-none}"
        local mapped_cards=()
        local node
        for node in $(ls /dev/davinci[0-9]* 2>/dev/null || true); do
            node=${node#/dev/davinci}
            if [[ "${node}" =~ ^[0-9]+$ ]]; then
                mapped_cards+=("${node}")
            fi
        done
        if [ ${#mapped_cards[@]} -gt 0 ]; then
            mapfile -t mapped_cards < <(printf '%s\n' "${mapped_cards[@]}" | sort -n)
        fi
        local has_card0=0
        local mc
        for mc in "${mapped_cards[@]}"; do
            if [ "${mc}" = "0" ]; then
                has_card0=1
            fi
        done
        if [ ${has_card0} -eq 0 ] && [ ${#mapped_cards[@]} -gt 0 ]; then
            RESOLVED_CARDS=("${mapped_cards[@]}")
            DEVICE_ENV_SOURCE="auto"
            echo "auto-detected mapped NPU cards (no card 0 mapped): ${RESOLVED_CARDS[*]}"
        fi
    fi
    # 无论来源, 一律剥离 ASCEND_RT_VISIBLE_DEVICES(规避老版本 CANN 的设备打开缺陷)
    unset ASCEND_RT_VISIBLE_DEVICES
    if [ ${#RESOLVED_CARDS[@]} -ge 1 ]; then
        # 探针整体不阻断构建: 任何异常都按探针不可用回退(|| 使 errexit 在函数内整体失效)
        fn_probe_device_ids || PROBE_STATUS="unavailable"
        if [ ${#DEVICE_IDS[@]} -ge 1 ]; then
            export ASDSIP_DEVICE_ID=${DEVICE_IDS[0]}
            echo "run device id: ${ASDSIP_DEVICE_ID} (probed ok, source=${DEVICE_ENV_SOURCE}, candidates=${RESOLVED_CARDS[*]})"
        elif [ "${PROBE_STATUS}" = "failed" ]; then
            # 探针已实测: 全部候选 deviceId 均无法打开设备(107001=id 无效, 507033=设备打开失败)
            # —— 该环境 UT/example 必然失败, 立即终止并输出容器诊断, 避免无效构建后才在用例中逐个失败
            local cands_desc="${RESOLVED_CARDS[*]}"
            if [ "${DEVICE_ENV_SOURCE}" = "auto" ]; then
                cands_desc="${cands_desc} 0"
            fi
            echo "================================================================================"
            echo "[ERROR] NPU device probe failed: no candidate device id can be opened (see 'device probe:' output above)."
            echo "[ERROR] candidates: ${cands_desc}; /dev/devmm_svm: $([ -e /dev/devmm_svm ] && echo yes || echo MISSING); /dev/hisi_hdc: $([ -e /dev/hisi_hdc ] && echo yes || echo MISSING)"
            echo "[ERROR] device nodes (owner/perm): "
            ls -l /dev/davinci* 2>/dev/null | sed 's/^/[ERROR]   /'
            if (exec 3<>"/dev/davinci${RESOLVED_CARDS[0]}") 2>/dev/null; then
                echo "[ERROR]   open /dev/davinci${RESOLVED_CARDS[0]} (O_RDWR) ok -> node permission fine, likely driver/runtime compatibility issue"
            else
                echo "[ERROR]   open /dev/davinci${RESOLVED_CARDS[0]} (O_RDWR) FAILED -> permission/cgroup issue for user $(id -un 2>/dev/null || echo unknown)"
            fi
            echo "[ERROR] driver version: $(head -1 /usr/local/Ascend/driver/version.info 2>/dev/null || echo unknown)"
            echo "[ERROR] runtime version: $(head -1 ${ASCEND_HOME_PATH}/opp/version.info 2>/dev/null || head -1 ${ASCEND_HOME_PATH}/version.info 2>/dev/null || echo unknown)"
            # TSD 开设备需将 /usr/local/Ascend/driver/device/ 下的设备侧软件包加载到卡上,
            # 该目录缺失时 TsdOpenEx 失败(rtSetDevice 507033, device retain error)
            if [ -d /usr/local/Ascend/driver/device ] && ls /usr/local/Ascend/driver/device/*.bin > /dev/null 2>&1; then
                echo "[ERROR] driver device packages: present ($(ls /usr/local/Ascend/driver/device/ | wc -l) files)"
            else
                echo "[ERROR] driver device packages: MISSING (/usr/local/Ascend/driver/device) - TSD cannot load device software package!"
            fi
            echo "[ERROR] npu-smi info (if available):"
            timeout 5 npu-smi info 2>/dev/null | sed 's/^/[ERROR]   /' || echo "[ERROR]   npu-smi not available"
            echo "[ERROR] please check container device mounts/permission and driver-runtime compatibility on this machine"
            echo "================================================================================"
            # 该环境任何 deviceId 均无法打开设备, UT/example 必然失败: 立即终止
            # (诊断信息已输出, 便于定位容器设备挂载/驱动运行时兼容性问题)
            exit 1
        else
            export ASDSIP_DEVICE_ID=${RESOLVED_CARDS[0]}
            echo "run device id: ${ASDSIP_DEVICE_ID} (probe unavailable, fall back to first candidate, source=${DEVICE_ENV_SOURCE})"
        fi
    else
        echo "run device: default (physical card 0)"
    fi
}

function fn_ut_test_needed()
{
    export NEED_COMPILE_RT="TRUE"
    export TEST_TYPE="UT"
    fn_install_lcov
    fn_build_googletest
}

function fn_build_coverage()
{

    export GCOV_DIR=$CACHE_DIR/gcov
    PYTHON_FILTER_TOOL=$CODE_ROOT/tests/ut/framework/test_util/FilterTool.py
    LCOV_PATH=${CODE_ROOT}/lcov/bin/lcov

    rm -rf "${CACHE_DIR}/core/CMakeFiles/asdops_static.dir/"

    [ -n "$GCOV_DIR" ] && rm -rf "$GCOV_DIR"
    mkdir $GCOV_DIR

    if [ "$TEST_TYPE" == "UT" ]; then
        fn_run_unittest
    fi
    # if [ "$TEST_TYPE" == "FT" ]; then
    #     fn_run_fuzztest
    # fi

    # cd $GCOV_DIR
    # echo "CURRENT_DIR=${CURRENT_DIR}"
    # $LCOV_PATH -c --directory ${CURRENT_DIR} --output-file tmp_coverage.info --rc lcov_branch_coverage=1 >> $GCOV_DIR/log.txt
    # $LCOV_PATH -r tmp_coverage.info '*/3rdparty/*' '*/build/*' '*torch/*' '*c10/*' '*ATen/*' '*/c++/7*' '*tests/*' '*tools/*' '*torch_extension/*' '/opt/*'  '*/core/tbe/stubs/*' '/usr/*' '*/ascend-op-common-lib/*' '*/asdops/*' '*/Ascend/*' -output-file test_coverage.info --rc lcov_branch_coverage=1 >> $GCOV_DIR/log.txt
    # $LCOV_PATH -a test_coverage.info -o main_coverage.info --rc lcov_branch_coverage=1 >> $GCOV_DIR/log.txt
    # python3 $PYTHON_FILTER_TOOL --input ./main_coverage.info --output ./final.info --root $CACHE_DIR --debug 1 >> $GCOV_DIR/log.txt
    # ${CODE_ROOT}/lcov/bin/genhtml --branch-coverage final.info -o cover_result --rc lcov_branch_coverage=1 >> $GCOV_DIR/log.txt
    # [[ ! -d ./cov_info ]] && mkdir cov_info
    # cp final.info ./cov_info
    # tail -n 4 $GCOV_DIR/log.txt
    # cd ..
    # tar -czf gcov.tar.gz gcov
    # mv gcov.tar.gz $OUTPUT_DIR/
}

function fn_build_device_probe()
{
    # 编译最小 ACL 设备探针: 实测当前环境下哪些 deviceId 可用(aclrtSetDevice 返回 0),
    # 规避不同 CI 运行时对 ASCEND_RT_VISIBLE_DEVICES 的语义差异(重编号/不重编号/allowlist)。
    # 探针不可用(无 g++/ACL 头文件/链接失败)时返回 1, 调用方回退映射物理卡号。
    [ -n "${ASCEND_HOME_PATH}" ] || return 1
    [ -d "${CACHE_DIR}" ] || mkdir -p "${CACHE_DIR}"
    [ -x "${CACHE_DIR}/dev_probe" ] && return 0
    cat > "${CACHE_DIR}/dev_probe.cpp.tmp" <<'PEOF'
#include <dlfcn.h>

#include <cstdio>
#include <cstdlib>
#include "acl/acl.h"

int main(int argc, char** argv)
{
    (void)setvbuf(stdout, nullptr, _IONBF, 0);
    if (argc < 2) {
        return 2;
    }
    if (aclInit(nullptr) != 0) {
        printf("probe: aclInit failed\n");
        return 3;
    }
    uint32_t count = 0;
    (void)aclrtGetDeviceCount(&count);
    printf("probe: count=%u\n", count);
    int found = 0;
    for (int i = 1; i < argc; ++i) {
        int id = std::atoi(argv[i]);
        aclError ret = aclrtSetDevice(id);
        printf("probe: set(%d)=%d\n", id, (int)ret);
        if (ret == 0) {
            // 容器内 npu-smi 与 ACL 设备号可能不一致(UT 作业 npu-smi -i 0 报 215),
            // 运行时 SoC 名称是容器内最可靠的芯片来源, 一并打印供架构门控回退使用。
            // 经 dlsym 宽松解析: 老版本 CANN 无该导出时仍按 unknown 打印, 不影响探针。
            typedef const char* (*GetSocNameFn)();
            GetSocNameFn get_soc_name =
                reinterpret_cast<GetSocNameFn>(dlsym(RTLD_DEFAULT, "aclrtGetSocName"));
            const char* soc = (get_soc_name != nullptr) ? get_soc_name() : nullptr;
            printf("probe: soc(%d)=%s\n", id, (soc != nullptr && soc[0] != '\0') ? soc : "unknown");
            printf("probe: ok=%d\n", id);
            (void)aclrtResetDevice(id);
            ++found;
        }
    }
    return (found > 0) ? 0 : 1;
}
PEOF
    # 源码有变化才重新编译(探针缓存于 build/, 同一工作区复用)
    if [ ! -x "${CACHE_DIR}/dev_probe" ] || ! cmp -s "${CACHE_DIR}/dev_probe.cpp.tmp" "${CACHE_DIR}/dev_probe.cpp"; then
        mv -f "${CACHE_DIR}/dev_probe.cpp.tmp" "${CACHE_DIR}/dev_probe.cpp"
        g++ "${CACHE_DIR}/dev_probe.cpp" -I"${ASCEND_HOME_PATH}/include" \
            -L"${ASCEND_HOME_PATH}/lib64" -lascendcl -ldl -o "${CACHE_DIR}/dev_probe" 2>/dev/null || return 1
    else
        rm -f "${CACHE_DIR}/dev_probe.cpp.tmp"
    fi
    return 0
}

function fn_probe_device_ids()
{
    # 依据 RESOLVED_CARDS 实测当前环境可用的 deviceId(以 aclrtSetDevice 返回 0 为准),
    # 不依赖 ASCEND_RT_VISIBLE_DEVICES 的语义(不同 CI 运行时对其处理不一致, 且老版本
    # CANN 设置该变量时设备打开存在缺陷, 该变量已在解析阶段剥离)。
    # 候选 = RESOLVED_CARDS(自动探测来源附加 0, 兼容节点重编号语义), 不触碰候选外设备。
    # 结果(全局): DEVICE_IDS=实测可用 id 集合; PROBE_STATUS=ok/unavailable/failed。
    DEVICE_IDS=()
    PROBE_STATUS="ok"
    if ! fn_build_device_probe; then
        PROBE_STATUS="unavailable"
        return
    fi
    # 探针自检: 无参数应返回 2; 其他返回值说明探针自身无法运行(如运行库缺失)。
    # 注意: 探针无参返回 2 是设计行为, 必须用 || 接住, 否则 set -e 会以 2 终止脚本
    local sanity_rc=0
    "${CACHE_DIR}/dev_probe" > /dev/null 2>&1 || sanity_rc=$?
    if [ "${sanity_rc}" -ne 2 ]; then
        PROBE_STATUS="unavailable"
        return
    fi
    local cands=("${RESOLVED_CARDS[@]}")
    if [ "${DEVICE_ENV_SOURCE}" = "auto" ]; then
        cands+=("0")
    fi
    local probe_log=""
    probe_log=$(env -u ASCEND_RT_VISIBLE_DEVICES "${CACHE_DIR}/dev_probe" "${cands[@]}" 2>&1) || true
    echo "device probe: ${probe_log//$'\n'/; }"
    DEVICE_IDS=($(echo "${probe_log}" | sed -n 's/^probe: ok=//p'))
    if [ ${#DEVICE_IDS[@]} -ge 1 ]; then
        # 导出首个可用卡的运行时 SoC 名称, 供 detect_arch 在 npu-smi 不可达时回退
        local soc_name=""
        soc_name=$(echo "${probe_log}" | sed -n "s/^probe: soc(${DEVICE_IDS[0]})=//p" | head -1)
        if [ -n "${soc_name}" ] && [ "${soc_name}" != "unknown" ]; then
            export ASDSIP_SOC_VERSION="${soc_name}"
            echo "device soc version: ${soc_name}"
        fi
    fi
    if [ ${#DEVICE_IDS[@]} -eq 0 ]; then
        PROBE_STATUS="failed"
        # 带运行时日志(打印到 stdout)重跑一次探针, 捕获设备打开失败的底层真实报错
        # (如 dcmi/ioctl/驱动版本检查失败等, 507033 的直接原因)。探针 stdout 已设为
        # 无缓冲, 运行时中途异常也能保留已打印内容
        echo "device probe re-run with runtime log enabled..."
        local verbose_log=""
        verbose_log=$(env -u ASCEND_RT_VISIBLE_DEVICES ASCEND_SLOG_PRINT_TO_STDOUT=1 \
            ASCEND_GLOBAL_LOG_LEVEL=1 "${CACHE_DIR}/dev_probe" "${cands[@]}" 2>&1 || true)
        local verbose_tail=""
        if [ -n "${verbose_log}" ]; then
            # 同时抓取设备侧驻留 aicpu 包的 hash 与 checkcode 比对结果(定位版本不一致问题)
            verbose_tail=$(echo "${verbose_log}" | grep -E "\[ERROR\]|\[WARNING\]|hash value|checkcode" | tail -n 16)
            if [ -z "${verbose_tail}" ]; then
                verbose_tail=$(echo "${verbose_log}" | tail -n 10)
            fi
        fi
        if [ -n "${verbose_tail}" ]; then
            echo "device probe runtime log tail (root cause of open failure):"
            echo "${verbose_tail}" | sed 's/^/  /'
        else
            echo "  (re-run produced no output; runtime may abort with log-to-stdout, see plog below)"
        fi
        # plog 兜底: 老版本运行时可能不支持 stdout 打印, 日志落盘于 ~/ascend/log/plog
        local plog_dir="${HOME}/ascend/log/plog"
        local latest_plog=""
        latest_plog=$(ls -t "${plog_dir}"/plog-*.log 2>/dev/null | head -1 || true)
        if [ -n "${latest_plog}" ]; then
            echo "device probe runtime plog tail (${latest_plog}):"
            grep -aE "ERROR|WARNING" "${latest_plog}" 2>/dev/null | tail -n 12 | sed 's/^/  /'
            echo "  (plog raw tail:)"
            tail -n 6 "${latest_plog}" 2>/dev/null | sed 's/^/  /'
        fi
    fi
}

function fn_run_unittest_proc()
{
    # $1 = deviceId(空串表示不注入, 沿用全局 ASDSIP_DEVICE_ID 或用例默认值), 其余为命令及参数
    # 运行时 ERROR 级日志打印到 stdout: 用例失败时可直接在 CI 日志看到库级错误原因
    # (如 asdFftExecIstft 内部哪个 ACL 调用失败), 正常通过时无额外输出
    local dev_id="$1"
    shift
    if [ -n "${dev_id}" ]; then
        env -u ASCEND_RT_VISIBLE_DEVICES ASDSIP_DEVICE_ID=${dev_id} \
            ASCEND_SLOG_PRINT_TO_STDOUT=1 ASCEND_GLOBAL_LOG_LEVEL=3 "$@"
    else
        env -u ASCEND_RT_VISIBLE_DEVICES \
            ASCEND_SLOG_PRINT_TO_STDOUT=1 ASCEND_GLOBAL_LOG_LEVEL=3 "$@"
    fi
}

function fn_ut_compute_filter()
{
    # UT/ST/Example 共用同一份显式声明，禁止按套件名称子串猜测影响范围。
    # 选择器对公共路径、未知路径和歧义清单 fail-closed，失败时保持空 filter 跑全量。
    UT_GTEST_FILTER=""
    UT_SKIP_DEVICE_TESTS=0
    if [ "${UT_FILTER_MODE:-auto}" = "full" ]; then
        export UT_FORCE_FULL=1
        return 0
    fi
    export UT_FORCE_FULL=0
    local mode=""
    mode=$(python3 "$CODE_ROOT/tests/common/pr_test_selection.py" \
        --file-list "$CODE_ROOT/pr_filelist.txt" --field mode) || mode="full"
    if [ "$mode" = "documents" ]; then
        UT_SKIP_DEVICE_TESTS=1
        return 0
    fi
    local selected=""
    if selected=$(python3 "$CODE_ROOT/tests/common/pr_test_selection.py" \
        --file-list "$CODE_ROOT/pr_filelist.txt" --field ut_filter); then
        UT_GTEST_FILTER="${selected}"
        export UT_GTEST_FILTER
        echo "ut-filter: ${UT_GTEST_FILTER:-full test set}"
        # plan_ut.py performs GTest-native filtered discovery and exact XML reconciliation.
    else
        echo "ut-filter: selection failed, fall back to full UT" >&2
        UT_GTEST_FILTER=""
    fi
}

function fn_ut_finish_reports()
{
    local run_status="$1"
    shift
    python3 "$CODE_ROOT/tests/ut/merge_reports.py" \
        --expected ut_expected_tests.txt --output test_detail.xml "$@" || return 1
    cp test_detail.xml unittest_result.xml
    if [ "${run_status}" -ne 0 ]; then
        echo "UT process failed; see shard logs and test_detail.xml" >&2
        return 1
    fi
    echo "UT PASSED: every discovered test executed exactly once without failure/error/skip"
}

function fn_run_unittest()
{
    echo " CURRENT DIRECTORY: $(pwd)"
    echo " UT CURRENT_DIR=${CURRENT_DIR}"
    echo " UT OUTPUT_DIR=${OUTPUT_DIR}"

    # Never leave an older successful report after a failed or unexecuted new run.
    rm -f test_detail.xml unittest_result.xml

    export LD_LIBRARY_PATH=$OUTPUT_DIR/lib/:$LD_LIBRARY_PATH

    # 用例间设备保持 (CI 提效): 单用例 ~4s 中 ~3.2s 耗在用例结束的设备复位上
    # (TsdClient hccp/computer 进程 Close 握手实测 2.5~3.8s, 下一用例再重新 Open)。
    # 开启后用例结束仅销毁 stream/释放显存, 设备由 custom_main.cpp 注册的 gtest
    # 全局环境在 RUN_ALL_TESTS 结束时统一复位一次; 153 例累计可省约 8 分钟。
    # 默认开启, ASDSIP_UT_KEEP_DEVICE=0 关闭。
    export ASDSIP_UT_KEEP_DEVICE="${ASDSIP_UT_KEEP_DEVICE:-1}"
    # Match ST: run ISTFT instead of accepting its legacy environment-based GTEST_SKIP.
    export ASDSIP_ISTFT_UT_ENABLE=1

    fn_ut_compute_filter
    if [ "${UT_SKIP_DEVICE_TESTS}" = "1" ]; then
        echo "UT: documentation-only change; device tests skipped explicitly"
        return 0
    fi
    local filter_args=()
    local ut_ids=()
    if [ ${#DEVICE_IDS[@]} -ge 1 ]; then
        ut_ids=("${DEVICE_IDS[@]}")
    fi
    local detection_device="${ASDSIP_DEVICE_ID:-0}"
    if [ ${#ut_ids[@]} -ge 1 ]; then
        detection_device="${ut_ids[0]}"
    fi
    local ut_arch=""
    ut_arch=$(python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); from run_st import detect_arch; print(detect_arch(int(sys.argv[2])))' \
        "$CODE_ROOT/tests/st" "${detection_device}") || {
        echo "UT architecture detection failed; refusing an unguarded device run" >&2
        return 1
    }
    local plan_args=(--file-list "$CODE_ROOT/pr_filelist.txt")
    python3 "$CODE_ROOT/tests/ut/plan_ut.py" \
        --binary "$OUTPUT_DIR/bin/ops_unittest" \
        "${plan_args[@]}" \
        --arch "${ut_arch}" \
        --expected ut_expected_tests.txt \
        --report ut_selection.json || return 1
    if [ ! -s ut_expected_tests.txt ]; then
        echo "UT: every selected suite is explicit architecture skip on ${ut_arch}; no device test executed"
        cp ut_selection.json unittest_selection.json
        return 0
    fi
    local ut_execution_filter=""
    ut_execution_filter=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1], encoding="utf-8"))["filter"])' ut_selection.json)
    filter_args=(--gtest_filter="${ut_execution_filter}")

    # UT 分片并行（CI 提效：完整构建+UT 总时长要求 < 20min，串行 UT 约 460s 起）。
    # gtest 原生分片（GTEST_TOTAL_SHARDS/GTEST_SHARD_INDEX）把用例集切成 N 份，
    # N 个进程并行执行——UT 侧 PrepareDataDirOnce 感知分片变量，运行期数据目录
    # 按分片隔离（build/tests/.../shard_<idx>），互不覆盖；NPU 设备多进程共享。
    # UT_SHARDS 可调分片数，默认 2（单 NPU 上 4 分片时 Large 用例偶发数据
    # 错乱，2 分片实测稳定且 UT 仅约 45s）；设为 1 退回原单进程路径。
    #
    # 卡分配: fn_resolve_device_env 已解析 RESOLVED_CARDS 并以最小 ACL 探针实测
    # DEVICE_IDS(不设置 ASCEND_RT_VISIBLE_DEVICES——老版本 CANN 设置该变量时设备
    # 打开存在缺陷; 若环境预置该变量已在解析阶段剥离), 并导出 ASDSIP_DEVICE_ID。
    # 探针全失败时解析阶段已快速失败; UT 分片按实测可用集合摊卡(i%K)。
    local shards="${UT_SHARDS:-2}"
    if ! [[ "${shards}" =~ ^[1-9][0-9]*$ ]]; then
        echo "UT_SHARDS must be a positive integer: ${shards}" >&2
        return 1
    fi
    if [ "${shards}" -eq 1 ]; then
        local serial_ret=0
        # fn_run_unittest_proc 是 Bash 函数, 外部 env 经 execvp 只认 PATH 可执行文件,
        # 以 env 调用必现 127; 改用子 shell unset 分片环境变量后直接调用函数 (issue #926)
        (
            unset GTEST_TOTAL_SHARDS GTEST_SHARD_INDEX
            fn_run_unittest_proc "${ut_ids[0]}" \
                $OUTPUT_DIR/bin/ops_unittest --gtest_output=xml:test_detail_shard_0.xml "${filter_args[@]}"
        ) || serial_ret=$?
        fn_ut_finish_reports "${serial_ret}" test_detail_shard_0.xml
        return
    fi
    if [ ${#ut_ids[@]} -ge 2 ]; then
        echo "UT shards spread across probed device ids: ${ut_ids[*]}"
    elif [ ${#ut_ids[@]} -eq 1 ]; then
        echo "UT run on probed device id: ${ut_ids[0]}"
    fi

    local pids=()
    local idx
    local dev_id
    for idx in $(seq 0 $((shards - 1))); do
        dev_id=""
        if [ ${#ut_ids[@]} -ge 1 ]; then
            dev_id=${ut_ids[$((idx % ${#ut_ids[@]}))]}
        fi
        GTEST_TOTAL_SHARDS=${shards} GTEST_SHARD_INDEX=${idx} \
            fn_run_unittest_proc "${dev_id}" \
            $OUTPUT_DIR/bin/ops_unittest --gtest_output=xml:test_detail_shard_${idx}.xml \
            "${filter_args[@]}" \
            > ut_shard_${idx}.log 2>&1 &
        pids+=($!)
    done

    local fail=0
    for pid in "${pids[@]}"; do
        wait ${pid} || fail=1
    done

    # 汇总各分片结果：任一分片失败则整体失败；禁止复跑覆盖首次失败。
    local shard_xml=()
    for idx in $(seq 0 $((shards - 1))); do
        echo "---- UT shard ${idx} tail ----"
        tail -n 8 ut_shard_${idx}.log || true
        shard_xml+=("test_detail_shard_${idx}.xml")
    done
    if [ "${fail}" -ne 0 ]; then
        # gtest stdout 的 [  FAILED  ] 行给出失败用例身份，避免 CI 只见计数不见用例
        for idx in $(seq 0 $((shards - 1))); do
            grep -E "\[  FAILED  \]|\[  FAILED  \] [0-9]+ test" ut_shard_${idx}.log || true
        done
    fi
    fn_ut_finish_reports "${fail}" "${shard_xml[@]}"
}

function fn_build()
{
    # check dependency mki
    MKI_PATH="${THIRD_PARTY_DIR}/mki"
    COMPILER_PATH="${THIRD_PARTY_DIR}/compiler"
    if [ ! -d "${MKI_PATH}" ] || [ ! -d "${COMPILER_PATH}" ]; then
        mkdir -p 3rdparty
        if [ ! -d "${MKI_ROOT}" ]; then
            echo "Third_party dir does not complete and ascend-boost-comm does not exit!"
            cd ${THIRD_PARTY_DIR}/
            git clone https://gitcode.com/cann/ascend-boost-comm.git -b master
        fi
        cd $CODE_ROOT/
        rm -rf "${MKI_PATH}" "${COMPILER_PATH}"
        fn_build_mki
        cp -r ${THIRD_PARTY_DIR}/ascend-boost-comm/output/mki ${THIRD_PARTY_DIR}/
        cp -r ${THIRD_PARTY_DIR}/ascend-boost-comm/3rdparty/compiler ${THIRD_PARTY_DIR}/
    fi

    # check dependency catlass
    CATLASS_PATH="${THIRD_PARTY_DIR}/catlass"
    if [ ! -d "${CATLASS_PATH}" ]; then
        echo "Third_party dir catlass does not exit!"
        cd ${THIRD_PARTY_DIR}/
        git clone https://gitcode.com/cann/catlass.git -b master
        cd $CODE_ROOT/
    fi

    # ops-fft 联合构建 (默认不构建, --use_ops_fft 显式开启)
    fn_prepare_ops_fft_package

    cd $CODE_ROOT/
    echo  "current commid id of ascendSipBoost: $(git rev-parse HEAD)"

    # Release builds remain clean by default. Test builds can safely reuse CMake objects;
    # SIP_CLEAN_BUILD=1 forces a pristine build when changing toolchain or CANN versions.
    local reuse="${SIP_REUSE_BUILD:-1}"
    if [ "$TEST_TYPE" != "UT" ] && [ "$TEST_TYPE" != "ST" ]; then
        reuse=0
    fi
    if [ "${SIP_CLEAN_BUILD:-0}" = "1" ] || [ "${reuse}" != "1" ] || [ ! -f build/CMakeCache.txt ]; then
        rm -rf build output
    fi
    mkdir -p build
    # 冒烟内核裁剪的 build_config.json 须在干净构建 rm -rf 之后重新落盘(见函数注释)
    fn_smoke_write_prune_config
    cd build

    echo "COMPILE_OPTIONS:$COMPILE_OPTIONS"
    COMPILE_OPTIONS="${COMPILE_OPTIONS}  .."

    fn_compile_and_pack "$CODE_ROOT" "$COMPILE_OPTIONS"
}

function help_info() {
    echo "Usage: bash build.sh [type] [options]"
    echo
    echo "type:"
    echo "--help                         Displays help message."
    echo "--dev                          仅编译算子库, 若type为空，默认为dev."
    echo "--clean                        清除缓存和依赖的三方库."
    echo "--ut                           编译执行单元测试用例."
    echo
    echo "options:"
    echo "--output=<dir>               指定 .run 安装包输出目录，默认为 sip/output 目录."
    echo "--use_cxx11_abi=0            设置-D_GLIBCXX_USE_CXX11_ABI=0 (默认选项)."
    echo "--use_cxx11_abi=1            设置-D_GLIBCXX_USE_CXX11_ABI=1."
    echo "--use_ops_fft                开启 ops-fft 联合构建(默认不构建), 制品由源码级联编译产出."
    echo "--verbose                    打印详细的编译命令."
    echo "--mssanitizer                启用mssanitizer."
    echo "--device_id=<id>             指定运行 UT/example 的物理卡号(注入 ASDSIP_DEVICE_ID),"
    echo "                             支持列表(如 4,5); 未指定时自动解析 CI 映射卡"
    echo "                             (ASCEND_RT_VISIBLE_DEVICES 或 /dev/davinciN 节点),"
    echo "                             均未设置时默认 0 卡."
    echo
}

function is_build_option()
{
    case ${first_arg} in
    ops_unit|ut|st|ft|smoke_pr|smoke_all|--ut|--dev|--clean|--help)
        return 0
        ;;
    *)
        return 1
        ;;
    esac
}

function is_configure_option()
{
    case ${first_arg} in
    --output=*|--use_cxx11_abi=0|--use_cxx11_abi=1|--verbose|--mssanitizer|--device_id=*|--use_ops_fft)
        return 0
        ;;
    *)
        return 1
        ;;
    esac
}

function resolve_output_dir()
{
    local target_dir=$arg2
    local old_ifs=$IFS
    local old_noglob=0
    case $- in
        *f*) old_noglob=1 ;;
    esac
    IFS=""
    set -f
    # shellcheck disable=SC2086
    cd -- $CURRENT_DIR || {
        IFS=$old_ifs
        [ $old_noglob -eq 0 ] && set +f
        return 1
    }
    # shellcheck disable=SC2086
    if [ ! -d $target_dir ]; then
        # shellcheck disable=SC2086
        mkdir -p -- $target_dir || {
            IFS=$old_ifs
            [ $old_noglob -eq 0 ] && set +f
            return 1
        }
    fi
    # shellcheck disable=SC2086
    OUTPUT_DIR=$(cd -- $target_dir && realpath -- .) || {
        IFS=$old_ifs
        [ $old_noglob -eq 0 ] && set +f
        return 1
    }
    IFS=$old_ifs
    [ $old_noglob -eq 0 ] && set +f
    export OUTPUT_DIR
}

function fn_main()
{
    local first_arg=$1
    if [[ -z ${first_arg} ]];then
        arg1="--dev"
    elif is_build_option;then
        arg1=$1
        shift
    elif is_configure_option;then
        arg1="--dev"
    else
        echo "argument $1 is unknown, please type 'build.sh --help' for more information" >&2
        exit 1
    fi

    until [[ -z "$1" ]]
    do {
        arg2=$1
        case ${arg2} in
        --output=*)
            arg2=${arg2#*=}
            if [ -z "$arg2" ];then
                echo "the output directory is not set. This should be set like --output=<outputDir>" >&2
                exit 1
            else
                resolve_output_dir || exit 1
            fi
            ;;
        "--use_cxx11_abi=1")
            USE_CXX11_ABI=ON
            ;;
        "--use_cxx11_abi=0")
            USE_CXX11_ABI=OFF
            ;;
        "--use_ops_fft")
            USE_OPS_FFT=ON
            ;;
        "--verbose")
            USE_VERBOSE=ON
            export VERBOSE=1
            ;;
        "--mssanitizer")
            COMPILE_OPTIONS="${COMPILE_OPTIONS} -DUSE_MSSANITIZER=ON"
            ;;
        --device_id=*)
            arg2=${arg2#*=}
            if [ -z "$arg2" ];then
                echo "the device id is not set. This should be set like --device_id=<deviceId> or --device_id=<deviceIdList>(e.g. 4,5)" >&2
                exit 1
            else
                DEVICE_ID_OPT=$arg2
            fi
            ;;
        *)
            echo "argument ${arg2} is unknown, please type 'build.sh --help' for more information" >&2
            exit 1
            ;;
        esac
        shift
    }
    done

    # 运行环境补齐(驱动库路径)与设备解析(须在派发构建/UT/example 前完成, 详见函数注释)
    fn_supplement_driver_lib_path
    fn_resolve_device_env

    COMPILE_OPTIONS="${COMPILE_OPTIONS} -DUSE_CXX11_ABI=$USE_CXX11_ABI"
    COMPILE_OPTIONS="${COMPILE_OPTIONS} -DCMAKE_BUILD_TYPE=Release"
    case "${arg1}" in
        --dev)
            fn_build
            ;;
        "ut")
            fn_ut_test_needed
            fn_build
            fn_build_coverage
            ;;
        --ut)
            fn_ut_test_needed
            fn_build
            fn_build_coverage
            ;;
        "st")
            export NEED_COMPILE_RT="TRUE"
            export TEST_TYPE="ST"
            fn_build_googletest
            fn_build
            python3 "$CODE_ROOT/tests/st/run_st.py" ${ASDSIP_DEVICE_ID:+--device-id "$ASDSIP_DEVICE_ID"}
            ;;
        "smoke_pr")
            python3 "$CODE_ROOT/tests/host/run_host_ut.py"
            fn_smoke_prune_kernel_targets
            export NEED_COMPILE_RT="TRUE"
            export TEST_TYPE="ST"
            fn_build_googletest
            fn_build
            bash $CODE_ROOT/scripts/build_test.sh example_test
            python3 "$CODE_ROOT/tests/st/run_st.py" ${ASDSIP_DEVICE_ID:+--device-id "$ASDSIP_DEVICE_ID"}
            ;;
        "smoke_all")
            # Full presmoke uses the same gates as PR smoke, without narrowing by a PR file list.
            python3 "$CODE_ROOT/tests/host/run_host_ut.py"
            fn_smoke_prune_kernel_targets
            export NEED_COMPILE_RT="TRUE"
            export TEST_TYPE="ST"
            bash $CODE_ROOT/scripts/build_test.sh default
            python3 "$CODE_ROOT/tests/st/run_st.py" ${ASDSIP_DEVICE_ID:+--device-id "$ASDSIP_DEVICE_ID"}
            ;;
        --clean)
            [[ -d "$OUTPUT_DIR" ]] && rm -rf "$OUTPUT_DIR"
            [[ -d "$CACHE_DIR" ]] && rm -rf "$CACHE_DIR"
            [[ -d "$THIRD_PARTY_DIR" ]] && rm -rf "$THIRD_PARTY_DIR"
            echo "clear all build history."
            ;;
        *)
            help_info
            ;;
    esac
}

set -e
cd $(dirname $0)
export CURRENT_DIR=$(pwd)

CURRENT_DIR=$(pwd)
export CODE_ROOT=${CURRENT_DIR}
export CACHE_DIR=$CODE_ROOT/build
export OUTPUT_DIR=$CODE_ROOT/output
THIRD_PARTY_DIR=$CODE_ROOT/3rdparty
ASDSIP_DIR=$CODE_ROOT
RELEASE_DIR=$CODE_ROOT/ci/release
MKI_ROOT=$THIRD_PARTY_DIR/ascend-boost-comm
VERSION="9.1.0"
VERSION_B="9.1.0"
LOG_PATH="/var/log/cann_asdsip_log/"
LOG_NAME="cann_asdsip_install.log"

export COMPILE_OPTIONS="-DNO_WERROR=ON"
export USE_VERBOSE=OFF
export USE_CXX11_ABI="OFF"
export USE_OPS_FFT="OFF"
DEVICE_ID_OPT=""

fn_main "$@"
