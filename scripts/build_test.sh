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

SCRIPT_DIR=$(cd $(dirname $0) && pwd)
CODE_ROOT=$(cd $SCRIPT_DIR/.. && pwd)
OUTPUT_DIR=$CODE_ROOT/output
EXAMPLE_DIR=$CODE_ROOT/example
EX_TMP_DIR=""
TOTAL_EXAMPLES=0
FAIL_COUNT=0
FAILED_FILES=()
VALID_TEST_DIRS=()
BUILD_OPTION_LIST="default example_test"

log_info() { echo "[INFO ] $*"; }
log_ok()   { echo "[ OK  ] $*"; }
log_warn() { echo "[WARN ] $*"; }
log_fail() { echo "[FAIL ] $*"; }
log_line()    { echo "================================================================================"; }
log_subline() { echo "--------------------------------------------------------------------------------"; }

function get_valid_pr_dir()
{
    log_info "Selecting examples with the shared operator manifest"
    EXAMPLE_MODE="full"
    VALID_TEST_FILES=()
    local mode_output=""
    local files_output=""
    if ! mode_output=$(python3 "$CODE_ROOT/tests/common/pr_test_selection.py" \
        --file-list "$CODE_ROOT/pr_filelist.txt" --field example_mode) || \
       ! files_output=$(python3 "$CODE_ROOT/tests/common/pr_test_selection.py" \
        --file-list "$CODE_ROOT/pr_filelist.txt" --field examples); then
        log_warn "Selection failed; falling back to all examples"
    else
        EXAMPLE_MODE="$mode_output"
        if [ "$EXAMPLE_MODE" = "targeted" ]; then
            local relative
            while IFS= read -r relative; do
                [ -n "$relative" ] || continue
                if [[ "$relative" != A2/*.cpp ]] || [ ! -f "$EXAMPLE_DIR/$relative" ]; then
                    log_warn "Invalid selected example: $relative; falling back to all examples"
                    EXAMPLE_MODE="full"
                    VALID_TEST_FILES=()
                    break
                fi
                VALID_TEST_FILES+=("$EXAMPLE_DIR/$relative")
            done <<< "$files_output"
            if [ "$EXAMPLE_MODE" = "targeted" ] && [ ${#VALID_TEST_FILES[@]} -eq 0 ]; then
                log_warn "Targeted selection produced no examples; falling back to all examples"
                EXAMPLE_MODE="full"
            fi
        fi
    fi
    if [ "$EXAMPLE_MODE" = "documents" ]; then
        log_info "Only documentation changed; device examples are skipped explicitly"
        return 0
    fi
    if [ "$EXAMPLE_MODE" = "full" ]; then
        mapfile -t VALID_TEST_FILES < <(find "$EXAMPLE_DIR/A2" -type f -name 'example_*.cpp' | sort)
    fi
}

function fn_example_prepare()
{
    [ -d "$EXAMPLE_DIR" ] || { log_fail "Example dir not found: $EXAMPLE_DIR"; return 1; }

    # Test builds intentionally skip release packaging. Use their installed output/
    # directly; packaged environments can still provide an explicit ASDSIP_HOME_PATH.
    if [ -z "$ASDSIP_HOME_PATH" ]; then
        export ASDSIP_HOME_PATH="$OUTPUT_DIR"
    fi
    [ -f "$ASDSIP_HOME_PATH/lib/libasdsip.so" ] || {
        log_fail "SIP shared library not found under: $ASDSIP_HOME_PATH"
        return 1
    }
    export LD_LIBRARY_PATH="$ASDSIP_HOME_PATH/lib:$LD_LIBRARY_PATH"

    EX_TMP_DIR="$EXAMPLE_DIR/tmp_example_bin_$(date +%Y%m%d_%H%M%S)"
    mkdir -p "$EX_TMP_DIR" || return 1

    log_info "Temp dir: $EX_TMP_DIR"
    trap 'fn_example_cleanup' EXIT
}

function fn_example_compile_one()
{
    # 并行编译单个示例(xargs 每 job 一个文件): 状态与编译错误分别落盘到独立文件,
    # 由主进程聚合, 避免多进程输出交错(需 export -f 与 EX_TMP_DIR 导出后调用)
    cpp=$1
    exe=$(basename ${cpp%.cpp})
    if g++ $cpp \
        -I$ASCEND_HOME_PATH/include/aclnn \
        -I$ASCEND_HOME_PATH/include \
        -L$ASCEND_HOME_PATH/lib64 -lascendcl -lopapi -lnnopbase -lunified_dlog \
        -I$ASDSIP_HOME_PATH/include \
        -L$ASDSIP_HOME_PATH/lib -lmki \
        -lasdsip -lasdsip_core -lasdsip_host \
        -o $EX_TMP_DIR/$exe 2> $EX_TMP_DIR/${exe}.compile.err; then
        echo "OK" > $EX_TMP_DIR/${exe}.compile.status
    else
        echo "FAIL" > $EX_TMP_DIR/${exe}.compile.status
    fi
}

function fn_example_compile_parallel()
{
    # 53 个示例逐个 g++ 串行约 5 分钟, 是冒烟主要耗时之一; 编译为 CPU 密集任务,
    # 与设备无关, 按核数并行(EXAMPLE_COMPILE_JOBS 可调)。编译结果全部落盘后再串行运行,
    # 保持单卡上示例执行的确定性, 避免并行运行引入设备资源竞争导致的偶发失败。
    local files=("$@")
    local jobs="${EXAMPLE_COMPILE_JOBS:-$(nproc)}"
    log_info "Compiling ${#files[@]} example(s) with ${jobs} parallel jobs"
    export EX_TMP_DIR
    export -f fn_example_compile_one
    printf '%s\n' "${files[@]}" | \
        xargs -P "${jobs}" -n1 bash -c 'fn_example_compile_one "$1"' _
    COMPILE_OK_LIST=()
    COMPILE_FAIL_LIST=()
    local cpp exe status
    for cpp in "${files[@]}"; do
        exe=$(basename ${cpp%.cpp})
        status=$(cat $EX_TMP_DIR/${exe}.compile.status 2>/dev/null || echo FAIL)
        if [ "$status" = "OK" ]; then
            COMPILE_OK_LIST+=("$cpp")
        else
            COMPILE_FAIL_LIST+=("$cpp")
            log_fail "Compile failed: $cpp (log: ${EX_TMP_DIR#$CODE_ROOT/}/${exe}.compile.err)"
            # 编译诊断必须在 EXIT trap 清理临时目录前落日志, 否则失败原因完全丢失 (issue #931)
            if [ -s "$EX_TMP_DIR/${exe}.compile.err" ]; then
                echo "----- compiler diagnostics: $cpp -----" >&2
                cat "$EX_TMP_DIR/${exe}.compile.err" >&2
            fi
        fi
    done
    printf "%d/%d example(s) compiled successfully\n" ${#COMPILE_OK_LIST[@]} ${#files[@]}
}

function fn_example_run_one()
{
    cpp=$1
    file=$(basename ${cpp%.cpp})
    exe=$file

    TOTAL_EXAMPLES=$((TOTAL_EXAMPLES + 1))

    log_line
    echo "[TEST $TOTAL_EXAMPLES] $cpp"
    log_ok "Compile success"
    echo "[RUN ] $EX_TMP_DIR/$exe"

    $EX_TMP_DIR/$exe
    ret=$?

    if [ $ret -ne 0 ]; then
        log_fail "Run failed (exit code: $ret)"
        FAIL_COUNT=$((FAIL_COUNT + 1))
        FAILED_FILES+=($cpp)
    else
        log_ok "Pass"
    fi
}

function fn_example_test_one()
{
    # 兼容入口: 串行编译并运行单个示例(供需要单独执行一个示例的场景)
    cpp=$1
    file=$(basename ${cpp%.cpp})
    exe=$file

    TOTAL_EXAMPLES=$((TOTAL_EXAMPLES + 1))

    log_line
    echo "[TEST $TOTAL_EXAMPLES] $cpp"

    if ! g++ $cpp \
        -I$ASCEND_HOME_PATH/include/aclnn \
        -I$ASCEND_HOME_PATH/include \
        -L$ASCEND_HOME_PATH/lib64 -lascendcl -lopapi -lnnopbase -lunified_dlog \
        -I$ASDSIP_HOME_PATH/include \
        -L$ASDSIP_HOME_PATH/lib -lmki \
        -lasdsip -lasdsip_core -lasdsip_host \
        -o $EX_TMP_DIR/$exe; then
        log_fail "Compile failed"
        FAIL_COUNT=$((FAIL_COUNT + 1))
        FAILED_FILES+=($cpp)
        return
    fi

    log_ok "Compile success"
    echo "[RUN ] $EX_TMP_DIR/$exe"

    $EX_TMP_DIR/$exe
    ret=$?

    if [ $ret -ne 0 ]; then
        log_fail "Run failed (exit code: $ret)"
        FAIL_COUNT=$((FAIL_COUNT + 1))
        FAILED_FILES+=($cpp)
    else
        log_ok "Pass"
    fi
}

function fn_example_cleanup()
{
    [ -d "$EX_TMP_DIR" ] || return
    log_info "Cleaning example tmp dir: $EX_TMP_DIR"
    rm -rf "$EX_TMP_DIR"
}

function fn_example_test()
{
    if [ "$EXAMPLE_MODE" = "documents" ]; then
        return 0
    fi

    fn_example_prepare || return 1

    log_line
    echo "                            EXAMPLE COMPATIBILITY TEST"
    log_line
    echo "Code root       : $CODE_ROOT"
    echo "Selection mode  : $EXAMPLE_MODE"
    echo "Temp directory  : ${EX_TMP_DIR#$CODE_ROOT/}"
    log_subline

    example_files=("${VALID_TEST_FILES[@]}")
    [ ${#example_files[@]} -eq 0 ] && {
        log_fail "No example_*.cpp files selected; refusing a zero-test pass"
        return 1
    }

    printf "Found %d example file(s):\n" ${#example_files[@]}
    for i in "${!example_files[@]}"; do
        rel_path=${example_files[$i]#$EXAMPLE_DIR/}
        printf "  %3d. %s\n" $((i+1)) "$rel_path"
    done

    # 并行编译全部示例(仅编译, 不运行), 再串行运行成功编译的部分:
    # 编译是纯 CPU 任务可并行, 运行需独占设备保持串行
    fn_example_compile_parallel "${example_files[@]}"

    # Run tests
    for cpp in "${COMPILE_OK_LIST[@]}"; do
        fn_example_run_one "$cpp"
    done

    # 编译失败的示例也计入失败统计(与原串行路径口径一致)
    for cpp in "${COMPILE_FAIL_LIST[@]}"; do
        TOTAL_EXAMPLES=$((TOTAL_EXAMPLES + 1))
        FAIL_COUNT=$((FAIL_COUNT + 1))
        FAILED_FILES+=($cpp)
    done

    # Print test summary
    log_line
    echo "                            TEST SUMMARY"
    log_line
    passed=$((TOTAL_EXAMPLES - FAIL_COUNT))
    echo "Total tests     : $TOTAL_EXAMPLES"
    echo "Passed          : $passed"
    echo "Failed          : $FAIL_COUNT"

    [ $FAIL_COUNT -ne 0 ] && {
        log_subline
        log_fail "Failed cases: ${#FAILED_FILES[@]} file(s)"
        for i in "${!FAILED_FILES[@]}"; do
            rel_path=${FAILED_FILES[$i]#$EXAMPLE_DIR/}
            printf "  %3d. %s\n" $((i+1)) "$rel_path"
        done
    }
    log_line

    # 任一示例编译/运行失败时以非零状态退出，供 smoke_pr 等 CI 目标感知失败（issue #224）
    if [ $FAIL_COUNT -ne 0 ]; then
        return 1
    fi
    return 0
}

function fn_main()
{
    if [[ " ${BUILD_OPTION_LIST} " == *" $1 "* ]]; then
        arg1=$1
        shift
    else
        arg1="default"
    fi

    case "${arg1}" in
    "default")
        EXAMPLE_MODE="full"
        mapfile -t VALID_TEST_FILES < <(find "$EXAMPLE_DIR/A2" -type f -name 'example_*.cpp' | sort)
        fn_example_test
        ;;
    "example_test")
        get_valid_pr_dir
        fn_example_test
        ;;
    *)
        echo "Unknown build option: ${arg1}"
        exit 1
        ;;
esac
}

fn_main "$@"
