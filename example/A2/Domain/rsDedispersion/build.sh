#!/bin/bash
#
# Copyright (c) 2026 zjianting1 All rights reserved.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
#

set -euo pipefail

# 环境变量缺省时直接报错退出
: ${ASDSIP_HOME_PATH:?the env params ASDSIP_HOME_PATH is not set}
: ${ASCEND_HOME_PATH:?the env params ASCEND_HOME_PATH is not set}

# 路径可能含空格: 关闭词分割与通配展开, 其后变量展开一律不加引号
IFS=
set -f

# 兼容 ASDSIP_HOME_PATH 以 latest 或 latest/ 结尾的情况
asdsip_dir=$ASDSIP_HOME_PATH
case $asdsip_dir in
    */latest/) asdsip_dir=${asdsip_dir%/} ;;
esac
case $asdsip_dir in
    */latest) asdsip_dir=${asdsip_dir%/latest} ;;
esac
if [ ! -d $asdsip_dir ]; then
    echo "the env params ASDSIP_HOME_PATH is not exist."
    exit 1
fi
ASDSIP_HOME_PATH=$asdsip_dir
export ASDSIP_HOME_PATH

# 仅在原值非空时拼接, 避免结尾空条目(等价于把当前目录加入库搜索路径)
ld_lib=${LD_LIBRARY_PATH:-}
case $ld_lib in
    "") export LD_LIBRARY_PATH="$ASDSIP_HOME_PATH/lib" ;;
    *) export LD_LIBRARY_PATH="$ASDSIP_HOME_PATH/lib:$ld_lib" ;;
esac

g++ example_rsDedispersion.cpp \
    -I$ASCEND_HOME_PATH/include/aclnn \
    -I$ASCEND_HOME_PATH/include \
    -L$ASCEND_HOME_PATH/lib64/ -lascendcl -lopapi -lnnopbase \
    -I$ASDSIP_HOME_PATH/include \
    -L$ASDSIP_HOME_PATH/lib -lmki \
    -L$ASDSIP_HOME_PATH/lib -lasdsip \
    -L$ASDSIP_HOME_PATH/lib -lasdsip_core \
    -L$ASDSIP_HOME_PATH/lib -lasdsip_host \
    -o example

echo "Execute the example of DedispersionOperation (incoherent dedispersion, delay-and-sum):"
# 恢复默认 IFS/通配, 使空参调用与多参调用行为一致; 可带参数覆盖形状: ./example nF nT nDm dmMax
IFS=$' \t\n'
set +f
set +e
./example $@
status=$?
set -e
rm -f example
exit $status
