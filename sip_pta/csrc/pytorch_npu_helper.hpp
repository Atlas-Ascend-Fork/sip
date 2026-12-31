/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */
#ifndef PYTORCH_NPU_HELPER_HPP_
#define PYTORCH_NPU_HELPER_HPP_

#include <array>
#include <cstddef>
#include <tuple>

#include <atomic>
#include <memory>
#include <vector>
#include "BlasMixCache.h"
#include "FFTMixCache.h"
#include "constants.h"
#include "pytorch_npu_helper_utils.hpp"

inline at::Tensor CopyTensorHostToDevice(const at::Tensor& cpu_tensor)
{
    at::Tensor cpuPinMemTensor = cpu_tensor.pin_memory();
    // 使用当前 NPU 设备号而非硬编码 0，避免多卡环境标量张量被拷贝到非当前设备（issue #197）
    auto deviceIndex = c10_npu::getCurrentNPUStream().device_index();
    return cpuPinMemTensor.to(c10::Device(torch_npu::utils::get_npu_device_type(), deviceIndex),
                              cpuPinMemTensor.scalar_type(), true, true);
}

inline at::Tensor CopyScalarToDevice(const c10::Scalar& cpu_scalar, at::ScalarType scalar_data_type)
{
    return CopyTensorHostToDevice(scalar_to_tensor(cpu_scalar).to(scalar_data_type));
}

inline aclFormat GetTensorAclFormat(size_t dimNum)
{
    aclFormat format = ACL_FORMAT_ND;
    switch (dimNum) {
        case sip_pta::DIM_2:
            format = ACL_FORMAT_NCL;
            break;
        case sip_pta::DIM_4:
            format = ACL_FORMAT_NCHW;
            break;
        case sip_pta::DIM_5:
            format = ACL_FORMAT_NCDHW;
            break;
        default:
            format = ACL_FORMAT_ND;
    }
    return format;
}

inline aclTensor* ConvertWrappedNumberTensor(const at::Tensor& at_tensor, aclDataType acl_data_type,
                                             const c10::SmallVector<int64_t, sip_pta::DIM_5>& storageDims,
                                             aclFormat format)
{
    static const auto aclCreateTensor = GET_OP_API_FUNC(aclCreateTensor);
    c10::Scalar expScalar = ConvertTensorToScalar(at_tensor);
    // 局部张量在函数返回时析构释放设备存储，返回的 aclTensor* 持有悬垂指针
    // 构成 use-after-free（issue #119）。一次算子执行可能连续转换多个标量，
    // 单个 static 槽位会被后续调用覆盖；与 #120 一致，用 thread_local 容器
    // 为每次调用持有独立张量（无覆盖/无别名/无线程竞态，覆盖 EXEC_FUNC 窗口）。
    // thread_local 容器只增不清会随调用次数无界增长（issue #198）。
    // 设置上限：超限时先清空旧持有项再写入。持有容器语义是"覆盖当前算子执行窗口"，
    // 上限清空仅影响前序窗口中早已执行完成的引用，不引入悬垂风险。
    constexpr size_t kScalarHolderLimit = 1024;
    thread_local std::vector<at::Tensor> scalarTensorHolder;
    if (scalarTensorHolder.size() >= kScalarHolderLimit) {
        scalarTensorHolder.clear();
    }
    scalarTensorHolder.push_back(CopyScalarToDevice(expScalar, at_tensor.scalar_type()));
    const at::Tensor& aclInput = scalarTensorHolder.back();
    aclTensor* scalar_acl_tensor = aclCreateTensor(aclInput.sizes().data(), aclInput.sizes().size(), acl_data_type,
                                                   aclInput.strides().data(), aclInput.storage_offset(), format,
                                                   storageDims.data(), storageDims.size(),
                                                   const_cast<void*>(aclInput.storage().data()));
    // 空指针检查（issue #353）：aclCreateTensor 入参非法或内部资源异常时返回 nullptr，
    // 原实现不判空即返回，空指针作为算子入参下传会掩盖真实报错原因甚至空指针解引用
    TORCH_CHECK(scalar_acl_tensor != nullptr,
                "aclCreateTensor failed for wrapped number, detail:", aclGetRecentErrMsg());
    return scalar_acl_tensor;
}

inline aclTensor* ConvertType(const at::Tensor& at_tensor)
{
    static const auto aclCreateTensor = GET_OP_API_FUNC(aclCreateTensor);
    if (aclCreateTensor == nullptr || !at_tensor.defined()) {
        return nullptr;
    }
    at::ScalarType scalar_data_type = at_tensor.scalar_type();
    aclDataType acl_data_type = kATenScalarTypeToAclDataTypeTable[static_cast<int64_t>(scalar_data_type)];
    TORCH_CHECK(acl_data_type != ACL_DT_UNDEFINED,
                std::string(c10::toString(scalar_data_type)) + " has not been supported")
    c10::SmallVector<int64_t, sip_pta::DIM_5> storageDims;
    // if acl_data_type is ACL_STRING, storageDims is empty.
    auto itemsize = at_tensor.itemsize();
    if (itemsize == 0) {
        AT_ERROR("When ConvertType, tensor item size of cannot be zero.");
        return nullptr;
    }
    if (acl_data_type != ACL_STRING) {
        storageDims.push_back(at_tensor.storage().nbytes() / itemsize);
    }
    const aclFormat format = GetTensorAclFormat(at_tensor.sizes().size());

    if (at_tensor.unsafeGetTensorImpl()->is_wrapped_number()) {
        return ConvertWrappedNumberTensor(at_tensor, acl_data_type, storageDims, format);
    }

    aclTensor* acl_tensor = aclCreateTensor(at_tensor.sizes().data(), at_tensor.sizes().size(), acl_data_type,
                                            at_tensor.strides().data(), at_tensor.storage_offset(), format,
                                            storageDims.data(), storageDims.size(),
                                            const_cast<void*>(at_tensor.storage().data()));
    TORCH_CHECK(acl_tensor != nullptr, "aclCreateTensor failed, detail:", aclGetRecentErrMsg());
    return acl_tensor;
}

inline aclScalar* ConvertType(const at::Scalar& at_scalar)
{
    static const auto aclCreateScalar = GET_OP_API_FUNC(aclCreateScalar);
    if (aclCreateScalar == nullptr) {
        return nullptr;
    }

    at::ScalarType scalar_data_type = at_scalar.type();
    aclDataType acl_data_type = kATenScalarTypeToAclDataTypeTable[static_cast<int64_t>(scalar_data_type)];
    TORCH_CHECK(acl_data_type != ACL_DT_UNDEFINED,
                std::string(c10::toString(scalar_data_type)) + " has not been supported")
    aclScalar* acl_scalar = nullptr;
    switch (scalar_data_type) {
        case at::ScalarType::Double: {
            double value = at_scalar.toDouble();
            acl_scalar = aclCreateScalar(&value, acl_data_type);
            break;
        }
        case at::ScalarType::Long: {
            int64_t value = at_scalar.toLong();
            acl_scalar = aclCreateScalar(&value, acl_data_type);
            break;
        }
        case at::ScalarType::Bool: {
            bool value = at_scalar.toBool();
            acl_scalar = aclCreateScalar(&value, acl_data_type);
            break;
        }
        case at::ScalarType::ComplexDouble: {
            auto value = at_scalar.toComplexDouble();
            acl_scalar = aclCreateScalar(&value, acl_data_type);
            break;
        }
        default:
            acl_scalar = nullptr;
            break;
    }
    return acl_scalar;
}

inline aclIntArray* ConvertType(const at::IntArrayRef& at_array)
{
    static const auto aclCreateIntArray = GET_OP_API_FUNC(aclCreateIntArray);
    if (aclCreateIntArray == nullptr) {
        return nullptr;
    }
    auto array = aclCreateIntArray(at_array.data(), at_array.size());
    return array;
}

template <std::size_t N>
inline aclBoolArray* ConvertType(const std::array<bool, N>& value)
{
    static const auto aclCreateBoolArray = GET_OP_API_FUNC(aclCreateBoolArray);
    if (aclCreateBoolArray == nullptr) {
        return nullptr;
    }

    auto array = aclCreateBoolArray(value.data(), value.size());
    return array;
}

inline aclBoolArray* ConvertType(const at::ArrayRef<bool>& value)
{
    static const auto aclCreateBoolArray = GET_OP_API_FUNC(aclCreateBoolArray);
    if (aclCreateBoolArray == nullptr) {
        return nullptr;
    }

    auto array = aclCreateBoolArray(value.data(), value.size());
    return array;
}

inline aclTensorList* ConvertType(const at::TensorList& at_tensor_list)
{
    static const auto aclCreateTensorList = GET_OP_API_FUNC(aclCreateTensorList);
    if (aclCreateTensorList == nullptr) {
        return nullptr;
    }

    std::vector<const aclTensor*> tensor_list(at_tensor_list.size());
    for (size_t i = 0; i < at_tensor_list.size(); i++) {
        tensor_list[i] = ConvertType(at_tensor_list[i]);
    }
    auto acl_tensor_list = aclCreateTensorList(tensor_list.data(), tensor_list.size());
    return acl_tensor_list;
}

inline aclTensor* ConvertType(const c10::optional<at::Tensor>& opt_tensor)
{
    if (opt_tensor.has_value() && opt_tensor.value().defined()) {
        return ConvertType(opt_tensor.value());
    }
    return nullptr;
}

inline aclIntArray* ConvertType(const c10::optional<at::IntArrayRef>& opt_array)
{
    if (opt_array.has_value()) {
        return ConvertType(opt_array.value());
    }
    return nullptr;
}

inline aclScalar* ConvertType(const c10::optional<at::Scalar>& opt_scalar)
{
    if (opt_scalar.has_value()) {
        return ConvertType(opt_scalar.value());
    }
    return nullptr;
}

inline aclDataType ConvertType(const at::ScalarType scalarType)
{
    return kATenScalarTypeToAclDataTypeTable[static_cast<int64_t>(scalarType)];
}

template <typename T>
T ConvertType(T value)
{
    return value;
}

template <typename Tuple, size_t... I>
auto ConvertToOpApiFunc(const Tuple& params, void* opApiAddr, std::index_sequence<I...>)
{
    using OpApiFunc = int (*)(typename std::decay<decltype(std::get<I>(params))>::type...);
    auto func = reinterpret_cast<OpApiFunc>(opApiAddr);
    return func;
}

template <typename Tuple>
auto ConvertToOpApiFunc(const Tuple& params, void* opApiAddr)
{
    static constexpr auto size = std::tuple_size<Tuple>::value;
    return ConvertToOpApiFunc(params, opApiAddr, std::make_index_sequence<size>{});
}

template <typename Tuple, size_t... I, typename... Ts>
void AssignConverted(Tuple& t, std::index_sequence<I...>, Ts&... args)
{
    // 初始化列表保证自左向右求值：第 N 个参数转换抛异常时，前 N-1 个已创建的
    // ACL 对象仍存于 t，由 ConvertTypes 的异常路径统一释放
    (void)std::initializer_list<int>{(std::get<I>(t) = ConvertType(args), 0)...};
}

template <typename... Ts>
auto ConvertTypes(Ts&... args)
{
    // 先按各参数转换结果类型构造默认值元组（ACL 指针为 nullptr，Release 幂等），
    // 再逐个赋值；任一参数转换抛异常（dtype 不支持/itemsize 为 0/aclCreateTensor 失败）
    // 时释放已转换项后重抛，避免同一表达式中前序已创建句柄泄漏（issue #870）
    auto converted = std::tuple<decltype(ConvertType(args))...>{};
    try {
        AssignConverted(converted, std::index_sequence_for<Ts...>{}, args...);
    } catch (...) {
        ReleaseConvertTypes(converted);
        throw;
    }
    return converted;
}

template <typename Function, typename Tuple, size_t... I>
auto call(Function f, Tuple t, std::index_sequence<I...>)
{
    return f(std::get<I>(t)...);
}

template <typename Function, typename Tuple>
auto call(Function f, Tuple t)
{
    static constexpr auto size = std::tuple_size<Tuple>::value;
    return call(f, t, std::make_index_sequence<size>{});
}

inline aclDataType MapAtToAclDataType(at::ScalarType scalar_type)
{
    switch (scalar_type) {
        case at::kFloat:
            return ACL_FLOAT;
        case at::kHalf:
            return ACL_FLOAT16;
        case at::kInt:
            return ACL_INT32;
        case at::kLong:
            return ACL_INT64;
        case at::kDouble:
            return ACL_DOUBLE;
        case at::kByte:
            return ACL_UINT8;
        case at::kChar:
            return ACL_INT8;
        case at::kShort:
            return ACL_INT16;
        case at::kBool:
            return ACL_BOOL;
        case at::kBFloat16:
            return ACL_BF16;
        case at::kComplexFloat:
            return ACL_COMPLEX64;
        case at::kComplexDouble:
            return ACL_COMPLEX128;
        case at::kComplexHalf:
            return ACL_COMPLEX32;
        default:
            return ACL_DT_UNDEFINED;
    }
}
inline Mki::TensorDType ConvertToMkiDType(const at::ScalarType scalarType)
{
    int acl_dtype = int(MapAtToAclDataType(scalarType));
    return static_cast<Mki::TensorDType>(acl_dtype);
}

struct MkiConvertInput {
    const at::Tensor& tensor;
};

inline Mki::Tensor ConvertType(const MkiConvertInput& mkiInput)
{
    at::Tensor at_tensor = mkiInput.tensor;
    TORCH_CHECK(at_tensor.defined(), "at_tensor not defined!");
    TORCH_CHECK(torch_npu::utils::is_npu(at_tensor), "Expected NPU tensor");
    TORCH_CHECK(at_tensor.is_contiguous(), "Expected tensor is contiguous");

    Mki::Tensor mki_tensor;

    mki_tensor.desc.dtype = ConvertToMkiDType(at_tensor.scalar_type());
    mki_tensor.desc.format = Mki::TENSOR_FORMAT_ND;

    auto at_sizes = at_tensor.sizes();
    for (int64_t s : at_sizes) {
        mki_tensor.desc.dims.push_back(s);
    }

    auto at_strides = at_tensor.strides();
    for (int64_t s : at_strides) {
        mki_tensor.desc.strides.push_back(s);
    }

    mki_tensor.desc.offset = at_tensor.storage_offset() * at_tensor.itemsize();
    mki_tensor.data = const_cast<void*>(at_tensor.storage().data());
    mki_tensor.dataSize = at_tensor.nbytes();

    return mki_tensor;
}

inline aclTensor* CreateAclTensorFromAtTensor(const at::Tensor& at_tensor)
{
    // 非连续输入时 .contiguous() 产生的新张量若为局部变量，函数返回即析构释放
    // 设备存储，返回的 aclTensor* 持有悬垂指针构成 use-after-free（issue #120）。
    // 一次算子执行前会连续转换多个张量（如 convolve 的 signal/kernel/output），
    // 单个 static 槽位会被后续调用覆盖导致前序指针再次悬垂；改用 thread_local
    // 容器为每次调用持有独立张量：无跨调用覆盖、无别名、无线程间数据竞态，
    // 生命周期延续至该线程后续调用（覆盖 EXEC_FUNC 同步执行窗口）。
    // 设置上限防止长时服务内存无界增长（issue #198）：超限清空仅释放前序窗口中
    // 早已执行完成的张量，不影响当前窗口的悬垂指针保护语义。
    constexpr size_t kContiguousHolderLimit = 1024;
    thread_local std::vector<at::Tensor> tensorContiguousHolder;
    if (tensorContiguousHolder.size() >= kContiguousHolderLimit) {
        tensorContiguousHolder.clear();
    }
    tensorContiguousHolder.push_back(at_tensor.is_contiguous() ? at_tensor : at_tensor.contiguous());
    const at::Tensor& tensor_contiguous = tensorContiguousHolder.back();

    auto shape = tensor_contiguous.sizes().vec();
    auto strides = tensor_contiguous.strides().vec();
    int64_t dim_num = static_cast<int64_t>(shape.size());
    int64_t offset = 0;
    aclDataType acl_data_type = MapAtToAclDataType(at_tensor.scalar_type());

    // 数据基址取 data_ptr()（自动包含 storage_offset），不能用 storage().data()
    // （storage 首地址）：对"连续但 storage_offset != 0"的视图（如 big[100:200] 批
    // 切片），基址按 storage 首地址解释会整体错位读写且无报错（issue #368，
    // _npu_inv_impl.py::_materialize 注释含实测复现记录 B=953 切片 diff 0.2）。
    // 契约：output 侧调用方必须传入连续且零拷贝语义的张量（当前全部调用点的输出
    // 均为 at::empty/at::empty_like 新建张量，满足该约束）；非连续输入由上方
    // .contiguous() 拷贝路径保证正确性。
    void* device_ptr = const_cast<void*>(tensor_contiguous.data_ptr());

    // 4. 获取函数指针 (注意：aclCreateTensor 是 OP_API 下的接口)
    static const auto aclCreateTensorFunc = GET_OP_API_FUNC(aclCreateTensor);
    if (aclCreateTensorFunc == nullptr) {
        AT_ERROR("Failed to get aclCreateTensor function pointer.");
        return nullptr;
    }

    aclTensor* tensor = aclCreateTensorFunc(shape.data(),   // 1. View Shape
                                            dim_num,        // 2. View Dim Num
                                            acl_data_type,  // 3. DataType
                                            strides.data(), // 4. Strides
                                            offset,         // 5. Offset
                                            ACL_FORMAT_ND,  // 6. Format (固定使用 ND)
                                            shape.data(), // 7. Storage Shape (关键：传原始 shape，满足 > 1 的校验)
                                            dim_num,   // 8. Storage Dim Num
                                            device_ptr // 9. Data Addr
    );
    // 空指针检查（issue #353）：aclCreateTensor 入参非法或内部资源异常时返回 nullptr，
    // 原实现不判空即返回，约 32 处调用点拿到空指针后继续作为算子入参下传
    TORCH_CHECK(tensor != nullptr, "aclCreateTensor failed, detail:", aclGetRecentErrMsg());

    return tensor;
}

uint64_t CalcHashId();

// 通过so文件函数名调用
// 释放时机约定（issue #870）：正常路径行为不变，converted_params 仍在 handler 内
// call(...) 之后、TORCH_CHECK 之前释放（与原实现及 kaiser_window 的 RunOpApiV2 同口径）。
// torch_npu OpCommand 在任务队列模式下 handler 可能在 Run() 返回后的消费线程上执行
// （lambda 按值捕获 converted_params 正是为跨线程存活），宏作用域出口先行析构会使
// handler 读取已销毁的 ACL 描述符构成 use-after-free，因此释放不能移出 handler。
// 异常路径护栏：Run() 在执行 handler 前抛出时 handler 不运行、句柄无人释放，catch 中
// 按 released 标志条件兜底释放。标志用 shared_ptr<atomic<bool>> 按值捕获：生命周期随
// lambda 独立于宏作用域（异步模式下置位发生在消费线程、读取发生在调用线程，atomic
// 避免数据竞争）；ReleaseConvertTypes 对 nullptr 幂等，标志同时防止 handler 已释放
// （如 handler 内 TORCH_CHECK 抛出）后的二次释放。
#define EXEC_FUNC_NAME(ops_api_name, ...)                                                               \
    do {                                                                                                \
        static const auto opApiFuncAddr = GetAsdSipApiFuncAddr(#ops_api_name);                          \
        TORCH_CHECK(opApiFuncAddr != nullptr, #ops_api_name, " not found.");                            \
        auto converted_params = ConvertTypes(__VA_ARGS__);                                              \
        auto handler_released = std::make_shared<std::atomic<bool>>(false);                             \
        auto acl_call = [converted_params, handler_released]() mutable -> int {                         \
            static auto opsFunc = ConvertToOpApiFunc(converted_params, opApiFuncAddr);                  \
            auto opsStats = call(opsFunc, converted_params);                                            \
            ReleaseConvertTypes(converted_params);                                                      \
            handler_released->store(true, std::memory_order_release);                                   \
            TORCH_CHECK(opsStats == 0, "call " #ops_api_name " failed, detail:", aclGetRecentErrMsg()); \
            return opsStats;                                                                            \
        };                                                                                              \
        at_npu::native::OpCommand cmd;                                                                  \
        cmd.Name(#ops_api_name);                                                                        \
        cmd.SetCustomHandler(acl_call);                                                                 \
        try {                                                                                           \
            cmd.Run();                                                                                  \
        } catch (...) {                                                                                 \
            if (!handler_released->load(std::memory_order_acquire)) {                                   \
                ReleaseConvertTypes(converted_params);                                                  \
            }                                                                                           \
            throw;                                                                                      \
        }                                                                                               \
    } while (false)

#define EXEC_FUNC(ops_api, ...)                                                                    \
    do {                                                                                           \
        auto converted_params = ConvertTypes(__VA_ARGS__);                                         \
        auto handler_released = std::make_shared<std::atomic<bool>>(false);                        \
        auto acl_call = [converted_params, handler_released]() mutable -> int {                    \
            auto opsStats = call(ops_api, converted_params);                                       \
            ReleaseConvertTypes(converted_params);                                                 \
            handler_released->store(true, std::memory_order_release);                              \
            TORCH_CHECK(opsStats == 0, "call " #ops_api " failed, detail:", aclGetRecentErrMsg()); \
            return opsStats;                                                                       \
        };                                                                                         \
        at_npu::native::OpCommand cmd;                                                             \
        cmd.Name(#ops_api);                                                                        \
        cmd.SetCustomHandler(acl_call);                                                            \
        try {                                                                                      \
            cmd.Run();                                                                             \
        } catch (...) {                                                                            \
            if (!handler_released->load(std::memory_order_acquire)) {                              \
                ReleaseConvertTypes(converted_params);                                             \
            }                                                                                      \
            throw;                                                                                 \
        }                                                                                          \
    } while (false)

#define EXEC_BLAS_FUNC(ops_api, makePlanFunc, planParam, ...)                                                     \
    do {                                                                                                          \
        auto sip_stream = c10_npu::getCurrentNPUStream().stream(false);                                           \
        AsdSip::asdBlasHandle handle = op_api::getBlasHandle(#ops_api, planParam, makePlanFunc);                  \
        TORCH_CHECK(handle != nullptr, "getBlasHandle failed for ", #ops_api);                                    \
        size_t workspace_size = 0;                                                                                \
        void* workspace_addr = nullptr;                                                                           \
        at::Tensor workspace_tensor;                                                                              \
        auto wsStatus = AsdSip::asdBlasGetWorkspaceSize(handle, workspace_size);                                  \
        TORCH_CHECK(wsStatus == 0, "asdBlasGetWorkspaceSize failed, status: ", wsStatus);                         \
        if (workspace_size > 0) {                                                                                 \
            workspace_tensor = at_npu::native::allocate_workspace(static_cast<long>(workspace_size), sip_stream); \
            workspace_addr = const_cast<void*>(workspace_tensor.storage().data());                                \
        }                                                                                                         \
        auto wsSetStatus = AsdSip::asdBlasSetWorkspace(handle, workspace_addr);                                   \
        TORCH_CHECK(wsSetStatus == 0, "asdBlasSetWorkspace failed, status: ", wsSetStatus);                       \
        auto streamSetStatus = AsdSip::asdBlasSetStream(handle, sip_stream);                                      \
        TORCH_CHECK(streamSetStatus == 0, "asdBlasSetStream failed, status: ", streamSetStatus);                  \
        EXEC_FUNC(ops_api, handle, __VA_ARGS__);                                                                  \
    } while (false)

#define EXEC_FFT_FUNC(ops_api, fftParam, ...)                                                                     \
    do {                                                                                                          \
        auto sip_stream = c10_npu::getCurrentNPUStream().stream(false);                                           \
        AsdSip::asdFftHandle handle = op_api::getFftHandle(fftParam);                                             \
        TORCH_CHECK(handle != nullptr, "getFftHandle failed for ", #ops_api);                                     \
        size_t workspace_size = 0;                                                                                \
        void* workspace_addr = nullptr;                                                                           \
        at::Tensor workspace_tensor;                                                                              \
        auto wsStatus = AsdSip::asdFftGetWorkspaceSize(handle, workspace_size);                                   \
        TORCH_CHECK(wsStatus == 0, "asdFftGetWorkspaceSize failed, status: ", wsStatus);                          \
        if (workspace_size > 0) {                                                                                 \
            workspace_tensor = at_npu::native::allocate_workspace(static_cast<long>(workspace_size), sip_stream); \
            workspace_addr = const_cast<void*>(workspace_tensor.storage().data());                                \
        }                                                                                                         \
        auto wsSetStatus = AsdSip::asdFftSetWorkspace(handle, workspace_addr);                                    \
        TORCH_CHECK(wsSetStatus == 0, "asdFftSetWorkspace failed, status: ", wsSetStatus);                        \
        auto streamSetStatus = AsdSip::asdFftSetStream(handle, sip_stream);                                       \
        TORCH_CHECK(streamSetStatus == 0, "asdFftSetStream failed, status: ", streamSetStatus);                   \
        EXEC_FUNC(ops_api, handle, __VA_ARGS__);                                                                  \
    } while (false)
#endif // PYTORCH_NPU_HELPER_HPP_
