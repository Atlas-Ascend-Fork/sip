/**
 * Copyright (c) 2025 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

#pragma once

#include <stdexcept>
#include <vector>
#include <cstddef>
#include <limits>
#include "log/log.h"

namespace wten {

template <typename T>
class TheTensor {
public:
    // 禁用拷贝: data_ 为裸指针, 浅拷贝会导致析构时 double-free
    TheTensor(const TheTensor&) = delete;
    TheTensor& operator=(const TheTensor&) = delete;

    TheTensor(const std::vector<int64_t>& shape)
        : shape_(shape), strides_(compute_strides(shape)), size_(compute_size(shape)), data_(new T[size_])
    {}

    TheTensor(TheTensor&& tensor)
        : shape_(std::move(tensor.shape_)),
          strides_(std::move(tensor.strides_)),
          size_(tensor.size_),
          data_(tensor.move_data())
    {
        tensor.size_ = 0;
    }

    TheTensor<T>& operator=(TheTensor<T>&& tensor)
    {
        if (this == &tensor) {
            return *this;
        }
        delete[] data_;
        data_ = tensor.move_data();
        size_ = tensor.size_;
        shape_ = std::move(tensor.shape_);
        strides_ = std::move(tensor.strides_);
        tensor.size_ = 0;
        return *this;
    }

    T& operator[](size_t index) const { return data_[index]; }

    T* data() const { return data_; }

    T* move_data()
    {
        T* data = data_;
        data_ = nullptr;
        return data;
    }

    void free_data() { delete[] move_data(); }

    size_t size() const { return size_; }

    size_t ndim() const { return shape_.size(); }

    const std::vector<int64_t>& shape() const { return shape_; }

    const std::vector<int64_t>& strides() const { return strides_; }

    void reshape(const std::vector<int64_t>& shape)
    {
        if (size_ != compute_size(shape)) {
            ASDSIP_LOG(ERROR) << "Invalid shape.";
            return;
        }

        auto strides = compute_strides(shape);
        auto newShape = shape;
        shape_.swap(newShape);
        strides_.swap(strides);
    }

    ~TheTensor() { delete[] data_; };

private:
    std::vector<int64_t> shape_;
    std::vector<int64_t> strides_;
    size_t size_;
    T* data_;

    size_t compute_size(const std::vector<int64_t>& shape) const
    {
        size_t size = 1;
        const size_t maxElements = static_cast<size_t>(std::numeric_limits<std::ptrdiff_t>::max()) / sizeof(T);
        for (int64_t dim : shape) {
            if (dim < 0) {
                throw std::invalid_argument("Tensor dimensions must be non-negative.");
            }
            if (dim != 0 && size > maxElements / dim) {
                throw std::length_error("Tensor shape exceeds allocation range.");
            }
            size *= static_cast<size_t>(dim);
        }

        return size;
    }

    static std::vector<int64_t> compute_strides(const std::vector<int64_t>& shape)
    {
        std::vector<int64_t> strides(shape.size());
        int64_t stride = 1;
        for (size_t i = shape.size(); i > 0; --i) {
            const int64_t dim = shape[i - 1];
            if (dim < 0) {
                throw std::invalid_argument("Tensor dimensions must be non-negative.");
            }
            if (dim != 0 && stride > std::numeric_limits<int64_t>::max() / dim) {
                throw std::length_error("Tensor shape exceeds stride range.");
            }
            strides[i - 1] = stride;
            stride *= dim;
        }
        return strides;
    }
};

} // namespace wten
