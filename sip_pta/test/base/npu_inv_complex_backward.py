#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Copyright (c) 2026 Huawei Technologies Co., Ltd.
This program is free software, you can redistribute it and/or modify it under the terms and conditions of
CANN Open Software License Agreement Version 2.0 (the "License").
Please refer to the License for details. You may not use this file except in compliance with the License.
THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
See LICENSE in the root of the software repository for the full text of the License.
"""

import unittest

import torch
from npu_inv import _load_impl


class TestComplexInverseBackward(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.impl = _load_impl()

    def test_small_imaginary_gradient_survives_real_cancellation(self):
        y = torch.tensor([[1, 0], [1, 1]], dtype=torch.complex64)
        dy = torch.tensor([[32768 + 0.001j, 0], [-32768, 0]], dtype=torch.complex64)
        actual = self.impl.npu_inv_backward(y, dy)
        expected = -(y.mH @ dy @ y.mH)
        torch.testing.assert_close(actual, expected)

    def test_batched_complex_gradient_matches_autograd(self):
        a = torch.tensor(
            [[[2, 1j], [1, 3]], [[1, -1j], [2j, 4 + 1j]]],
            dtype=torch.complex64,
            requires_grad=True,
        )
        dy = torch.tensor([[1j, 1 - 2j], [3j, -1]], dtype=a.dtype).expand_as(a)
        y = torch.linalg.inv(a)
        (expected,) = torch.autograd.grad(y, a, dy)
        actual = self.impl.npu_inv_backward(y.detach(), dy)
        torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
