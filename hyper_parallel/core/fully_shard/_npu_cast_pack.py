# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# ============================================================================
"""Pack BF16 expert row shards directly into a contiguous FP32 ReduceScatter input."""
import torch
import triton
import triton.language as tl


@triton.jit
def _pack_kernel(src, dst, EXPERTS: tl.constexpr, SHARDS: tl.constexpr, SEGMENT: tl.constexpr,
                 LANES: tl.constexpr, BLOCK: tl.constexpr):
    shard = tl.program_id(0)
    expert = tl.program_id(1)
    source = (expert * SHARDS + shard) * SEGMENT
    output = (shard * EXPERTS + expert) * SEGMENT
    for tile in range(tl.program_id(2), tl.cdiv(SEGMENT, BLOCK), LANES):
        index = tile * BLOCK + tl.arange(0, BLOCK)
        values = tl.load(src + source + index, mask=index < SEGMENT, other=0)
        tl.store(dst + output + index, values.to(tl.float32), mask=index < SEGMENT)


def pack(grad: torch.Tensor, shards: int) -> torch.Tensor:
    """Cast into rank-major FP32 output for a contiguous, evenly sharded rank-3 tensor."""
    experts, rows, cols = grad.shape
    segment = (rows // shards) * cols
    block = 8192
    lanes = min(max(1, triton.cdiv(48, shards * experts)), triton.cdiv(segment, block))
    output = torch.empty(grad.numel(), device=grad.device, dtype=torch.float32)
    _pack_kernel[(shards, experts, lanes)](grad, output, experts, shards, segment, lanes, block, num_warps=4)
    return output
