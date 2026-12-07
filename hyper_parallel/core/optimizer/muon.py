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

"""Muon optimizer with HSDP shard-group-aware communication."""

import math
from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field, replace
from functools import lru_cache, partial
from itertools import accumulate, chain, groupby
import logging
from typing import TYPE_CHECKING, Any, Deque, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.distributed as dist

from hyper_parallel.high_availability.group_registry import is_recovery_bootstrapping
from hyper_parallel.core.optimizer.optimizer import AsyncReplicateBroadcaster, BaseDistributedOptimizer
from hyper_parallel.core.optimizer.dtensor_compat import to_local_if_dtensor
from hyper_parallel.core.optimizer.sharding_category import (
    HSDPGroupAssignment,
    ParamShardMeta,
    build_owner_by_size,
)
from hyper_parallel.core.optimizer.muon_shard import (
    DenseShardReturn,
    DenseShardReturnPlan,
    _comm_device_for_group,
    _debug_param_shard_metadata,
    balance_shard_compute_owners,
    build_pad_ns_inputs,
    build_param_shard_metadata_for_group,
    chunk_update_by_layout,
    fused_allgather_dtensor_params,
    get_or_alloc_buffer,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from hyper_multicore.experimental import MuonShardPlan

# Legacy: single-coefficient quintic NS (Keller Jordan / Moonlight).
# Same (a, b, c) applied every step; typically 5 steps.
_NS_LEGACY_COEFFS: Tuple[float, float, float] = (3.4445, -4.7750, 2.0315)

# Asym5: 5-step asymmetric NS (dion). Each step uses different coefficients.
_NS_ASYM5_COEFFS: Tuple[Tuple[float, float, float], ...] = (
    (4.0848, -6.8946, 2.9270),
    (3.9505, -6.3029, 2.6377),
    (3.7418, -5.5913, 2.3037),
    (2.8769, -3.1427, 1.2046),
    (2.8366, -3.0525, 1.2012),
)


@dataclass
class NSInputTransform:
    """Prepared NS tensors and the callback that restores their updates."""

    tensors: List[torch.Tensor]
    restore: Callable[[List[torch.Tensor], torch.Tensor], None]


@dataclass(frozen=True)
class MuonPostUpdateContext:
    """Context supplied to an optional parameter post-update callback."""

    param_fqn: Optional[str]
    logical_shape: Tuple[int, ...]
    lr: float
    weight_decay: float
    step: int


@dataclass(frozen=True)
class _ShardBatch:
    """One batch and its original assignment boundary."""

    group_idx: int
    assignment: HSDPGroupAssignment
    params: List[torch.nn.Parameter]
    last_in_assignment: bool
    compute_owners: Tuple[int, ...] = ()


_PackedShardUpdates = Dict[
    Tuple[int, ...], Tuple[torch.Tensor, List[Tuple[torch.nn.Parameter, int, int]]]
]
_AssignmentEntry = Tuple[int, HSDPGroupAssignment]
_ShardPipelineKey = Tuple[torch.device, Tuple[dist.ProcessGroup, ...], Tuple[dist.ProcessGroup, ...]]
_LocalQueueKey = Tuple[int, torch.device]
_LocalBatches = Deque[List[torch.nn.Parameter]]
_LocalWindowQuotas = Dict[_LocalQueueKey, Deque[int]]


@dataclass
class _ShardPipelineBuffers:
    """Reusable scratch allocated and consumed on the caller's compute stream."""

    gather: Dict = field(default_factory=dict)
    owner: Dict = field(default_factory=dict)
    broadcast: Dict = field(default_factory=dict)


@dataclass
class _BroadcastShardBatch:
    """Packed updates kept alive until the compute stream joins the broadcasts."""

    batch: _ShardBatch
    packed: Union[_PackedShardUpdates, DenseShardReturn]
    works: List[dist.Work]


@dataclass(frozen=True)
class _DistributedExpertWavePlan:
    """The transport sees two independent expert waves for each optimizer parameter."""

    transport: "MuonShardPlan"

    @property
    def group(self) -> dist.ProcessGroup:
        """Return the shard group of the transport plan."""
        return self.transport.group


@dataclass(frozen=True)
class _DistributedW13Waves:
    """Use the same transport plan for each consecutive four-expert wave."""

    transport: "MuonShardPlan"

    @property
    def group(self) -> dist.ProcessGroup:
        """Return the shard group shared by both waves."""
        return self.transport.group


class _DistributedMuonRun:
    """Bind optimizer math and replica completion to the HMC owner pipeline."""

    def __init__(self, optimizer, group, broadcaster, local_window=None):
        from hyper_multicore.experimental import DistributedMegaMuon

        if optimizer.distributed_paired_exchange:
            self.engine = DistributedMegaMuon(group, paired_exchange=True)
        else:
            self.engine = DistributedMegaMuon(group)
        self.optimizer = optimizer
        self.broadcaster = broadcaster
        self.local_window = local_window

    def submit(self, batch, plan, *, momentum_ready: Optional[Callable[[], None]] = None):
        optimizer = self.optimizer
        group = optimizer.param_groups[batch.group_idx]
        first_work = partial(self.local_window, batch.group_idx) if self.local_window is not None else None
        prepacked = (
            optimizer.distributed_direct_momentum and getattr(plan, "contiguous_shards", False)
            and group["nesterov"] and optimizer._update_muon_momentum_mode == "legacy"
            and hasattr(self.engine, "submit_prepacked")
        )
        if not prepacked:
            inputs = optimizer._update_muon_momentum(group, batch.params)
            shards = build_pad_ns_inputs(
                batch.params, inputs, optimizer._param_shard_metadata, fallback_dtype=torch.bfloat16,
            )
            if momentum_ready is not None:
                momentum_ready()
            if isinstance(plan, _DistributedW13Waves):
                self._submit_w13_waves(batch, plan.transport, shards, group, first_work)
                return
        device = to_local_if_dtensor(batch.params[0].data).device if prepacked else shards[0].device
        split_experts = isinstance(plan, _DistributedExpertWavePlan)
        if split_experts:
            shards = [wave for shard in shards for wave in shard.chunk(2, dim=0)]
            plan = plan.transport
        owned = [] if split_experts else [batch.params[i] for i in plan.owned]
        # A contiguous owner plan returns the original BF16 values without any
        # further optimizer transforms. Scale once at each destination's writeback.
        owner_epilogue = optimizer.distributed_owner_epilogue and plan.contiguous_shards
        reuse_w13 = (
            optimizer.distributed_reuse_w13_input and owner_epilogue and not split_experts
            and group["ns_variant"] == "asym5" and group["ns_steps"] == 5 and group["ns_epsilon"] == 1e-10
            and len(owned) == 1 and tuple(owned[0].shape) == _HMC_W13_SHAPE
            and _supports_hmc_muon(device)
        )

        def compute(matrices):
            if reuse_w13:
                # Contiguous exchange reconstructs each owner matrix into a private tensor.
                from hyper_multicore import newton_schulz

                return [newton_schulz(matrices[0], coefficients=_NS_ASYM5_COEFFS,
                                      epsilon=group["ns_epsilon"], reuse_input=True)]
            if split_experts:
                # The existing A3 W13 path already runs each four-expert wave separately.
                # Import the optional backend only on its eligible device path.
                from hyper_multicore import newton_schulz

                outputs = [
                    newton_schulz(matrix.contiguous(), coefficients=_NS_ASYM5_COEFFS,
                                  epsilon=group["ns_epsilon"],
                                  reuse_input=owner_epilogue and optimizer.distributed_reuse_w13_input)
                    for matrix in matrices
                ]
                if owner_epilogue:
                    return outputs
                scale = compute_muon_slice_scale(matrices[0], group["matched_adamw_rms"], group["zero_rms_scale_mode"])
                if group["apply_lr_in_update"]:
                    scale *= -group["lr"]
                return [output.mul_(scale) for output in outputs]
            if getattr(plan, "contiguous_shards", False):
                updates = optimizer._compute_shard_updates(dict(zip(owned, matrices)), group, plan.size,
                                                           return_owner_outputs=True,
                                                           scale_owner_outputs=not owner_epilogue)
            else:
                updates = optimizer._compute_shard_updates(dict(zip(owned, matrices)), group, plan.size)
            return [updates[p] for p in owned]

        def apply(updates):
            if self.local_window is not None:
                self.local_window(batch.group_idx)
            weights = [to_local_if_dtensor(p.data) for p in batch.params]
            if split_experts:
                weights = [wave for weight in weights for wave in weight.chunk(2, dim=0)]
            if owner_epilogue:
                self._apply_owner_return(plan, weights, updates, group)
            else:
                optimizer._update_local_shards(weights, updates, group)
            if batch.last_in_assignment and batch.assignment.is_replicated:
                self.broadcaster.flush_group(batch.assignment)

        if prepacked:
            def prepare(destinations):
                outputs = dict(zip(batch.params, destinations, strict=True))
                inputs = optimizer._update_muon_momentum(group, batch.params, outputs=outputs)
                for param, out in outputs.items():
                    value = inputs.get(param)
                    if value is None:
                        out.zero_()
                    elif value is not out:
                        out.copy_(value)
                if momentum_ready is not None:
                    momentum_ready()

            self.engine.submit_prepacked(plan, device, prepare=prepare, compute=compute, apply=apply,
                                         during_first_gather=first_work)
        else:
            self.engine.submit(plan, shards, compute=compute, apply=apply, during_first_gather=first_work)

    def _apply_owner_return(self, plan, weights, updates, group):
        """Pass same-stream lifetime information only for the local paired results."""
        optimizer = self.optimizer
        if (optimizer.distributed_owner_return_same_stream and optimizer.distributed_paired_exchange
                and plan.size == 2 and plan.contiguous_shards and plan.owned):
            # The paired exchange returns local NS views for owned indices and HCCL views for the peers.
            optimizer._apply_owner_updates(
                weights, updates, plan.shapes, group, current_stream_owners=plan.owned,
                allow_strided_local=optimizer.distributed_strided_owner_return,
            )
        else:
            optimizer._apply_owner_updates(weights, updates, plan.shapes, group)

    def _submit_w13_waves(self, batch, transport, shards, group, first_work):
        """Expose each B4 result while preserving one FP32 momentum update per parameter."""
        # This optional backend is only needed for the supported Ascend layout.
        from hyper_multicore import newton_schulz

        def compute(matrices):
            return [newton_schulz(matrix, coefficients=_NS_ASYM5_COEFFS, epsilon=group["ns_epsilon"])
                    for matrix in matrices]

        def apply(updates, destinations, last_wave):
            if last_wave and self.local_window is not None:
                self.local_window(batch.group_idx)
            self._apply_owner_return(transport, destinations, updates, group)

        weights = [to_local_if_dtensor(param.data) for param in batch.params]
        wave_size = _HMC_W13_WAVE_SHAPE[0]
        for start in (0, wave_size):
            inputs = [shard.narrow(0, start, wave_size) for shard in shards]
            destinations = [weight.narrow(0, start, wave_size) for weight in weights]
            apply_wave = partial(apply, destinations=destinations, last_wave=start == wave_size)
            self.engine.submit(transport, inputs, compute=compute, apply=apply_wave,
                               during_first_gather=first_work if start == 0 else None)


_MUON_ADVANCED_DEFAULTS: Dict[str, Any] = {
    "ns_coefficients": None,
    "ns_epsilon": 1e-10,
    "zeropower_fn": None,
    "momentum_update_fn": None,
    "reshape_fn": None,
    "ns_transform_fn": None,
    "post_update_fn": None,
    "zero_rms_scale_mode": "zero",
    "apply_lr_in_update": False,
    "overlap_shard_comm": False,
    "dense_shard_return": False,
    "distributed_owner_policy": "size",
    "distributed_paired_exchange": False,
    "distributed_owner_epilogue": False,
    "distributed_resident_overlap": False,
    "distributed_dense_coalesce": False,
    "distributed_w13_wave_overlap": False,
    "distributed_early_offload": False,
    "distributed_split_expert_swap": False,
    "distributed_split_swap_copies": False,
    "distributed_dense_tail_overlap": False,
    "distributed_reuse_w13_input": False,
    "distributed_owner_return_same_stream": False,
    "local_expert_fused_ns": False,
    "distributed_strided_owner_return": False,
    "distributed_direct_momentum": False,
    "distributed_expert_drain": False,
}


@dataclass(frozen=True)
class _MuonAdvancedOptions:
    """Validated low-frequency Muon options."""

    ns_coefficients: Optional[Sequence[Tuple[float, float, float]]]
    ns_epsilon: float
    zeropower_fn: Optional[Callable[..., torch.Tensor]]
    momentum_update_fn: Optional[Callable[..., torch.Tensor]]
    reshape_fn: Optional[Callable[..., Any]]
    ns_transform_fn: Optional[Callable[..., Optional[NSInputTransform]]]
    post_update_fn: Optional[Callable[..., None]]
    zero_rms_scale_mode: str
    apply_lr_in_update: bool
    overlap_shard_comm: bool
    dense_shard_return: bool
    distributed_owner_policy: str
    distributed_paired_exchange: bool
    distributed_owner_epilogue: bool
    distributed_resident_overlap: bool
    distributed_dense_coalesce: bool
    distributed_w13_wave_overlap: bool
    distributed_early_offload: bool
    distributed_split_expert_swap: bool
    distributed_split_swap_copies: bool
    distributed_dense_tail_overlap: bool
    distributed_reuse_w13_input: bool
    distributed_owner_return_same_stream: bool
    local_expert_fused_ns: bool
    distributed_strided_owner_return: bool
    distributed_direct_momentum: bool
    distributed_expert_drain: bool


def _resolve_muon_advanced_options(options: Dict[str, Any]) -> _MuonAdvancedOptions:
    """Validate and fill low-frequency Muon keyword options."""
    unknown = options.keys() - _MUON_ADVANCED_DEFAULTS.keys()
    if unknown:
        raise TypeError(f"Muon got unexpected keyword arguments: {', '.join(sorted(unknown))}")
    resolved = dict(_MUON_ADVANCED_DEFAULTS)
    resolved.update(options)
    return _MuonAdvancedOptions(**resolved)


_TransformNSState = Dict[str, Any]


def _resolve_ns_coefficients(
        steps: int,
        ns_variant: str = "asym5",
        ns_coefficients: Optional[Sequence[Tuple[float, float, float]]] = None,
) -> Tuple[Tuple[float, float, float], ...]:
    """Resolve the coefficient prefix shared by native NS and backend construction."""
    if ns_variant == "legacy":
        return (_NS_LEGACY_COEFFS,) * steps
    if ns_variant == "asym5":
        return _NS_ASYM5_COEFFS[:steps]
    if ns_variant == "custom":
        if ns_coefficients is None:
            raise ValueError("ns_coefficients must be provided when ns_variant='custom'")
        if steps > len(ns_coefficients):
            raise ValueError(
                f"ns_steps={steps} exceeds the {len(ns_coefficients)} provided coefficient groups"
            )
        return tuple(tuple(row) for row in ns_coefficients[:steps])
    raise ValueError(f"ns_variant must be 'legacy', 'asym5', or 'custom', got {ns_variant!r}")


_HMC_W13_SHAPE = (8, 2816, 4096)
_HMC_W13_WAVE_SHAPE = (4, 2816, 4096)
_HMC_W2_SHAPE = (8, 4096, 1408)
_HMC_LOCAL_EXPERT_SHAPES = frozenset({_HMC_W13_WAVE_SHAPE, (4, 4096, 1408)})
_HMC_LARGE_DENSE_SHAPES = frozenset({(12288, 4096), (4096, 12288)})
_HMC_ASYM5_SHAPES = frozenset({
    _HMC_W13_SHAPE, _HMC_W2_SHAPE, (16, 4096, 1408), (24, 4096, 1408),
    (12288, 4096), (4096, 12288), (10944, 4096),
})


def _balanced_edp2_batch_sizes(shapes, owners, sizes):
    """Pair the original owners within a contiguous A3 expert assignment."""
    w13_count = shapes.count(_HMC_W13_SHAPE)
    w2_count = len(shapes) - w13_count
    if (not w2_count or w13_count % 2 or w2_count % 2
            or shapes != (_HMC_W13_SHAPE,) * w13_count + (_HMC_W2_SHAPE,) * w2_count
            or any(left == right for left, right in zip(owners[::2], owners[1::2]))):
        return sizes
    if not w13_count and max(sizes) == 5:
        # One extra dispatch shard fills both owners with three B8 tiles each.
        # Only widen a batch if it eliminates a dispatch/return pair.
        full, tail = divmod(w2_count, 6)
        merged = (6,) * full + ((tail,) if tail else ())
        if len(merged) < len(sizes):
            return merged
    w13_batches = w13_count // 2
    w2_batches = len(sizes) - w13_batches
    if not 1 <= w2_batches <= w2_count // 2:
        return sizes

    # One W13 per owner preserves the four-expert compute waves. Up to three W2
    # per owner use the validated B8/B16/B24 calls, all of which execute in eights.
    pairs, extra = divmod(w2_count // 2, w2_batches)
    if pairs + bool(extra) > 3:
        return sizes
    proposed = (2,) * w13_batches + (2 * (pairs + 1),) * extra + (2 * pairs,) * (w2_batches - extra)
    stops = tuple(accumulate(sizes, initial=0))
    w13_per_batch = [min(stop, w13_count) - min(start, w13_count) for start, stop in zip(stops, stops[1:])]
    if any(count not in (0, 2) for count in w13_per_batch):
        return sizes
    # W13 has twice the BF16 payload of W2. Each candidate batch assigns half
    # its payload to each rank, so the original total cap also bounds owner bytes.
    capacity = max(count + size for count, size in zip(w13_per_batch, sizes))
    largest = max(4 if w13_batches else 0, max(proposed[w13_batches:]))
    return proposed if largest <= capacity else sizes


@lru_cache(maxsize=16)
def _supports_hmc_muon(device):
    """Select the validated Torch-NPU arithmetic and chip for this optimizer path."""
    if device.type != "npu":
        return False
    import torch_npu

    return (torch_npu.__version__ == "2.7.1.post8"
            and torch.npu.get_device_name(device).lower() == "ascend910_9382")


def zeropower_via_newtonschulz5(
        ns_inputs: torch.Tensor,
        steps: int,
        ns_variant: str = "asym5",
        epsilon: float = 1e-10,
        ns_coefficients: Optional[Sequence[Tuple[float, float, float]]] = None,
) -> torch.Tensor:
    """Newton-Schulz orthogonalization with preallocated matmul buffers.

    Args:
        ns_inputs: Matrix or matrix batch to orthogonalize.
        steps: Requested iteration count; asym5 uses at most five iterations.
        ns_variant: Built-in legacy/asym5 schedule or an explicit custom schedule.
        epsilon: Normalization epsilon added to the input norm.
        ns_coefficients: Coefficient triples required by the custom variant.

    Returns:
        Orthogonalized updates with the input shape, dtype and device.
    """
    mat_x = ns_inputs
    transposed = ns_inputs.size(-2) > ns_inputs.size(-1)
    if transposed:
        mat_x = mat_x.mT

    # Normalize input before Newton-Schulz iteration.
    mat_x = mat_x / (mat_x.norm(dim=(-2, -1), keepdim=True) + epsilon)

    n_size = mat_x.size(-2)
    buf_a = torch.empty(mat_x.shape[:-2] + (n_size, n_size), dtype=mat_x.dtype, device=mat_x.device)
    buf_b = torch.empty_like(buf_a)
    buf_c = torch.empty(mat_x.shape, dtype=mat_x.dtype, device=mat_x.device)

    step_coeffs = _resolve_ns_coefficients(steps, ns_variant, ns_coefficients)

    for coeff_a, coeff_b, coeff_c in step_coeffs:
        torch.matmul(mat_x, mat_x.mT, out=buf_a)
        torch.matmul(buf_a, buf_a, out=buf_b)
        buf_a.mul_(coeff_b)
        buf_b.mul_(coeff_c)
        buf_a.add_(buf_b)
        torch.matmul(buf_a, mat_x, out=buf_c)
        mat_x.mul_(coeff_a).add_(buf_c)

    del buf_a, buf_b, buf_c

    if transposed:
        mat_x = mat_x.mT

    return mat_x


def compute_muon_slice_scale(
        slice_tensor: torch.Tensor,
        matched_adamw_rms: float,
        zero_rms_scale_mode: str = "zero",
) -> float:
    """Compute Muon scale from the logical matrix dims of a reshaped slice."""
    return _muon_scale_for_shape(tuple(slice_tensor.shape), matched_adamw_rms, zero_rms_scale_mode)


def _muon_scale_for_shape(shape, matched_adamw_rms, zero_rms_scale_mode):
    if not matched_adamw_rms:
        return 1.0 if zero_rms_scale_mode == "use_lr" else 0.0
    if len(shape) == 3 and shape[1] == 1:
        logical_dims = (shape[0], shape[2])
    else:
        logical_dims = shape[-2:]
    return math.sqrt(max(logical_dims)) * matched_adamw_rms


class Muon(BaseDistributedOptimizer):
    """Muon optimizer with HSDP shard-group-aware Newton-Schulz orthogonalization.

    Implements the Muon optimizer which uses Newton-Schulz iteration for matrix
    orthogonalization of gradient updates, with HSDP-aware communication for
    sharded parameters.
    """

    ADDITIONAL_CONFIG_KEYS = set(_MUON_ADVANCED_DEFAULTS)

    def __init__(
            self,
            params: Any,
            lr: float = 2e-2,
            weight_decay: float = 0.1,
            matched_adamw_rms: float = 0.2,
            momentum: Union[float, List[float], Tuple[float, ...]] = 0.95,
            nesterov: bool = True,
            ns_steps: int = 5,
            ns_variant: str = "asym5",
            hsdp_replica_count: Optional[Union[int, Tuple[int, ...]]] = None,
            momentum_mode: str = "legacy",
            compute_backend: str = "native",
            **advanced_options: Any,
    ) -> None:
        """Initialize Muon and build parameter-identity runtime caches.

        Args:
            params: Parameters or parameter groups optimized by Muon.
            lr: Learning rate.
            weight_decay: Decoupled weight-decay coefficient.
            matched_adamw_rms: RMS scale matched to an AdamW update.
            momentum: Momentum coefficient or coefficient pair.
            nesterov: Whether to use Nesterov momentum.
            ns_steps: Newton-Schulz iteration count.
            ns_variant: Newton-Schulz coefficient variant.
            ns_coefficients: Optional custom Newton-Schulz coefficients.
            ns_epsilon: Numerical stability term used during normalization.
            zeropower_fn: Optional ``fn(local_tensor, steps=ns_steps)`` override.
                Return a writable tensor with the same shape, dtype and device.
                The callback owns its coefficient schedule and epsilon; these
                group options are not forwarded. Recreate matching callback
                configuration when restoring an optimizer checkpoint.
            momentum_update_fn: Optional momentum update implementation override.
            reshape_fn: Optional logical-matrix reshape function.
            ns_transform_fn: Optional Newton-Schulz input transformation.
            post_update_fn: Optional callback applied after a parameter update.
            dense_shard_return: Exchange only the local row updates for eligible world-size
                NPU shard groups in the overlapping pipeline. Other layouts use broadcast.
            distributed_owner_epilogue: Fuse update scaling and parameter writeback for contiguous owner returns.
            distributed_resident_overlap: Schedule independent resident dense owner work during expert state transfers
                for the supported A3 packed geometry.
            distributed_dense_coalesce: Combine adjacent large A3 dense batches using distinct owners.
                FSDP32 can coalesce two batches within a swap partition or resident window.
            distributed_w13_wave_overlap: Dispatch and return W13 in four-expert waves for eligible
                A3 EDP2 owner batches. Requires distributed_owner_epilogue.
            distributed_early_offload: Release packed sharded momentum once the last independent BF16
                inputs have been enqueued. Custom momentum and replica callbacks retain the usual fence.
            distributed_split_expert_swap: Split the transferred HY106 expert partitions into
                single HSDP assignments to limit the size of each packed staging arena. Supports
                the EDP2 resident layout and the packed EDP2 and EDP4 expert layouts.
            distributed_split_swap_copies: Run packed H2D and D2H on separate streams
                with the same number of staging arenas.
            distributed_dense_tail_overlap: Finish remaining FSDP64 owner work before waiting
                for the first independent EDP4 expert upload. Uses separate packed copy streams.
            distributed_reuse_w13_input: Reuse private owner input storage for eligible
                A3 W13 NS results. Requires distributed_owner_epilogue and HyperMulticore support.
            distributed_owner_return_same_stream: Avoid allocator stream registration for the
                local NS results of paired owner exchange. Requires distributed_owner_epilogue
                and distributed_paired_exchange.
            local_expert_fused_ns: Apply A3 complete-expert batches using fused NS and
                writeback. Requires a HyperMulticore backend with support for these batches.
            distributed_strided_owner_return: Apply aligned local expert slices in their
                native layout. Requires distributed_owner_return_same_stream and a matching adapter.
            distributed_direct_momentum: Produce legacy Nesterov BF16 values directly in
                contiguous expert dispatch buffers with a compatible HMC owner pipeline.
            distributed_expert_drain: Complete ready expert returns before the second-to-last
                W13 prefetch wait in the split A3 packed schedule.
            distributed_paired_exchange: Combine peer dispatch and return for supported two-rank
                contiguous expert shard plans. Requires a matching HyperMulticore build.
            distributed_owner_policy: "size" uses the original size-based owner assignment.
                "balanced" reassigns existing NS batches by estimated compute and caps the
                largest owner's payload at its original size. Only applies to distributed MegaMuon
                with built-in NS and no model-provided matrix transforms. Use the same policy on all ranks.
                On supported A3 W13 tails it can distribute independent four-expert waves.
                For paired EDP2 experts it can also balance W2 communication batch boundaries.
            overlap_shard_comm: Overlap Muon computation with shard all-gather
                and update broadcast on a single CUDA or NPU shard axis.
                Distribute independent local batches evenly across communication
                windows for their group and device. Set consistently on all ranks.
                Reshape and NS transform callbacks may run in a different order
                across parameters. Custom momentum and post-update callbacks
                use the serial schedule.
            zero_rms_scale_mode: Scaling behavior when matched AdamW RMS is zero.
            apply_lr_in_update: Whether the update callback applies the learning rate.
            hsdp_replica_count: Optional optimizer-state replica group size.
            momentum_mode: Momentum formula, either "legacy" or "vanilla".
                Both modes support distinct update and buffer coefficients.
            compute_backend: "hyper_multicore" uses the optional HMC package for
                FP32 legacy Nesterov and validated five-round BF16 asym5 shapes
                on Ascend910_9382 with torch_npu 2.7.1.post8. Defaults to "native".
                "distributed_mega_muon" also enables overlap and routes sharded inputs and outputs
                through HyperMulticore on eligible NPU process groups.
                An explicit zeropower_fn retains precedence over built-in NS.
        """
        advanced = _resolve_muon_advanced_options(advanced_options)
        if compute_backend not in ("native", "hyper_multicore", "distributed_mega_muon"):
            raise ValueError(f"unsupported Muon compute backend {compute_backend!r}")
        self.compute_backend = compute_backend
        if not isinstance(advanced.local_expert_fused_ns, bool):
            raise TypeError("local_expert_fused_ns must be a bool")
        if advanced.local_expert_fused_ns and compute_backend == "native":
            raise ValueError("local_expert_fused_ns requires a HyperMulticore compute backend")
        self.local_expert_fused_ns = advanced.local_expert_fused_ns
        if not isinstance(advanced.distributed_paired_exchange, bool):
            raise TypeError("distributed_paired_exchange must be a bool")
        if advanced.distributed_paired_exchange and compute_backend != "distributed_mega_muon":
            raise ValueError("distributed_paired_exchange requires distributed_mega_muon")
        self.distributed_paired_exchange = advanced.distributed_paired_exchange
        if not isinstance(advanced.distributed_direct_momentum, bool):
            raise TypeError("distributed_direct_momentum must be a bool")
        if advanced.distributed_direct_momentum and compute_backend != "distributed_mega_muon":
            raise ValueError("distributed_direct_momentum requires distributed_mega_muon")
        self.distributed_direct_momentum = advanced.distributed_direct_momentum
        if not isinstance(advanced.distributed_owner_epilogue, bool):
            raise TypeError("distributed_owner_epilogue must be a bool")
        if advanced.distributed_owner_epilogue and compute_backend != "distributed_mega_muon":
            raise ValueError("distributed_owner_epilogue requires distributed_mega_muon")
        self.distributed_owner_epilogue = advanced.distributed_owner_epilogue
        if not isinstance(advanced.distributed_resident_overlap, bool):
            raise TypeError("distributed_resident_overlap must be a bool")
        if advanced.distributed_resident_overlap and compute_backend != "distributed_mega_muon":
            raise ValueError("distributed_resident_overlap requires distributed_mega_muon")
        self.distributed_resident_overlap = advanced.distributed_resident_overlap
        for option, dependency in (("distributed_dense_coalesce", "distributed_mega_muon"),
                                   ("distributed_early_offload", "distributed_mega_muon"),
                                   ("distributed_split_expert_swap", "distributed_mega_muon"),
                                   ("distributed_split_swap_copies", "distributed_mega_muon"),
                                   ("distributed_dense_tail_overlap", "distributed_split_swap_copies"),
                                   ("distributed_reuse_w13_input", "distributed_owner_epilogue"),
                                   ("distributed_owner_return_same_stream", "distributed_owner_epilogue"),
                                   ("distributed_strided_owner_return", "distributed_owner_return_same_stream"),
                                   ("distributed_expert_drain", "distributed_split_swap_copies"),
                                   ("distributed_w13_wave_overlap", "distributed_owner_epilogue")):
            value = getattr(advanced, option)
            if not isinstance(value, bool):
                raise TypeError(f"{option} must be a bool")
            dependency_enabled = (compute_backend == dependency if dependency == "distributed_mega_muon"
                                  else getattr(advanced, dependency))
            if value and not dependency_enabled:
                raise ValueError(f"{option} requires {dependency}")
            setattr(self, option, value)
        if self.distributed_owner_return_same_stream and not self.distributed_paired_exchange:
            raise ValueError("distributed_owner_return_same_stream requires distributed_paired_exchange")
        if self.distributed_expert_drain and not self.distributed_split_expert_swap:
            raise ValueError("distributed_expert_drain requires distributed_split_expert_swap")
        if advanced.distributed_owner_policy not in ("size", "balanced"):
            raise ValueError("distributed_owner_policy must be 'size' or 'balanced'")
        if advanced.distributed_owner_policy != "size" and compute_backend != "distributed_mega_muon":
            raise ValueError("distributed_owner_policy='balanced' requires distributed_mega_muon")
        if not isinstance(advanced.dense_shard_return, bool):
            raise TypeError("dense_shard_return must be a bool")
        if advanced.dense_shard_return and not (advanced.overlap_shard_comm or compute_backend == "distributed_mega_muon"):
            raise ValueError("dense_shard_return requires overlap_shard_comm")
        if not isinstance(advanced.overlap_shard_comm, bool):
            raise TypeError("overlap_shard_comm must be a bool")
        if momentum_mode not in ("legacy", "vanilla"):
            raise ValueError(
                f"momentum_mode must be 'legacy' or 'vanilla', got {momentum_mode!r}"
            )
        if ns_variant not in ("legacy", "asym5", "custom"):
            raise ValueError(
                f"ns_variant must be 'legacy', 'asym5', or 'custom', got {ns_variant!r}"
            )
        if advanced.ns_epsilon < 0.0 or not math.isfinite(advanced.ns_epsilon):
            raise ValueError(f"ns_epsilon must be a finite non-negative value, got {advanced.ns_epsilon}")
        if advanced.zero_rms_scale_mode not in ("zero", "use_lr"):
            raise ValueError(
                "zero_rms_scale_mode must be 'zero' or 'use_lr', "
                f"got {advanced.zero_rms_scale_mode!r}"
            )
        normalized_coefficients = self._validate_ns_coefficients(
            ns_variant, ns_steps, advanced.ns_coefficients
        )
        if not isinstance(momentum, (list, tuple)):
            momentum = [momentum]
        if len(momentum) == 1:
            momentum = (momentum[0], momentum[0])
        defaults = {
            "lr": lr,
            "weight_decay": weight_decay,
            "matched_adamw_rms": matched_adamw_rms,
            "momentum": momentum,
            "nesterov": nesterov,
            "ns_steps": ns_steps,
            "ns_variant": ns_variant,
            "ns_coefficients": normalized_coefficients,
            "ns_epsilon": advanced.ns_epsilon,
            "zero_rms_scale_mode": advanced.zero_rms_scale_mode,
            "apply_lr_in_update": advanced.apply_lr_in_update,
        }
        super().__init__(params, defaults, is_muon=True, hsdp_replica_count=hsdp_replica_count)
        self.reshape_fn = advanced.reshape_fn
        self.zeropower_fn = advanced.zeropower_fn
        self.momentum_update_fn = advanced.momentum_update_fn
        self._update_muon_momentum_mode = momentum_mode
        self.ns_transform_fn = advanced.ns_transform_fn
        self.post_update_fn = advanced.post_update_fn
        self.overlap_shard_comm = advanced.overlap_shard_comm or compute_backend == "distributed_mega_muon"
        self.dense_shard_return = advanced.dense_shard_return
        self.distributed_owner_policy = advanced.distributed_owner_policy
        self.reset_optimizer_parameters()

    def reset_optimizer_parameters(self) -> None:
        """Rebuild all parameter-identity caches from current param groups."""
        self._group_dtensor_by_mesh()
        if is_recovery_bootstrapping():
            # Peers are parked until communication rebuild. Shape collectives
            # must run on all workers from rebuild_recovery_state instead.
            self._param_shard_metadata = {}
            self._dense_return_plans = {}
            self._distributed_plans = {}
            self._distributed_edp2_cuts = {}
        else:
            self._build_param_shard_metadata()
        if self.hsdp_replica_count is None:
            self.hsdp_replica_count = self._auto_deduce_replica_count()
        # Retain the original cache if graph binding has to roll back.
        self._split_sub_pg_cache = self._split_sub_pg_cache.copy()
        self._split_replicate_groups()
        self._build_hsdp_batch()
        self._build_param_broadcast_info()
        self._classify_parameters_for_step()

    def rebuild_recovery_state(self) -> None:
        """Refresh shard shapes on every rank after existing groups are reinitialized."""
        self._build_param_shard_metadata()

    @staticmethod
    def _validate_ns_coefficients(
            ns_variant: str,
            ns_steps: int,
            ns_coefficients: Optional[Sequence[Tuple[float, float, float]]],
    ) -> Optional[Tuple[Tuple[float, float, float], ...]]:
        """Validate and normalize externally supplied Newton-Schulz coefficients."""
        if ns_variant != "custom":
            if ns_coefficients is not None:
                raise ValueError("ns_coefficients can only be provided when ns_variant='custom'")
            return None
        if not ns_coefficients:
            raise ValueError("ns_coefficients must be provided when ns_variant='custom'")
        if ns_steps > len(ns_coefficients):
            raise ValueError(
                f"ns_steps={ns_steps} exceeds the {len(ns_coefficients)} provided coefficient groups"
            )

        normalized = []
        for index, coefficients in enumerate(ns_coefficients):
            if len(coefficients) != 3:
                raise ValueError(
                    f"ns_coefficients[{index}] must contain exactly three values, got {coefficients!r}"
                )
            normalized_coefficients = tuple(float(value) for value in coefficients)
            if not all(math.isfinite(value) for value in normalized_coefficients):
                raise ValueError(f"ns_coefficients[{index}] must contain only finite values")
            normalized.append(normalized_coefficients)
        return tuple(normalized)

    def __str__(self) -> str:
        """Return the optimizer representation."""
        return super().__repr__()

    __repr__ = __str__

    @torch.no_grad()
    def step(
            self,
            closure: Optional[Callable[[], Any]] = None,
    ) -> Optional[float]:
        """Perform a single optimization step.

        De-duplication is controlled by the caller: ``param_to_ns_input`` should already contain only the owned
        params (via ``hsdp_assign.owned_params``). The caller is responsible for broadcasting the updated params to
        replica peers via ``AsyncReplicateBroadcaster.flush_group``.

        Args:
            closure: Optional callable that reevaluates the model and returns loss.

        Returns:
            The closure loss when provided, otherwise ``None``.
        """
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        broadcaster = AsyncReplicateBroadcaster(self)

        for group in self.param_groups:
            group['step'] = (group.get('step') or 0) + 1

        self._run_step_assignments(broadcaster)
        broadcaster.wait_all()
        return loss

    def _run_step_assignments(self, broadcaster: AsyncReplicateBroadcaster) -> None:
        """Submit shard and independent local batches in one schedule."""
        assignments: Iterable[_AssignmentEntry] = self._step_assignments()
        local_batches: Dict[_LocalQueueKey, _LocalBatches] = {}
        if self.overlap_shard_comm and self.momentum_update_fn is None and self.post_update_fn is None:
            assignments, local_batches = self._plan_overlap_batches(assignments)
        self._process_no_comm_params(local_batches)

        runs = groupby(assignments, self._shard_pipeline_key)
        shard_runs = {}
        quotas: _LocalWindowQuotas = {}
        if any(local_batches.values()):
            runs = [(key, list(run)) for key, run in runs]
            shard_runs, quotas = self._plan_local_overlap_windows(runs, local_batches)

        for run_idx, (key, run) in enumerate(runs):
            if key is None:
                for group_idx, assignment in run:
                    self._process_serial_assignment(group_idx, assignment, broadcaster)
            else:
                device, _, _ = key
                batches = iter(shard_runs[run_idx]) if run_idx in shard_runs else self._iter_shard_batches(run)
                self._process_shard_pipeline(batches, device, broadcaster, local_batches, quotas)
        for (group_idx, _), queue in local_batches.items():
            while queue:
                self._run_local_batch(group_idx, queue)

    def _plan_overlap_batches(
            self, assignments: Iterable[_AssignmentEntry],
    ) -> Tuple[List[_AssignmentEntry], Dict[_LocalQueueKey, _LocalBatches]]:
        """Extract updates that need neither shard collectives nor replica synchronization."""
        entries = list(assignments)
        queues: Dict[_LocalQueueKey, _LocalBatches] = {}
        for entry in entries:
            pipeline_key = self._shard_pipeline_key(entry)
            if pipeline_key is not None:
                queues.setdefault((entry[0], pipeline_key[0]), deque())

        remaining = []
        for group_idx, assignment in entries:
            if not assignment.is_shard and not assignment.is_replicated and assignment.owned_records:
                params = assignment.owned_params
                device = to_local_if_dtensor(params[0]).device
                queue = queues.get((group_idx, device))
                if queue is not None:
                    self._queue_local_batches(params, queue)
                    continue
            remaining.append((group_idx, assignment))
        return remaining, queues

    def _queue_local_batches(self, params: List[torch.nn.Parameter], queue: _LocalBatches) -> None:
        """Plan local work while keeping pending entries free of temporary tensors."""
        for shape_group in self._group_by_shape([param for param in params if param.grad is not None]).values():
            queue.extend(self._split_into_memory_safe_batches(shape_group, shard_size=1))

    def _plan_local_overlap_windows(
            self,
            runs: List[Tuple[Optional[_ShardPipelineKey], List[_AssignmentEntry]]],
            local_batches: Dict[_LocalQueueKey, _LocalBatches],
    ) -> Tuple[Dict[int, List[_ShardBatch]], _LocalWindowQuotas]:
        """Count each run's initial gather and each shard batch's broadcast."""
        shard_runs = {}
        counts = defaultdict(int)
        for run_idx, (key, run) in enumerate(runs):
            if key is None:
                continue
            device = key[0]
            batches = list(self._iter_shard_batches(run))
            shard_runs[run_idx] = batches
            if batches:
                counts[batches[0].group_idx, device] += 1
            for batch in batches:
                counts[batch.group_idx, device] += 1

        quotas = {}
        for key, windows in counts.items():
            num_local = len(local_batches.get(key, ()))
            if num_local:
                quotas[key] = deque(
                    (index + 1) * num_local // windows - index * num_local // windows
                    for index in range(windows)
                )
        return shard_runs, quotas

    def _process_no_comm_params(self, local_batches: Dict[_LocalQueueKey, _LocalBatches]) -> None:
        """Use the same local queue for parameters outside HSDP assignments."""
        no_comm_inputs = []
        for group_idx, group in enumerate(self.param_groups):
            info = self._hsdp_assignment_batches.get(group_idx)
            params = info.get("no_comm", []) if info else self.unshard_params_by_group.get(group_idx, [])
            if local_batches and params:
                eligible = defaultdict(list)
                eager = []
                for param in params:
                    device = to_local_if_dtensor(param).device
                    if (group_idx, device) in local_batches:
                        eligible[device].append(param)
                    else:
                        eager.append(param)
                for device, device_params in eligible.items():
                    self._queue_local_batches(device_params, local_batches[(group_idx, device)])
                params = eager
            no_comm_inputs.append(self._update_muon_momentum(group, params) if params else {})

        for group, ns_inputs in zip(self.param_groups, no_comm_inputs):
            if ns_inputs:
                self._process_unshard_params(group, ns_inputs)
                if self.post_update_fn is not None:
                    self._run_post_update_fn(group, ns_inputs.keys())

    def _run_local_batch(self, group_idx: int, queue: Optional[_LocalBatches]) -> None:
        """Submit one local batch on the caller's compute stream."""
        if queue:
            with torch.profiler.record_function("muon.pipeline.local_ns"):
                group = self.param_groups[group_idx]
                self._process_unshard_params(group, self._update_muon_momentum(group, queue.popleft()))

    def _run_local_window(
            self, group_idx: int, queue: Optional[_LocalBatches], quotas: Optional[Deque[int]],
    ) -> None:
        """Submit the local work allotted to this independent communication window."""
        if quotas:
            for _ in range(quotas.popleft()):
                self._run_local_batch(group_idx, queue)

    def _step_assignments(self) -> Iterator[_AssignmentEntry]:
        """Yield assignments in the original round-robin optimizer group order."""
        by_group = []
        for group_idx in range(len(self.param_groups)):
            batch_groups = self._hsdp_assignment_batches.get(group_idx, {}).get("batch_groups", [])
            by_group.append(list(chain.from_iterable(batch_group["sub_batches"] for batch_group in batch_groups)))
        for batch_idx in range(max(map(len, by_group), default=0)):
            for group_idx, assignments in enumerate(by_group):
                if batch_idx < len(assignments):
                    yield group_idx, assignments[batch_idx]

    def _process_serial_assignment(
            self, group_idx: int, assignment: HSDPGroupAssignment, broadcaster: AsyncReplicateBroadcaster,
            overlap_work: Optional[Callable[[], None]] = None,
    ) -> None:
        """Keep whole-assignment callback inputs and the serial shard path."""
        group = self.param_groups[group_idx]
        ns_inputs = self._update_muon_momentum(group, assignment.owned_params)
        if assignment.is_shard:
            self._process_shard_params(
                group, ns_inputs, [assignment], group_idx, buffer_cache={}, overlap_work=overlap_work,
            )
        elif ns_inputs:
            self._process_unshard_params(group, ns_inputs)
        if self.post_update_fn is not None:
            self._run_post_update_fn(group, ns_inputs.keys())
        broadcaster.flush_group(assignment)

    def _shard_pipeline_key(
            self, entry: Tuple[int, HSDPGroupAssignment],
    ) -> Optional[_ShardPipelineKey]:
        """Only look ahead across consecutive assignments with the same communication groups."""
        _, assignment = entry
        if not self.overlap_shard_comm or self.momentum_update_fn is not None or self.post_update_fn is not None:
            return None
        if not assignment.is_shard or len(assignment.shard_pgs) != 1 or not assignment.owned_records:
            return None
        pg = assignment.shard_pgs[0]
        if pg is None or dist.get_world_size(pg) <= 1:
            return None
        device = to_local_if_dtensor(assignment.owned_records[0].param).device
        if device.type not in ("cuda", "npu"):
            return None
        return device, assignment.shard_pgs, assignment.replicate_pgs

    def _iter_shard_batches(self, assignments: Iterable[Tuple[int, HSDPGroupAssignment]]) -> Iterator[_ShardBatch]:
        """Keep the serial shard batch membership and replica flush boundaries."""
        for group_idx, assignment in assignments:
            shard_size = dist.get_world_size(assignment.shard_pgs[0])
            params = assignment.owned_params
            batches = self._split_into_memory_safe_batches(params, shard_size, shard_size)
            if (shard_size == 2 and getattr(self, "distributed_owner_policy", "size") == "balanced" and len(batches) > 1
                    and any(len(batch) % 2 for batch in batches)):
                batches = self._balance_edp2_batches(group_idx, assignment, params, batches)
            for batch_idx, params in enumerate(batches):
                yield _ShardBatch(group_idx, assignment, params, batch_idx == len(batches) - 1)

    def _balance_edp2_batches(self, group_idx, assignment, params, batches):
        """Keep residency and per-parameter owners fixed while balancing an expert assignment."""
        group = self.param_groups[group_idx]
        if (self.compute_backend != "distributed_mega_muon" or len(assignment.shard_pgs) != 1
                or self.reshape_fn is not None or self.ns_transform_fn is not None or self.zeropower_fn is not None
                or self.momentum_update_fn is not None or self.post_update_fn is not None
                or group["ns_variant"] != "asym5" or group["ns_steps"] != 5 or group["ns_epsilon"] != 1e-10
                or not _supports_hmc_muon(to_local_if_dtensor(params[0]).device)):
            return batches
        sizes = tuple(map(len, batches))
        key = (assignment.shard_pgs[0], group_idx, tuple(params), sizes)
        if key not in self._distributed_edp2_cuts:
            shapes = tuple(tuple(p.shape) for p in params)
            cuts = sizes
            if (all(shape in (_HMC_W13_SHAPE, _HMC_W2_SHAPE) for shape in shapes)
                    and all(p.dtype == torch.float32 and self._equal_shard_axis(p, 2) == 1 for p in params)):
                coords = self._shard_compute_coord[group_idx]
                owners = tuple(coords.get(r.index, (0,))[0] for r in assignment.owned_records)
                cuts = _balanced_edp2_batch_sizes(shapes, owners, sizes)
            self._distributed_edp2_cuts[key] = cuts
        cuts = self._distributed_edp2_cuts[key]
        if cuts == sizes:
            return batches
        stops = tuple(accumulate(cuts, initial=0))
        return [params[start:stop] for start, stop in zip(stops, stops[1:])]

    def _prepare_shard_batch(
            self, batch: _ShardBatch, buffers: _ShardPipelineBuffers, while_gathering: Callable[[], None],
    ) -> Tuple[Dict[torch.nn.Parameter, torch.Tensor], Dict[torch.nn.Parameter, Tuple[int, ...]]]:
        """Pack on the caller stream and submit independent work before waiting for gather."""
        with torch.profiler.record_function("muon.pipeline.gather"):
            ns_inputs = self._update_muon_momentum(self.param_groups[batch.group_idx], batch.params)
            return self._gather_shard_inputs(
                batch.params, ns_inputs, batch.assignment, self._shard_compute_coord[batch.group_idx],
                buffer_cache=buffers.gather, fallback_dtype=torch.bfloat16,
                owner_buffer_cache=buffers.owner, overlap_work=while_gathering,
            )

    def _equal_shard_axis(self, param, size):
        meta = self._param_shard_metadata.get(param)
        if param.ndim < 2 or meta is None or len(meta.stage_metas) != 1:
            return None
        stage = meta.stage_metas[0]
        dim = stage.tensor_dim % param.ndim
        local = list(param.shape)
        local[dim] //= size
        if (param.numel() == 0 or stage.shard_size != size or param.shape[dim] % size
                or stage.split_sizes != (local[dim],) * size or tuple(local) != meta.local_shape):
            return None
        return dim

    def _coalesce_dense_owner_batches(self, first, second, device):
        """Give each large matrix in one FSDP32 window a distinct compute owner."""
        assignment = first.assignment
        if (self.compute_backend != "distributed_mega_muon" or self.reshape_fn is not None
                or self.zeropower_fn is not None or self.ns_transform_fn is not None
                or self.momentum_update_fn is not None or self.post_update_fn is not None
                or first.group_idx != second.group_idx or not first.last_in_assignment or not second.last_in_assignment
                or assignment.is_replicated or second.assignment.is_replicated
                or assignment.shard_pgs != second.assignment.shard_pgs or len(assignment.shard_pgs) != 1
                or len(first.params) != 11 or len(second.params) != 11
                or dist.get_world_size(assignment.shard_pgs[0]) != 32 or not _supports_hmc_muon(device)):
            return None
        group = self.param_groups[first.group_idx]
        if group["ns_variant"] != "asym5" or group["ns_steps"] != 5 or group["ns_epsilon"] != 1e-10:
            return None
        params = first.params + second.params
        if (len({id(param) for param in params}) != len(params)
                or any(tuple(param.shape) not in _HMC_LARGE_DENSE_SHAPES or param.dtype != torch.float32
                       or self._equal_shard_axis(param, 32) is None for param in params)):
            return None
        # The logical group is host-major on the supported HY106 layout.
        # Retain one matrix per owner so no rank receives a bigger full matrix buffer.
        owners = (*range(11), *range(16, 27))
        return replace(first, params=params, compute_owners=owners)

    def _coalesce_fsdp64_owner_batches(self, batches, device):
        """Share at most 44 large matrices across the 64 dense compute owners."""
        if len(batches) not in (2, 4) or device is None or not _supports_hmc_muon(device):
            return None
        first = batches[0]
        process_groups = first.assignment.shard_pgs
        if len(process_groups) != 1 or dist.get_world_size(process_groups[0]) != 64:
            return None
        if (self.compute_backend != "distributed_mega_muon" or self.reshape_fn is not None
                or self.zeropower_fn is not None or self.ns_transform_fn is not None
                or self.momentum_update_fn is not None or self.post_update_fn is not None):
            return None
        if any(batch.group_idx != first.group_idx or not batch.last_in_assignment
               or batch.assignment.is_replicated or batch.assignment.shard_pgs != process_groups
               or len(batch.params) != 11 for batch in batches):
            return None
        params = [param for batch in batches for param in batch.params]
        if (len({id(param) for param in params}) != len(params)
                or any(tuple(param.shape) not in _HMC_LARGE_DENSE_SHAPES or param.dtype != torch.float32
                       or self._equal_shard_axis(param, 64) is None for param in params)):
            return None
        # Spread full matrices over host-major ranks while leasing one full buffer per owner.
        owners = tuple(local + host * 16 for local in range(16) for host in range(4))[:len(params)]
        return replace(first, params=params, compute_owners=owners)

    def _distributed_shard_plan(self, batch, device):
        """Route equal shards using the selected deterministic owner assignment."""
        if device.type != "npu":
            return None
        pg = batch.assignment.shard_pgs[0]
        policy = self.distributed_owner_policy
        group = self.param_groups[batch.group_idx]
        redistribute = (policy == "balanced" and self.reshape_fn is None and self.ns_transform_fn is None
                        and self.zeropower_fn is None)
        allow_expert_waves = (redistribute and group["ns_variant"] == "asym5" and group["ns_steps"] == 5
                              and group["ns_epsilon"] == 1e-10)
        overlap_w13 = (allow_expert_waves and self.distributed_w13_wave_overlap and self.distributed_owner_epilogue
                       and not batch.assignment.is_replicated)
        key = (pg, batch.group_idx, tuple(batch.params), policy, allow_expert_waves,
               batch.compute_owners, overlap_w13, self.distributed_owner_epilogue)
        if key in self._distributed_plans:
            return self._distributed_plans[key]
        from hyper_multicore.experimental import MuonShardPlan

        size = dist.get_world_size(pg)
        axes = [self._equal_shard_axis(param, size) for param in batch.params]
        plan = None
        if axes and None not in axes:
            shapes = [tuple(p.shape) for p in batch.params]
            if batch.compute_owners:
                plan = MuonShardPlan(pg, shapes, batch.compute_owners, axes)
                self._distributed_plans[key] = plan
                return plan
            indices = {r.param: r.index for r in batch.assignment.owned_records}
            coords = self._shard_compute_coord[batch.group_idx]
            owners = [coords.get(indices[p], (0,))[0] for p in batch.params]
            unique_owners = set(owners)
            expert_layout = (
                allow_expert_waves and (size == 2 or (size == 4 and self.distributed_owner_epilogue))
                and self.momentum_update_fn is None and self.post_update_fn is None
                and all(axis == 1 for axis in axes) and all(p.dtype == torch.float32 for p in batch.params)
                and all(shape in (_HMC_W13_SHAPE, _HMC_W2_SHAPE) for shape in shapes)
                and hasattr(MuonShardPlan, "contiguous_shards") and _supports_hmc_muon(device)
            )
            if (overlap_w13 and size == len(owners) == len(unique_owners) == 2 and axes == [1, 1]
                    and all(shape == _HMC_W13_SHAPE for shape in shapes)
                    and all(p.dtype == torch.float32 for p in batch.params)
                    and self.momentum_update_fn is None and self.post_update_fn is None
                    and hasattr(MuonShardPlan, "contiguous_shards") and _supports_hmc_muon(device)):
                transport = MuonShardPlan(pg, [_HMC_W13_WAVE_SHAPE] * 2, owners, axes, contiguous_shards=True)
                plan = _DistributedW13Waves(transport)
            elif (allow_expert_waves and 2 * len(owners) <= size and len(unique_owners) == len(owners)
                    and 0 not in axes and all(shape == _HMC_W13_SHAPE for shape in shapes)
                    and _supports_hmc_muon(device)):
                idle = (rank for rank in range(size) if rank not in unique_owners)
                wave_owners = [rank for owner in owners for rank in (owner, next(idle))]
                transport = MuonShardPlan(pg, [_HMC_W13_WAVE_SHAPE] * len(wave_owners), wave_owners,
                                          [axis for axis in axes for _ in range(2)],
                                          contiguous_shards=expert_layout and size == 4)
                plan = _DistributedExpertWavePlan(transport)
            else:
                if redistribute:
                    matrix_shapes = [self._shape_to_core_shape(shape) for shape in shapes]
                    owners = balance_shard_compute_owners(shapes, matrix_shapes, owners, size)
                if expert_layout:
                    plan = MuonShardPlan(pg, shapes, owners, axes, contiguous_shards=True)
                else:
                    plan = MuonShardPlan(pg, shapes, owners, axes)
        self._distributed_plans[key] = plan
        return plan

    def _run_distributed_shards(self, batches, device, broadcaster, local_batches, quotas):
        def local_window(group_idx):
            key = group_idx, device
            self._run_local_window(group_idx, local_batches.get(key), quotas.get(key))

        plans = ((batch, self._distributed_shard_plan(batch, device)) for batch in batches)
        for supported, segment in groupby(plans, key=lambda item: item[1] is not None):
            first, plan = next(segment)
            if supported:
                run = _DistributedMuonRun(self, plan.group, broadcaster, local_window)
                try:
                    run.submit(first, plan)
                    for batch, plan in segment:
                        run.submit(batch, plan)
                    run.engine.finish()
                except Exception:
                    run.engine.abort()
                    raise
            else:
                self._run_shard_pipeline(first, (b for b, _ in segment), broadcaster, local_batches, device,
                                         _ShardPipelineBuffers(), quotas)

    def _process_shard_pipeline(
            self, batches: Iterator[_ShardBatch], device: torch.device, broadcaster: AsyncReplicateBroadcaster,
            local_batches: Dict[_LocalQueueKey, _LocalBatches],
            quotas: _LocalWindowQuotas,
    ) -> None:
        """Overlap each batch's NS with its neighbors' collectives using two in-flight batches."""
        if getattr(self, "compute_backend", "native") == "distributed_mega_muon":
            try:
                self._run_distributed_shards(batches, device, broadcaster, local_batches, quotas)
            except Exception:
                getattr(torch, device.type).synchronize(device)
                raise
            return
        first = next(batches)
        second = next(batches, None)
        if second is None:
            key = first.group_idx, device
            queue = local_batches.get(key)
            windows = quotas.get(key)
            overlap_work = partial(self._run_local_window, first.group_idx, queue, windows) if windows else None
            self._process_serial_assignment(first.group_idx, first.assignment, broadcaster, overlap_work)
            return

        buffers = _ShardPipelineBuffers()
        try:
            self._run_shard_pipeline(
                first, chain((second,), batches), broadcaster, local_batches, device, buffers, quotas,
            )
        except Exception:
            # Drain any partially submitted collective before releasing its scratch.
            getattr(torch, device.type).synchronize(device)
            raise

    def _run_shard_pipeline(
            self, batch: _ShardBatch, following_batches: Iterator[_ShardBatch], broadcaster: AsyncReplicateBroadcaster,
            local_batches: Dict[_LocalQueueKey, _LocalBatches], device: torch.device,
            buffers: _ShardPipelineBuffers, quotas: _LocalWindowQuotas,
    ) -> None:
        """Overlap process-group collectives with work on the caller's compute stream."""
        def run_local(group_idx: int) -> None:
            key = group_idx, device
            self._run_local_window(group_idx, local_batches.get(key), quotas.get(key))

        inputs, coords = self._prepare_shard_batch(batch, buffers, partial(run_local, batch.group_idx))
        pending = None

        def compute_and_broadcast() -> None:
            nonlocal pending
            pg = batch.assignment.shard_pgs[0]
            with torch.profiler.record_function("muon.pipeline.ns"):
                updates = self._compute_shard_updates(
                    inputs, self.param_groups[batch.group_idx], dist.get_world_size(pg),
                )

            if pending is not None:
                run_local(pending.batch.group_idx)
                self._apply_pipeline_batch(pending, broadcaster)

            # Apply has consumed the previous broadcast slot. Pack before the
            # next gather unpacks into the owner slot, which updates may alias.
            with torch.profiler.record_function("muon.pipeline.broadcast"):
                pending = self._launch_pipeline_return(batch, updates, coords, device, buffers.broadcast)

        for following in following_batches:
            # Queue gather(i+1) before broadcast(i) on the same process group.
            # The callback consumes owner(i) while gather(i+1) is in flight.
            inputs, coords = self._prepare_shard_batch(following, buffers, compute_and_broadcast)
            batch = following
        compute_and_broadcast()
        run_local(batch.group_idx)
        self._apply_pipeline_batch(pending, broadcaster)

    def _launch_pipeline_return(self, batch, updates, coords, device, cache) -> _BroadcastShardBatch:
        """Return NS output using the collective shared by the native and packed-swap pipelines."""
        pg = batch.assignment.shard_pgs[0]
        shard_rank = dist.get_rank(pg)
        if self.dense_shard_return and device.type == "npu" and dist.get_world_size(pg) == dist.get_world_size():
            key = tuple(batch.params)
            if key not in self._dense_return_plans:
                self._dense_return_plans[key] = DenseShardReturnPlan.from_batch(
                    batch.params, coords, self._param_shard_metadata, dist.get_world_size(pg), shard_rank,
                )
            plan = self._dense_return_plans[key]
            if plan is not None:
                packed, work = plan.launch(batch.params, updates, pg, device, cache)
                return _BroadcastShardBatch(batch, packed, [work])
        packed = self._pack_shard_updates(
            batch.params, updates, coords, (shard_rank,), device=device, buffer_cache=cache,
        )
        return _BroadcastShardBatch(batch, packed, self._launch_shard_axis_broadcasts(packed, pg, 0, ()))

    def _apply_pipeline_batch(
            self, pending: _BroadcastShardBatch, broadcaster: AsyncReplicateBroadcaster,
    ) -> None:
        """Join the shard broadcasts on the caller stream before applying or reusing the slot."""
        batch = pending.batch
        with torch.profiler.record_function("muon.pipeline.apply"):
            for work in pending.works:
                work.wait()
            group = self.param_groups[batch.group_idx]
            if isinstance(pending.packed, DenseShardReturn):
                weights = [to_local_if_dtensor(p.data) for p in batch.params]
                updates = [v.view(w.shape) for v, w in zip(pending.packed.local_updates(), weights)]
                self._update_local_shards(weights, updates, group)
            else:
                self._apply_shard_updates(pending.packed, group, batch.assignment)
        if batch.last_in_assignment and batch.assignment.is_replicated:
            broadcaster.flush_group(batch.assignment)

    def _run_post_update_fn(
            self,
            group: Dict[str, Any],
            params: Iterable[torch.nn.Parameter],
    ) -> None:
        """Run the optional model callback on updated owner parameters before broadcast."""
        if self.post_update_fn is None:
            return
        context_values = {
            "lr": group["lr"],
            "weight_decay": group["weight_decay"],
            "step": group["step"],
        }
        for param in params:
            local_tensor = to_local_if_dtensor(param.data)
            context = MuonPostUpdateContext(
                param_fqn=getattr(param, "model_name", None),
                logical_shape=tuple(param.shape),
                **context_values,
            )
            self.post_update_fn(param, local_tensor, context)

    def _classify_parameters_for_step(self) -> None:
        """Classify params by whether the last two dims are sharded.

        unshard: run Newton-Schulz locally.
        shard: all-gather before Newton-Schulz.

        Reads from self._hsdp_assignment_batches which is organized by batch.
        """
        self.unshard_params_by_group: Dict[int, List] = {}
        self.shard_params_by_group: Dict[int, List] = {}
        self.shard_assignments_by_group: Dict[int, List[HSDPGroupAssignment]] = {}
        # Per group: record.index -> shard coord that computes NS.
        self._shard_compute_coord: Dict[int, Dict[int, Tuple[int, ...]]] = {}

        for group_idx, group in enumerate(self.param_groups):
            assignment_info = self._hsdp_assignment_batches.get(group_idx)

            unshard_params = []
            shard_hsdp_assignments: List[HSDPGroupAssignment] = []

            if assignment_info:
                unshard_params.extend(assignment_info["no_comm"])
                for bg in assignment_info["batch_groups"]:
                    for hsdp_assign in bg["sub_batches"]:
                        if hsdp_assign.is_shard:
                            shard_hsdp_assignments.append(hsdp_assign)
                        else:
                            unshard_params.extend(hsdp_assign.owned_params)
            else:
                unshard_params.extend(group["params"])

            # Shard params only include locally owned params; replica ownership is enforced at apply time.
            shard_params = [p for a in shard_hsdp_assignments for p in a.owned_params]

            # Greedily assign NS compute across shard ranks.
            self._shard_compute_coord[group_idx] = {}
            for hsdp_assign in shard_hsdp_assignments:
                shard_sizes, _, _, _ = self._get_shard_info(hsdp_assign)
                compute_by_index = build_owner_by_size(
                    records=hsdp_assign.owned_records,
                    replicate_sizes=shard_sizes,
                )
                self._shard_compute_coord[group_idx].update(compute_by_index)

            self.unshard_params_by_group[group_idx] = unshard_params
            self.shard_assignments_by_group[group_idx] = shard_hsdp_assignments
            self.shard_params_by_group[group_idx] = shard_params

    def _update_muon_momentum(
            self,
            group: Dict[str, Any],
            params: List[torch.Tensor],
            *,
            outputs: Optional[Dict[torch.Tensor, torch.Tensor]] = None,
    ) -> Dict[torch.nn.Parameter, torch.Tensor]:
        """Compute first-order momentum and return bfloat16 NS inputs."""
        momentum = group["momentum"]
        if not isinstance(momentum, (list, tuple)):
            momentum = [momentum]
        if len(momentum) == 1:
            momentum = (momentum[0], momentum[0])
        momentum1, momentum2 = momentum
        # Pre-filter params with valid grads and ensure momentum buffers exist
        valid_params = []
        grads = []
        bufs = []
        for p in params:
            g = p.grad
            if g is None:
                continue
            if "momentum_buffer" not in self.state[p]:
                self.state[p]["momentum_buffer"] = torch.zeros_like(g)
            valid_params.append(p)
            grads.append(g)
            bufs.append(self.state[p]["momentum_buffer"])

        if not valid_params:
            return {}

        grads = [to_local_if_dtensor(grad) for grad in grads]
        bufs = [to_local_if_dtensor(buffer) for buffer in bufs]
        if self.momentum_update_fn is not None:
            custom_updates = list(self.momentum_update_fn(grads, bufs, momentum1, momentum2, group["nesterov"]))
            if len(custom_updates) != len(valid_params):
                raise ValueError(
                    "momentum_update_fn must return one update tensor per input gradient, "
                    f"got {len(custom_updates)} updates for {len(valid_params)} gradients"
                )
            custom_updates = [update.to(torch.bfloat16) for update in custom_updates]
            param_updates = dict(zip(valid_params, custom_updates))
            return param_updates

        if (getattr(self, "compute_backend", "native") in ("hyper_multicore", "distributed_mega_muon")
                and self._update_muon_momentum_mode == "legacy" and group["nesterov"]
                and all(g.dtype == b.dtype == torch.float32 and _supports_hmc_muon(g.device)
                        for g, b in zip(grads, bufs))):
            from hyper_multicore.experimental import muon_nesterov_step

            if outputs is not None:
                return {p: muon_nesterov_step(g, b, momentum1, momentum2, out=outputs[p])
                        for p, g, b in zip(valid_params, grads, bufs)}
            return {p: muon_nesterov_step(g, b, momentum1, momentum2) for p, g, b in zip(valid_params, grads, bufs)}

        if self._update_muon_momentum_mode == "vanilla":
            # Match vanilla implementation in Muon paper & PyTorch implementation:
            # m_for_update = (1 - momentum1) * grad + momentum1 * m_old
            # m_new = (1 - momentum2) * grad + momentum2 * m_old
            # Fold the Nesterov interpolation into one lerp with momentum1 squared.
            # pylint: disable=protected-access
            update_momentum = momentum1 ** 2 if group["nesterov"] else momentum1
            local_us = torch._foreach_lerp(grads, bufs, weight=update_momentum)
            torch._foreach_lerp_(bufs, grads, weight=1 - momentum2)
        elif self._update_muon_momentum_mode == "legacy":
            # Match muon_update_core():
            # m_for_update = grad + momentum1 * m_old
            # m_new = grad + momentum2 * m_old
            # pylint: disable=protected-access
            local_us = torch._foreach_add(grads, bufs, alpha=momentum1)

            torch._foreach_mul_(bufs, momentum2)
            torch._foreach_add_(bufs, grads)

            if group["nesterov"]:
                torch._foreach_mul_(local_us, momentum1)
                torch._foreach_add_(local_us, grads)
        else:
            raise ValueError(
                "Muon._update_muon_momentum_mode must be 'vanilla' or 'legacy', "
                f"got {self._update_muon_momentum_mode!r}"
            )

        if local_us[0].dtype != torch.bfloat16:
            local_us = [update.to(torch.bfloat16) for update in local_us]

        param_updates = dict(zip(valid_params, local_us))
        return param_updates

    def _process_unshard_params(
            self,
            group: Dict[str, Any],
            param_to_ns_input: Dict[torch.nn.Parameter, torch.Tensor],
    ) -> None:
        """Process un-sharded params: shape-group -> memory-batch -> NS -> local update."""
        lr = group["lr"]
        weight_decay = group["weight_decay"]

        # empty params are not processed in muon, for uneven shard
        param_to_ns_input = {
            p: ns_input for p, ns_input in param_to_ns_input.items() if ns_input.numel() > 0
        }
        if not param_to_ns_input:
            return

        shape_groups = self._group_by_shape(list(param_to_ns_input.keys()))
        for _, p_list in shape_groups.items():
            safe_batches = self._split_into_memory_safe_batches(p_list, shard_size=1)

            for sub_batch in safe_batches:
                if self._apply_hmc_local_updates(group, sub_batch, param_to_ns_input):
                    continue
                updates_dict = self._compute_batched_ns_updates(
                    sub_batch, param_to_ns_input, group, no_shard=True
                )

                local_params = [to_local_if_dtensor(p.data) for p in sub_batch]
                local_updates = [updates_dict[p].view(lp.shape) for p, lp in zip(sub_batch, local_params)]

                if weight_decay != 0.0:
                    # pylint: disable=protected-access
                    torch._foreach_mul_(local_params, 1 - lr * weight_decay)
                # pylint: disable=protected-access
                apply_alpha = 1.0 if group["apply_lr_in_update"] else -lr
                torch._foreach_add_(local_params, local_updates, alpha=apply_alpha)

    def _apply_hmc_local_updates(self, group, params, ns_inputs) -> bool:
        """Apply independent plain matrix updates directly from the NS outputs."""
        backend = getattr(self, "compute_backend", "native")
        local_experts = (
            getattr(self, "local_expert_fused_ns", False) and backend in ("hyper_multicore", "distributed_mega_muon")
            and group["ns_variant"] == "asym5" and group["ns_steps"] == 5 and group["ns_epsilon"] == 1e-10
            and all(tuple(ns_inputs[p].shape) in _HMC_LOCAL_EXPERT_SHAPES for p in params)
        )
        if ((backend != "hyper_multicore" and not local_experts)
                or self.ns_transform_fn is not None or self.reshape_fn is not None
                or self.zeropower_fn is not None or self.momentum_update_fn is not None):
            return False
        weights = [to_local_if_dtensor(p.data) for p in params]
        inputs = [ns_inputs[p] for p in params]
        if (not all(w.shape == u.shape and w.dtype == torch.float32 and u.dtype == torch.bfloat16
                    and (getattr(p, "local_shape", None) is None or tuple(p.local_shape) == tuple(w.shape))
                    and u.is_contiguous() and (u.ndim == 2 or (u.ndim == 3 and u.size(1) != 1))
                    and _supports_hmc_muon(w.device) for p, w, u in zip(params, weights, inputs))
                or len({w.untyped_storage().data_ptr() for w in weights}) != len(weights)):
            return False
        from hyper_multicore.experimental import apply_muon_update_

        if local_experts:
            from hyper_multicore import newton_schulz

            # Built-in momentum has produced independent BF16 input storage.
            updates = (
                newton_schulz(value, coefficients=_NS_ASYM5_COEFFS, epsilon=group["ns_epsilon"], reuse_input=True)
                for value in inputs
            )
        else:
            updates = self._compute_batched_ns_outputs_for_tensors(
                inputs, group["ns_steps"], group["ns_variant"], group["ns_coefficients"], group["ns_epsilon"]
            )
        lr = group["lr"]
        for weight, update in zip(weights, updates):
            scale = compute_muon_slice_scale(update, group["matched_adamw_rms"], group["zero_rms_scale_mode"])
            if group["apply_lr_in_update"]:
                scale *= -lr
            apply_muon_update_(weight, update, scale, 1 - lr * group["weight_decay"],
                               1.0 if group["apply_lr_in_update"] else -lr, update_on_current_stream=True)
        return True

    def _gather_and_compute_shard_updates(
            self,
            valid_params: List[torch.nn.Parameter],
            param_to_ns_input: Dict[torch.nn.Parameter, torch.Tensor],
            hsdp_assign: HSDPGroupAssignment,
            shard_compute_coord: Dict[int, Tuple[int, ...]],
            group: Dict[str, Any],
            buffer_cache: Optional[Dict],
            overlap_work: Optional[Callable[[], None]] = None,
    ) -> Tuple[
        Dict[torch.nn.Parameter, torch.Tensor],
        Dict[torch.nn.Parameter, Tuple[int, ...]],
    ]:
        """Gather NS inputs and compute updates for locally-assigned shard params.

        Returns:
            (my_updates, param_compute_coord) for this HSDP assignment.
        """
        # Gradient-free ranks must match their peers' BF16 NS payload and padding,
        # including when a single pipeline batch falls back to this serial path.
        gathered_inputs, compute_coords = self._gather_shard_inputs(
            valid_params, param_to_ns_input, hsdp_assign, shard_compute_coord, buffer_cache,
            fallback_dtype=torch.bfloat16, overlap_work=overlap_work,
        )
        shard_size = self._get_shard_info(hsdp_assign)[-1]
        return self._compute_shard_updates(gathered_inputs, group, shard_size), compute_coords

    def _gather_shard_inputs(
            self,
            params: List[torch.nn.Parameter],
            param_to_ns_input: Dict[torch.nn.Parameter, torch.Tensor],
            hsdp_assign: HSDPGroupAssignment,
            shard_compute_coord: Dict[int, Tuple[int, ...]],
            buffer_cache: Optional[Dict],
            fallback_dtype: Optional[torch.dtype] = None,
            overlap_work: Optional[Callable[[], None]] = None,
            owner_buffer_cache: Optional[Dict] = None,
    ) -> Tuple[Dict[torch.nn.Parameter, torch.Tensor], Dict[torch.nn.Parameter, Tuple[int, ...]]]:
        """Gather a fused buffer and retain only locally assigned NS inputs."""
        shard_sizes, local_coords, shard_pgs, _ = self._get_shard_info(hsdp_assign)
        param_to_index = {record.param: record.index for record in hsdp_assign.owned_records}
        param_compute_coord: Dict[torch.nn.Parameter, Tuple[int, ...]] = {}
        my_indices: set = set()

        for idx, p in enumerate(params):
            p_index = param_to_index[p]
            compute_coord = shard_compute_coord.get(p_index, (0,) * len(shard_sizes))
            param_compute_coord[p] = compute_coord
            if compute_coord == local_coords:
                my_indices.add(idx)

        local_inputs = build_pad_ns_inputs(
            params,
            param_to_ns_input,
            self._param_shard_metadata,
            fallback_dtype=fallback_dtype,
        )
        param_shard_metadata = [self._param_shard_metadata.get(p) for p in params]
        gathered_list = fused_allgather_dtensor_params(
            local_inputs, shard_pgs, hsdp_assign.layout_spec,
            param_shard_metadata=param_shard_metadata,
            buffer_cache=buffer_cache,
            keep_indices=my_indices,
            while_gathering=overlap_work,
            owner_buffer_cache=owner_buffer_cache,
        )
        return {p: full_input for p, full_input in zip(params, gathered_list)
                if full_input is not None}, param_compute_coord

    def _compute_shard_updates(
            self,
            gathered_inputs: Dict[torch.nn.Parameter, torch.Tensor],
            group: Dict[str, Any],
            shard_size: int,
            *,
            return_owner_outputs: bool = False,
            scale_owner_outputs: bool = True,
    ) -> Dict[torch.nn.Parameter, torch.Tensor]:
        """Use the same NS shape groups for serial and overlapping shard batches."""
        my_updates: Dict[torch.nn.Parameter, torch.Tensor] = {}
        for params in self._group_by_shape(list(gathered_inputs)).values():
            for batch in self._split_into_memory_safe_batches(params, shard_size=shard_size):
                if return_owner_outputs:
                    # The transport can pack fresh NS results directly. No reshape callback is active.
                    matrices = [gathered_inputs[p] for p in batch]
                    outputs = self._plain_ns_outputs(matrices, group)
                    if scale_owner_outputs:
                        self._scale_ns_outputs(outputs, group)
                    my_updates.update(zip(batch, outputs))
                else:
                    my_updates.update(self._compute_batched_ns_updates(batch, gathered_inputs, group))
        return my_updates

    def _process_shard_params(
            self,
            group: Dict[str, Any],
            param_to_ns_input: Dict[torch.nn.Parameter, torch.Tensor],
            hsdp_assignments: List[HSDPGroupAssignment],
            group_idx: int,
            buffer_cache: Optional[Dict] = None,
            overlap_work: Optional[Callable[[], None]] = None,
    ) -> None:
        """Process sharded params with greedy shard-group compute assignment."""
        shard_compute_coord = self._shard_compute_coord.get(group_idx, {})

        for hsdp_assign in hsdp_assignments:
            owned_params = hsdp_assign.owned_params
            # Communication membership is static per assignment. Ranks with empty
            # local shards still participate via build_pad_ns_inputs().
            valid_params = owned_params

            shard_sizes, _, shard_pgs, total_shard_size = self._get_shard_info(hsdp_assign)

            # uneven shard check
            shard_pgs_rank = []
            for pg in shard_pgs:
                pg_rank = torch.distributed.get_process_group_ranks(pg)
                shard_pgs_rank.append(pg_rank)

            for p in valid_params:
                if tuple(p.shape)[0] % shard_sizes[0] != 0:
                    logger.debug_rank0(
                        "[hyper-optimizer uneven-shard] p %s placement %s device_mesh %s "
                        "local_shape %s global_shape %s pg_rank %s shard_sizes %s",
                        getattr(p, "model_name", None),
                        p.placements,
                        p.device_mesh,
                        p.to_local().shape,
                        p.shape,
                        shard_pgs_rank,
                        shard_sizes,
                    )

            if valid_params:
                safe_batches = self._split_into_memory_safe_batches(
                    valid_params, shard_size=total_shard_size, min_batch_size=total_shard_size
                )
                for sub_batch in safe_batches:
                    my_updates, param_compute_coord = self._gather_and_compute_shard_updates(
                        sub_batch, param_to_ns_input, hsdp_assign,
                        shard_compute_coord, group, buffer_cache, overlap_work,
                    )

                    self._fused_broadcast_and_apply(
                        sub_batch, my_updates, param_compute_coord,
                        group, hsdp_assign, overlap_work,
                    )

    def _group_by_shape(
            self,
            params: List[torch.nn.Parameter],
    ) -> Dict[tuple, List[torch.nn.Parameter]]:
        """Group parameters by their last-2-dim shape (A, B) for batched NS.

        [1024, 1024], [1024, 1, 1024], and [3, 1024, 1024] all map to
        key (1024, 1024) for maximum batch merging.
        """
        groups = defaultdict(list)

        for p in params:
            core_shape = self._shape_to_core_shape(tuple(p.shape))
            groups[core_shape].append(p)

        return groups

    @staticmethod
    def _shape_to_core_shape(shape: Tuple[int, ...]) -> Tuple[int, int]:
        if len(shape) == 2:
            return (shape[0], shape[1])
        if len(shape) == 3 and shape[1] == 1:
            return (shape[0], shape[2])
        if len(shape) >= 3:
            return (shape[-2], shape[-1])
        raise ValueError('1D parameters are not supported in Muon')

    def _reshape_ns_input(
            self,
            param: torch.nn.Parameter,
            ns_input: torch.Tensor,
    ) -> Tuple[torch.Tensor, List[torch.Tensor]]:
        """Return the contiguous NS input and any reshape views used for NS."""
        working_input = ns_input if ns_input.is_contiguous() else ns_input.contiguous()
        if self.reshape_fn is None:
            return working_input, [working_input]

        param_fqn = param.model_name
        if param_fqn is None:
            return working_input, [working_input]

        reshaped_inputs = list(self.reshape_fn(param_fqn, working_input))
        if not reshaped_inputs:
            return working_input, [working_input]

        if reshaped_inputs[0].shape != working_input.shape:
            logger.info_rank0(
                "Reshape %s from %s to %s",
                param_fqn,
                working_input.shape,
                reshaped_inputs[0].shape,
            )

        for reshaped_input in reshaped_inputs:
            if reshaped_input.untyped_storage().data_ptr() != working_input.untyped_storage().data_ptr():
                raise ValueError("reshape_fn must return views that share storage with the working NS input tensor")

        return working_input, reshaped_inputs

    def _prepare_ns_transform(
            self,
            param: torch.nn.Parameter,
            ns_input: torch.Tensor,
    ) -> Tuple[torch.Tensor, NSInputTransform]:
        """Route one parameter through custom, zero-copy, or identity NS preparation."""
        working_input = ns_input if ns_input.is_contiguous() else ns_input.contiguous()
        param_fqn = getattr(param, "model_name", None)
        if self.ns_transform_fn is not None and param_fqn is not None:
            transform = self.ns_transform_fn(param_fqn, working_input)
            if transform is not None:
                self._validate_ns_transform(transform, working_input)
                return working_input, transform

        _, reshaped_inputs = self._reshape_ns_input(param, working_input)

        def restore_view_updates(updates: List[torch.Tensor], output: torch.Tensor) -> None:
            """Write reshaped NS updates back into the views and the working input."""
            for reshaped_input, update in zip(reshaped_inputs, updates):
                reshaped_input.copy_(update.contiguous().view_as(reshaped_input))
            if output.untyped_storage().data_ptr() != working_input.untyped_storage().data_ptr():
                output.copy_(working_input)

        return working_input, NSInputTransform(tensors=reshaped_inputs, restore=restore_view_updates)

    @staticmethod
    def _validate_ns_transform(transform: NSInputTransform, working_input: torch.Tensor) -> None:
        """Validate a model-provided reversible NS transform."""
        if not isinstance(transform, NSInputTransform):
            raise ValueError(
                "ns_transform_fn must return NSInputTransform or None, "
                f"got {type(transform).__name__}"
            )
        if not transform.tensors:
            raise ValueError("NSInputTransform.tensors must not be empty")
        for index, tensor in enumerate(transform.tensors):
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"NSInputTransform.tensors[{index}] must be a torch.Tensor")
            if tensor.device != working_input.device:
                raise ValueError("NSInputTransform tensors must be on the same device as the NS input")
            if tensor.dtype != working_input.dtype:
                raise ValueError("NSInputTransform tensors must have the same dtype as the NS input")
            if tensor.dim() < 2:
                raise ValueError("NSInputTransform tensors must have at least two dimensions")
        if not callable(transform.restore):
            raise ValueError("NSInputTransform.restore must be callable")

    def _compute_batched_ns_outputs_for_tensors(
            self,
            tensor_list: List[torch.Tensor],
            ns_steps: int,
            ns_variant: str = "asym5",
            ns_coefficients: Optional[Sequence[Tuple[float, float, float]]] = None,
            ns_epsilon: float = 1e-10,
    ) -> List[torch.Tensor]:
        """Run batched NS on mixed-shape tensors and restore their original shapes."""

        if not tensor_list:
            return []

        state = {"inputs_3d": [], "slice_sizes": [], "shapes_info": [], "restored_updates": [], "current_idx": 0}

        for tensor in tensor_list:
            origin_shape = tuple(tensor.shape)
            is_conv = False

            if len(origin_shape) == 2:
                inp_3d = tensor.unsqueeze(0)
                n_dim = 1
            elif len(origin_shape) == 3 and origin_shape[1] == 1:
                inp_3d = tensor.squeeze(1).unsqueeze(0)
                is_conv = True
                n_dim = 1
            elif len(origin_shape) == 3:
                inp_3d = tensor
                n_dim = origin_shape[0]
            else:
                inp_3d = tensor.reshape(-1, origin_shape[-2], origin_shape[-1])
                n_dim = inp_3d.shape[0]

            state["inputs_3d"].append(inp_3d)
            state["slice_sizes"].append(n_dim)
            state["shapes_info"].append((origin_shape, is_conv))

        parts = state["inputs_3d"]
        if (getattr(self, "compute_backend", "native") in ("hyper_multicore", "distributed_mega_muon") and self.zeropower_fn is None
                and len(parts) == 1 and parts[0].is_contiguous() and _supports_hmc_muon(parts[0].device)):
            # Both built-in NS implementations normalize into fresh storage.
            merged_input = parts[0]
        else:
            merged_input = torch.cat(parts, dim=0)

        if merged_input.shape[0] == 1:
            merged_input = merged_input.squeeze(0)

        if self.zeropower_fn is not None:
            merged_update = self.zeropower_fn(merged_input, steps=ns_steps)
        elif (getattr(self, "compute_backend", "native") in ("hyper_multicore", "distributed_mega_muon")
              and ns_variant == "asym5" and ns_steps == 5 and ns_epsilon == 1e-10
              and merged_input.dtype == torch.bfloat16 and tuple(merged_input.shape) in _HMC_ASYM5_SHAPES
              and _supports_hmc_muon(merged_input.device)):
            from hyper_multicore import newton_schulz

            merged_update = newton_schulz(merged_input, coefficients=_NS_ASYM5_COEFFS, epsilon=ns_epsilon)
        else:
            merged_update = zeropower_via_newtonschulz5(
                merged_input,
                steps=ns_steps,
                ns_variant=ns_variant,
                epsilon=ns_epsilon,
                ns_coefficients=ns_coefficients,
            )

        if merged_input.dim() == 2:
            merged_update = merged_update.unsqueeze(0)
        del merged_input

        for n_dim, (origin_shape, is_conv) in zip(state["slice_sizes"], state["shapes_info"]):
            update = merged_update[state["current_idx"]:state["current_idx"] + n_dim]
            state["current_idx"] += n_dim

            if is_conv:
                update = update.squeeze(0).unsqueeze(1)
            elif len(origin_shape) == 2:
                update = update.squeeze(0)
            elif len(origin_shape) >= 4:
                update = update.reshape(origin_shape)

            state["restored_updates"].append(update)

        del merged_update
        return state["restored_updates"]

    def _split_into_memory_safe_batches(
            self,
            p_list: List[torch.nn.Parameter],
            shard_size: int = 1,
            min_batch_size: int = 1,
    ) -> List[List[torch.nn.Parameter]]:
        """Split parameters into memory-safe batches to prevent OOM during NS.

        The per-batch element limit is scaled down by shard_size to account
        for the memory amplification from allgather. Sharded paths prioritize
        filling the compute-owner ranks before applying this soft limit.
        """
        max_numel_per_batch = 512 * 1024 * 1024 // shard_size
        min_batch_size = max(1, min_batch_size)

        batches = []
        current_batch = []
        current_count = 0

        for p in p_list:
            p_count = p.numel()
            if (
                    len(current_batch) >= min_batch_size
                    and current_count + p_count > max_numel_per_batch
            ):
                batches.append(current_batch)
                current_batch = [p]
                current_count = p_count
            else:
                current_batch.append(p)
                current_count += p_count

        if current_batch:
            batches.append(current_batch)

        return batches

    def _compute_batched_ns_updates(
            self,
            p_list: List[torch.nn.Parameter],
            ns_inputs: Dict[torch.nn.Parameter, torch.Tensor],
            group: Dict[str, Any],
            no_shard: bool = False
    ) -> Dict[torch.nn.Parameter, torch.Tensor]:
        """Route batched NS through the native or reversible-transform path."""
        if self.ns_transform_fn is None:
            return self._compute_batched_ns_updates_fast(p_list, ns_inputs, group, no_shard)
        return self._compute_batched_ns_updates_with_transform(p_list, ns_inputs, group, no_shard)

    def _plain_ns_outputs(self, matrices, group):
        return self._compute_batched_ns_outputs_for_tensors(
            matrices, group["ns_steps"], group["ns_variant"], group["ns_coefficients"], group["ns_epsilon"]
        )

    @staticmethod
    def _scale_ns_outputs(updates, group):
        for update in updates:
            scale = compute_muon_slice_scale(update, group["matched_adamw_rms"], group["zero_rms_scale_mode"])
            if group["apply_lr_in_update"]:
                scale *= -group["lr"]
            update.mul_(scale)

    def _compute_batched_ns_updates_fast(
            self,
            p_list: List[torch.nn.Parameter],
            ns_inputs: Dict[torch.nn.Parameter, torch.Tensor],
            group: Dict[str, Any],
            no_shard: bool = False,
    ) -> Dict[torch.nn.Parameter, torch.Tensor]:
        """Compute native reshape/view NS updates without transform bookkeeping."""
        if not p_list:
            return {}
        state = {"reshape_groups": defaultdict(list), "origin_shapes": {}, "working_inputs": {}, "restored": {}}
        for param in p_list:
            local_shape = getattr(param, "local_shape", None)
            if local_shape is None:
                local_shape = to_local_if_dtensor(param.data).shape
            state["origin_shapes"][param] = tuple(local_shape) if no_shard else tuple(param.shape)
            working_input, reshaped_inputs = self._reshape_ns_input(
                param, ns_inputs[param].view(state["origin_shapes"][param])
            )
            state["working_inputs"][param] = working_input
            for reshaped_input in reshaped_inputs:
                state["reshape_groups"][self._shape_to_core_shape(tuple(reshaped_input.shape))].append(
                    reshaped_input
                )
        for tensor_list in state["reshape_groups"].values():
            updates = self._plain_ns_outputs(tensor_list, group)
            self._scale_ns_outputs(updates, group)
            for reshaped_input, update in zip(tensor_list, updates):
                reshaped_input.copy_(update.contiguous().view_as(reshaped_input))

        for param in p_list:
            update = ns_inputs[param].view(state["origin_shapes"][param])
            working_input = state["working_inputs"][param]
            if working_input.untyped_storage().data_ptr() != update.untyped_storage().data_ptr():
                update.copy_(working_input)
            state["restored"][param] = update
        return state["restored"]

    def _compute_batched_ns_updates_with_transform(
            self,
            p_list: List[torch.nn.Parameter],
            ns_inputs: Dict[torch.nn.Parameter, torch.Tensor],
            group: Dict[str, Any],
            no_shard: bool = False,
    ) -> Dict[torch.nn.Parameter, torch.Tensor]:
        """Batched Newton-Schulz update for mixed 2D / Conv3D / 3D parameters.

        Normalizes all inputs to 3D, concatenates along dim 0, runs a single
        NS iteration, then slices results back to original shapes.

        """

        if not p_list:
            return {}

        state: _TransformNSState = {
            "reshape_groups": defaultdict(list),
            "origin_shapes": {},
            "working_inputs": {},
            "transforms": {},
            "transform_updates": [],
            "restored": {},
        }

        for p in p_list:
            state["origin_shapes"][p] = (
                tuple(to_local_if_dtensor(p.data).shape) if no_shard else tuple(p.shape)
            )
            prepared = self._prepare_ns_transform(p, ns_inputs[p].view(state["origin_shapes"][p]))
            state["working_inputs"][p] = prepared[0]
            state["transforms"][p] = prepared[1]
            state["transform_updates"].append([None] * len(prepared[1].tensors))

            for tensor_index, transformed_input in enumerate(prepared[1].tensors):
                state["reshape_groups"][self._shape_to_core_shape(tuple(transformed_input.shape))].append(
                    (transformed_input, len(state["transform_updates"]) - 1, tensor_index)
                )

        for tensor_records in state["reshape_groups"].values():
            reshaped_updates = self._compute_batched_ns_outputs_for_tensors(
                [record[0] for record in tensor_records],
                group["ns_steps"],
                ns_variant=group["ns_variant"],
                ns_coefficients=group["ns_coefficients"],
                ns_epsilon=group["ns_epsilon"],
            )

            # Scale updates.
            for record, reshaped_update in zip(tensor_records, reshaped_updates):
                slice_scale = compute_muon_slice_scale(
                    reshaped_update,
                    group["matched_adamw_rms"],
                    zero_rms_scale_mode=group["zero_rms_scale_mode"],
                )

                if group["apply_lr_in_update"]:
                    slice_scale *= -group["lr"]
                reshaped_update.mul_(slice_scale)
                state["transform_updates"][record[1]][record[2]] = reshaped_update

        for p, reshaped_updates in zip(p_list, state["transform_updates"]):

            if any(update is None for update in reshaped_updates):
                raise RuntimeError("Missing Newton-Schulz update for a transformed input")
            state["transforms"][p].restore(reshaped_updates, state["working_inputs"][p])

        for p in p_list:
            reshaped_update = ns_inputs[p].view(state["origin_shapes"][p])

            if (state["working_inputs"][p].untyped_storage().data_ptr()
                    != reshaped_update.untyped_storage().data_ptr()):
                reshaped_update.copy_(state["working_inputs"][p])
            state["restored"][p] = reshaped_update

        return state["restored"]

    def _fused_broadcast_and_apply(
            self,
            valid_params: List[torch.nn.Parameter],
            my_updates: Dict[torch.nn.Parameter, torch.Tensor],
            param_compute_coord: Dict[torch.nn.Parameter, Tuple[int, ...]],
            group: Dict[str, Any],
            hsdp_assign: HSDPGroupAssignment,
            overlap_work: Optional[Callable[[], None]] = None,
    ) -> None:
        """Fused broadcast and apply for shard-group updates."""
        shard_sizes, local_coords, shard_pgs, total_shard_size = self._get_shard_info(hsdp_assign)
        local_device = to_local_if_dtensor(valid_params[0].data).device
        first_pg = next((pg for pg in shard_pgs if pg is not None), None)
        comm_device = _comm_device_for_group(first_pg, local_device)
        packed = self._pack_shard_updates(valid_params, my_updates, param_compute_coord, local_coords, comm_device)
        if total_shard_size > 1:
            self._batched_relay_broadcast(packed, shard_pgs, shard_sizes, local_coords, overlap_work)
        self._apply_shard_updates(packed, group, hsdp_assign)

    @staticmethod
    def _pack_shard_updates(
            params: List[torch.nn.Parameter],
            my_updates: Dict[torch.nn.Parameter, torch.Tensor],
            param_compute_coord: Dict[torch.nn.Parameter, Tuple[int, ...]],
            local_coords: Tuple[int, ...],
            device: torch.device,
            buffer_cache: Optional[Dict] = None,
    ) -> _PackedShardUpdates:
        """Pack BF16 updates into one aligned buffer per compute owner."""
        coord_groups: Dict[Tuple[int, ...], List[torch.nn.Parameter]] = defaultdict(list)
        for p in params:
            coord_groups[param_compute_coord[p]].append(p)

        alignment_elements = 256  # 512 bytes in BF16
        offsets_by_coord = {}
        sizes = []
        for coord, coord_params in coord_groups.items():
            param_offsets = []
            total_padded_numel = 0
            for p in coord_params:
                actual_numel = p.numel()
                padded_numel = ((actual_numel + alignment_elements - 1) // alignment_elements) * alignment_elements
                param_offsets.append((p, total_padded_numel, actual_numel, padded_numel))
                total_padded_numel += padded_numel

            offsets_by_coord[coord] = param_offsets
            sizes.append(total_padded_numel)

        if buffer_cache is None:
            buffers = (torch.empty(size, dtype=torch.bfloat16, device=device) for size in sizes)
        else:
            total_size = sum(sizes)
            buffer = get_or_alloc_buffer(buffer_cache, device, total_size, torch.bfloat16, device)
            buffers = buffer[:total_size].split(sizes)

        packed: _PackedShardUpdates = {}
        for (coord, param_offsets), pack_buffer in zip(offsets_by_coord.items(), buffers):
            if coord == local_coords:
                for p, offset, actual_numel, padded_numel in param_offsets:
                    update = my_updates[p]
                    pack_buffer[offset:offset + actual_numel].view(update.shape).copy_(update)
                    if padded_numel > actual_numel:
                        pack_buffer[offset + actual_numel:offset + padded_numel].zero_()
            packed[coord] = pack_buffer, [(p, offset, count) for p, offset, count, _ in param_offsets]
        return packed

    def _apply_shard_updates(
            self, packed: _PackedShardUpdates, group: Dict[str, Any], hsdp_assign: HSDPGroupAssignment,
    ) -> None:
        """Apply the local shard of each update after its broadcast completes."""
        all_local_params: List[torch.Tensor] = []
        all_update_shards: List[torch.Tensor] = []
        for pack_buffer, param_offsets in packed.values():
            for p, offset, actual_numel in param_offsets:
                full_update = pack_buffer[offset:offset + actual_numel].view(tuple(p.shape))
                update_to_apply = chunk_update_by_layout(
                    full_update,
                    p,
                    hsdp_assign.layout_spec,
                    self._param_shard_metadata.get(p),
                )

                local_param = to_local_if_dtensor(p.data)
                all_local_params.append(local_param)
                if update_to_apply.device != local_param.device:
                    update_to_apply = update_to_apply.to(local_param.device)
                all_update_shards.append(update_to_apply.view(local_param.shape))

        self._update_local_shards(all_local_params, all_update_shards, group)

    @staticmethod
    def _apply_owner_updates(
            weights, updates, shapes, group, *,
            current_stream_owners: Sequence[int] = (),
            allow_strided_local: bool = False,
    ) -> None:
        """Apply each owner result with its full matrix scale on the destination rank."""
        from hyper_multicore.experimental import apply_muon_update_

        lr = group["lr"]
        decay = 1.0 - lr * group["weight_decay"]
        inline_lr = group["apply_lr_in_update"]
        alpha = 1.0 if inline_lr else -lr
        for index, (weight, update, shape) in enumerate(zip(weights, updates, shapes, strict=True)):
            scale = _muon_scale_for_shape(shape, group["matched_adamw_rms"], group["zero_rms_scale_mode"])
            if inline_lr:
                scale *= -lr
            if index in current_stream_owners and allow_strided_local:
                apply_muon_update_(weight, update, scale, decay, alpha,
                                   update_on_current_stream=True, allow_strided_update=True)
            elif index in current_stream_owners:
                apply_muon_update_(weight, update, scale, decay, alpha, update_on_current_stream=True)
            else:
                apply_muon_update_(weight, update, scale, decay, alpha)

    @staticmethod
    def _update_local_shards(all_local_params, all_update_shards, group) -> None:
        """Apply one decoupled decay and the already scaled updates to the local parameters."""
        lr = group["lr"]
        weight_decay = group["weight_decay"]
        if not all_local_params:
            return

        if weight_decay != 0.0:
            coeff = 1.0 - lr * weight_decay
            # pylint: disable=protected-access
            torch._foreach_mul_(all_local_params, coeff)

        # Slice-wise Muon scaling has already been applied during NS postprocess.
        # pylint: disable=protected-access
        apply_alpha = 1.0 if group["apply_lr_in_update"] else -lr
        torch._foreach_add_(all_local_params, all_update_shards, alpha=apply_alpha)

    def _build_param_shard_metadata(self) -> None:
        """Build shard metadata once during optimizer init."""
        self._distributed_plans = {}
        self._distributed_edp2_cuts = {}
        self._dense_return_plans: Dict[Tuple[torch.nn.Parameter, ...], Optional[DenseShardReturnPlan]] = {}
        self._param_shard_metadata: Dict[torch.nn.Parameter, ParamShardMeta] = {}

        for _, hsdp_groups in self._hsdp_grouping.values():
            for hsdp_group in hsdp_groups:
                if hsdp_group.layout_spec is None or not hsdp_group.layout_spec.shard_axes:
                    continue
                group_param_to_meta = build_param_shard_metadata_for_group(hsdp_group)
                for param, shard_meta in group_param_to_meta.items():
                    self._param_shard_metadata[param] = shard_meta
                _debug_param_shard_metadata(hsdp_group, group_param_to_meta)

    @staticmethod
    def _get_shard_info(
            hsdp_assign: HSDPGroupAssignment,
    ) -> Tuple[Tuple[int, ...], Tuple[int, ...], Tuple[dist.ProcessGroup, ...], int]:
        """Extract shard topology from HSDPGroupAssignment.

        Returns:
            shard_sizes: Size of each shard mesh dimension.
            local_coords: Current rank's coordinate in each shard mesh dim.
            shard_pgs: ProcessGroup for each shard mesh dim.
            total_shard_size: Product of all shard_sizes.
        """
        shard_pgs = hsdp_assign.shard_pgs
        shard_sizes = tuple(
            dist.get_world_size(pg) if pg is not None else 1
            for pg in shard_pgs
        )
        local_coords = tuple(
            dist.get_rank(pg) if pg is not None else 0
            for pg in shard_pgs
        )
        total_shard_size = 1
        for s in shard_sizes:
            total_shard_size *= s

        return shard_sizes, local_coords, shard_pgs, total_shard_size

    @classmethod
    def _batched_relay_broadcast(
            cls,
            packed: _PackedShardUpdates,
            shard_pgs: Tuple[dist.ProcessGroup, ...],
            shard_sizes: Tuple[int, ...],
            local_coords: Tuple[int, ...],
            overlap_work: Optional[Callable[[], None]] = None,
    ) -> None:
        """
        Batched asynchronous multi-dimensional relay broadcast.
        By operating asynchronously within each dimension, we eliminate CPU overhead bubbles
        while strictly preserving the multidimensional relay dependency.
        """
        for dim_idx, pg in enumerate(shard_pgs):
            if pg is None or shard_sizes[dim_idx] <= 1:
                continue

            works = cls._launch_shard_axis_broadcasts(packed, pg, dim_idx, local_coords[dim_idx + 1:])
            try:
                if works and overlap_work is not None:
                    overlap_work()
            finally:
                for work in works:
                    work.wait()

    @staticmethod
    def _launch_shard_axis_broadcasts(
            packed: _PackedShardUpdates,
            pg: dist.ProcessGroup,
            dim_idx: int,
            downstream_coords: Tuple[int, ...],
    ) -> List[dist.Work]:
        """Submit the buffers whose source is present on this relay axis."""
        works = []
        for coord, (tensor, _) in packed.items():
            if coord[dim_idx + 1:] != downstream_coords:
                continue
            src = dist.get_global_rank(pg, coord[dim_idx])
            work = dist.broadcast(tensor, src=src, group=pg, async_op=True)
            if work is not None:
                works.append(work)
        return works
