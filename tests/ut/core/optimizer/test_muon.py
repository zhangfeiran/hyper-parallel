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

"""Unit tests for the Muon optimizer."""

from types import SimpleNamespace
from typing import Tuple, Union
from unittest.mock import MagicMock, call, patch

import pytest
import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from hyper_parallel.components.functional import make_gram_newton_schulz
from hyper_parallel.core.optimizer import muon_shard
from hyper_parallel.core.optimizer.muon import (
    Muon,
    NSInputTransform,
    _NS_ASYM5_COEFFS,
    _NS_LEGACY_COEFFS,
    _balanced_edp2_batch_sizes,
    zeropower_via_newtonschulz5,
)
from hyper_parallel.core.optimizer.muon_shard import (
    build_pad_ns_inputs,
    build_param_shard_metadata_for_group,
    chunk_update_by_layout,
    fused_allgather_dtensor_params,
)
from hyper_parallel.core.optimizer.optimizer import BaseDistributedOptimizer
from hyper_parallel.core.optimizer.sharding_category import (
    CommDomainKey,
    HSDPCommGroup,
    HSDPGroupAssignment,
    ParamLayoutSpec,
    ParamRecord,
)


def _plain_ns_group(**overrides):
    """Group dict covering every key consumed by the batched NS paths."""
    group = {
        "lr": 0.01,
        "matched_adamw_rms": 0.2,
        "ns_steps": 1,
        "ns_variant": "asym5",
        "ns_coefficients": None,
        "ns_epsilon": 1e-10,
        "zero_rms_scale_mode": "zero",
        "apply_lr_in_update": False,
    }
    group.update(overrides)
    return group


def test_build_shard_metadata_updates_existing_record():
    """Refresh shard metadata without invalidating a batch's parameter record."""
    parameter = torch.nn.Parameter(torch.ones(3, 4))
    record = ParamRecord(0, parameter)
    domain = CommDomainKey((1,), (0,), (), (0,))
    layout = ParamLayoutSpec(2, ((0, 0),), ())
    records = [record]
    group = HSDPCommGroup(domain, layout, shard_pgs=(None,), records=records)

    first_meta = build_param_shard_metadata_for_group(group)[parameter]
    latest_meta = build_param_shard_metadata_for_group(group)[parameter]

    assert group.records is records
    assert group.records[0] is record
    assert record.shard_meta is latest_meta
    assert first_meta is not latest_meta
    assert latest_meta.stage_metas[0].split_sizes == (3,)


@pytest.mark.parametrize("strided", [False, True])
def test_owner_epilogue_keeps_peer_stream_protection(strided):
    """Only NS results produced by the local owner may use same-stream lifetime."""
    writeback = MagicMock()
    experimental = SimpleNamespace(apply_muon_update_=writeback)
    weights, updates = (object(), object()), (object(), object())
    group = dict(lr=0.125, weight_decay=0.0, apply_lr_in_update=False,
                 matched_adamw_rms=0.0, zero_rms_scale_mode="use_lr")

    with patch.dict("sys.modules", {"hyper_multicore.experimental": experimental}):
        Muon._apply_owner_updates(
            weights, updates, [(4, 8), (4, 8)], group, current_stream_owners=(1,), allow_strided_local=strided,
        )

    local_options = {"update_on_current_stream": True}
    if strided:
        local_options["allow_strided_update"] = True
    assert writeback.call_args_list == [
        call(weights[0], updates[0], 1.0, 1.0, -0.125),
        call(weights[1], updates[1], 1.0, 1.0, -0.125, **local_options),
    ]


def test_distributed_mega_muon_enables_overlap_and_resets_derived_plans():
    """A single backend selects the owner pipeline and rebuilding drops parameter identity plans."""
    param = torch.nn.Parameter(torch.ones(4, 6))
    optimizer = Muon([param], compute_backend="distributed_mega_muon")
    assert optimizer.overlap_shard_comm
    optimizer._distributed_plans[(param,)] = object()
    optimizer.reset_optimizer_parameters()
    assert not optimizer._distributed_plans


@pytest.mark.parametrize("rank", [0, 1, 2])
def test_dense_return_routes_row_shards_from_empty_single_and_multiple_owners(rank):
    """One collective returns the expected rows and keeps its source detached from NS scratch."""
    params = [torch.nn.Parameter(torch.empty(6, n)) for n in (2, 3, 1)]
    owners = [2, 0, 2]
    coords = dict(zip(params, ((r,) for r in owners)))
    stage = SimpleNamespace(shard_size=3, tensor_dim=0, split_sizes=(2, 2, 2))
    metadata = {p: SimpleNamespace(stage_metas=(stage,)) for p in params}
    plan = muon_shard.DenseShardReturnPlan.from_batch(params, coords, metadata, 3, rank)
    values = [torch.arange(p.numel(), dtype=torch.bfloat16).reshape(p.shape) + i * 32
              for i, p in enumerate(params)]
    updates = {p: v.clone() for p, v, r in zip(params, values, owners) if r == rank}
    expected = [v.chunk(3)[rank].reshape(-1) for v in values]

    def exchange(received, send, output_sizes, input_sizes, group, async_op):
        assert group is process_group and async_op
        assert output_sizes == [6, 256, 6]
        assert input_sizes == [output_sizes[rank]] * 3
        if updates:
            parts = [u.reshape(3, -1) for u in updates.values()]
            assert torch.equal(send, torch.cat(parts, dim=1).reshape(-1))
            for update in updates.values():
                update.zero_()
            assert torch.count_nonzero(send)
        else:
            assert torch.count_nonzero(send) == 0
        by_owner = received.split(output_sizes)
        by_owner[0].copy_(expected[1])
        by_owner[2].copy_(torch.cat((expected[0], expected[2])))
        return work

    process_group, work = object(), object()
    with patch.object(muon_shard.dist, "all_to_all_single", side_effect=exchange) as collective:
        returned, handle = plan.launch(params, updates, process_group, torch.device("cpu"), {})
    assert handle is work and collective.call_count == 1
    assert all(torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(returned.local_updates(), expected))


@pytest.mark.parametrize("dim,sizes,columns", [
    (1, (2, 2, 2), 6), (0, (3, 2, 1), 6), (0, (0, 0, 0), 6), (0, (2, 2, 2), 0),
])
def test_dense_return_keeps_broadcast_for_other_layouts(dim, sizes, columns):
    """Preserve the established relay for column, uneven, and empty shards."""
    p = torch.nn.Parameter(torch.empty(6, columns))
    stage = SimpleNamespace(shard_size=3, tensor_dim=dim, split_sizes=sizes)
    assert muon_shard.DenseShardReturnPlan.from_batch(
        [p], {p: (0,)}, {p: SimpleNamespace(stage_metas=(stage,))}, 3, 0,
    ) is None


def test_compute_batched_ns_updates_accepts_plain_parameter_without_sharding():
    """The no-shard path should support ordinary torch parameters."""
    optimizer = Muon.__new__(Muon)
    optimizer.reshape_fn = None
    optimizer.ns_transform_fn = None
    optimizer.zeropower_fn = None
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    ns_inputs = {parameter: torch.ones(2, 2)}
    group = _plain_ns_group()

    updates = optimizer._compute_batched_ns_updates(  # pylint: disable=protected-access
        [parameter], ns_inputs, group, no_shard=True)

    assert updates[parameter].shape == parameter.shape


def test_compute_batched_ns_updates_with_transform_accepts_plain_parameter():
    """The ns_transform_fn routing path should also support plain parameters."""
    optimizer = Muon.__new__(Muon)
    optimizer.reshape_fn = None
    optimizer.ns_transform_fn = lambda param_fqn, ns_input: None
    optimizer.zeropower_fn = None
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    ns_inputs = {parameter: torch.ones(2, 2)}
    group = _plain_ns_group()

    updates = optimizer._compute_batched_ns_updates(  # pylint: disable=protected-access
        [parameter], ns_inputs, group, no_shard=True)

    assert updates[parameter].shape == parameter.shape


@pytest.mark.parametrize("input_mode", ["plain", "reshape", "transform"])
def test_muon_gram_callback_restores_updates(input_mode: str) -> None:
    """Feature: Gram NS callback integration.

    Description: Run plain, reshape and reversible transform preparation routes.
    Expectation: The two-argument callback restores updates to the original shape.
    """
    calls = []

    def backend(inputs: torch.Tensor) -> torch.Tensor:
        """Record the prepared shape and return deterministic updates."""
        calls.append(tuple(inputs.shape))
        return inputs.clone().mul_(2)

    implementation = MagicMock(return_value=backend)
    with patch(
        "hyper_parallel.components.functional.gram_newton_schulz._load_gram_newton_schulz",
        return_value=implementation,
    ):
        callback = make_gram_newton_schulz([(1, 0, 0)] * 3, use_kernels=False)

    optimizer = Muon.__new__(Muon)
    optimizer.zeropower_fn = callback
    optimizer.reshape_fn = None
    optimizer.ns_transform_fn = None
    parameter = torch.nn.Parameter(torch.ones(8, 8))
    parameter.model_name = "weight"
    original = torch.arange(64, dtype=torch.float32).view(8, 8)

    if input_mode == "reshape":
        optimizer.reshape_fn = lambda name, tensor: [tensor.view(4, 2, 8)]
    elif input_mode == "transform":
        def transform(name: str, tensor: torch.Tensor) -> NSInputTransform:
            """Split a matrix into slices with a matching restoration callback."""
            assert name == parameter.model_name, f"expected={parameter.model_name}, got={name}"
            def restore(updates: list[torch.Tensor], output: torch.Tensor) -> None:
                """Join transformed slice updates in their original order."""
                output.copy_(torch.cat(updates, dim=0))

            return NSInputTransform(tensors=[tensor[:4], tensor[4:]], restore=restore)

        optimizer.ns_transform_fn = transform

    updates = optimizer._compute_batched_ns_updates(  # pylint: disable=protected-access
        [parameter], {parameter: original.clone()},
        _plain_ns_group(ns_steps=3, matched_adamw_rms=0, zero_rms_scale_mode="use_lr"), no_shard=True,
    )
    torch.testing.assert_close(updates[parameter], original * 2)
    expected_shapes = {"plain": (8, 8), "reshape": (4, 2, 8), "transform": (2, 4, 8)}
    assert calls == [expected_shapes[input_mode]], f"expected={expected_shapes[input_mode]}, got={calls}"
    assert len(implementation.call_args.kwargs["ns_coefficients"]) == 3, (
        f"expected=3 coefficient groups, got={implementation.call_args.kwargs['ns_coefficients']}"
    )


@pytest.mark.parametrize("variant,steps", [("legacy", 1), ("legacy", 6), ("asym5", 1), ("asym5", 5), ("asym5", 6)])
def test_native_ns_coefficient_resolution_preserves_updates(variant: str, steps: int) -> None:
    """Feature: Native NS coefficient resolution.

    Description: Compare legacy/asym5 schedules against explicit custom schedules.
    Expectation: Updates remain bitwise equal, including asym5 step truncation.
    """
    coefficients = (_NS_LEGACY_COEFFS,) * steps if variant == "legacy" else _NS_ASYM5_COEFFS[:steps]
    inputs = torch.randn(2, 4, 8, generator=torch.Generator().manual_seed(17))
    expected = zeropower_via_newtonschulz5(
        inputs, steps=len(coefficients), ns_variant="custom", ns_coefficients=coefficients,
    )
    actual = zeropower_via_newtonschulz5(inputs, steps=steps, ns_variant=variant)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_muon_rejects_invalid_ns_variant():
    """ns_variant outside legacy/asym5/custom must raise."""
    with pytest.raises(ValueError, match="ns_variant"):
        Muon([torch.nn.Parameter(torch.ones(2, 2))], ns_variant="unknown")


def test_muon_rejects_ns_coefficients_without_custom_variant():
    """ns_coefficients is only valid together with ns_variant='custom'."""
    with pytest.raises(ValueError, match="ns_coefficients"):
        Muon(
            [torch.nn.Parameter(torch.ones(2, 2))],
            ns_variant="asym5",
            ns_coefficients=[(3.4445, -4.7750, 2.0315)],
        )


def test_muon_rejects_missing_or_short_ns_coefficients():
    """Custom NS requires at least ns_steps coefficient groups."""
    with pytest.raises(ValueError, match="ns_coefficients"):
        Muon([torch.nn.Parameter(torch.ones(2, 2))], ns_variant="custom")
    with pytest.raises(ValueError, match="exceeds"):
        Muon(
            [torch.nn.Parameter(torch.ones(2, 2))],
            ns_variant="custom",
            ns_steps=2,
            ns_coefficients=[(3.4445, -4.7750, 2.0315)],
        )


def test_muon_rejects_malformed_ns_coefficients():
    """Each custom coefficient group must hold three finite values."""
    with pytest.raises(ValueError, match="exactly three"):
        Muon(
            [torch.nn.Parameter(torch.ones(2, 2))],
            ns_variant="custom",
            ns_steps=1,
            ns_coefficients=[(3.4445, -4.7750)],
        )
    with pytest.raises(ValueError, match="finite"):
        Muon(
            [torch.nn.Parameter(torch.ones(2, 2))],
            ns_variant="custom",
            ns_steps=1,
            ns_coefficients=[(3.4445, float("inf"), 2.0315)],
        )


def test_muon_rejects_invalid_ns_epsilon_and_zero_rms_scale_mode():
    """ns_epsilon must be finite non-negative; zero_rms_scale_mode must be known."""
    with pytest.raises(ValueError, match="ns_epsilon"):
        Muon([torch.nn.Parameter(torch.ones(2, 2))], ns_epsilon=-1e-10)
    with pytest.raises(ValueError, match="zero_rms_scale_mode"):
        Muon([torch.nn.Parameter(torch.ones(2, 2))], zero_rms_scale_mode="keep")


def test_async_hierarchical_broadcast_waits_between_mesh_dimensions():
    """A relay dimension must wait before forwarding the shared buffer."""
    first_work = MagicMock()
    final_work = MagicMock()
    process_groups = (MagicMock(), MagicMock())

    with patch(
            "hyper_parallel.core.optimizer.optimizer.dist.get_global_rank",
            side_effect=[0, 1],
    ), patch(
            "hyper_parallel.core.optimizer.optimizer.dist.broadcast",
            side_effect=[first_work, final_work],
    ) as broadcast:
        handles = BaseDistributedOptimizer._hierarchical_broadcast_buffer_async(  # pylint: disable=protected-access
            torch.ones(4),
            src_coord=(0, 0),
            replicate_pgs=process_groups,
            local_coord=(0, 0),
        )

    assert broadcast.call_count == 2
    first_work.wait.assert_called_once_with()
    final_work.wait.assert_not_called()
    assert handles == [final_work]


def test_muon_overlap_spreads_local_batches_by_default() -> None:
    """Split five local batches across one shard batch's gather and broadcast windows."""
    local_params = [torch.nn.Parameter(torch.ones(2, cols)) for cols in range(2, 7)]
    for param in local_params:
        param.grad = torch.ones_like(param)
    shard_param = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = Muon([shard_param, *local_params], overlap_shard_comm=True)
    shard_group = MagicMock()
    assignment = MagicMock(owned_params=[shard_param], shard_pgs=(shard_group,), is_shard=True,
                           is_replicated=False)
    optimizer._hsdp_assignment_batches = {  # pylint: disable=protected-access
        0: {"batch_groups": [{"sub_batches": [assignment]}], "no_comm": local_params},
    }
    calls = MagicMock()

    def run_shard_collectives(*_args, overlap_work, **_kwargs):
        """Run the callback once during gather and once during broadcast."""
        calls.gather()
        overlap_work()
        calls.broadcast()
        overlap_work()
        calls.apply()

    with patch("hyper_parallel.core.optimizer.muon.dist.get_world_size", return_value=2), \
            patch.object(optimizer, "_shard_pipeline_key", return_value=(torch.device("cpu"), (shard_group,), ())), \
            patch.object(optimizer, "_process_shard_params", side_effect=run_shard_collectives), \
            patch.object(optimizer, "_process_unshard_params", side_effect=lambda *_: calls.local()):
        optimizer.step()

    expected = [call.gather(), call.local(), call.local(), call.broadcast(),
                call.local(), call.local(), call.local(), call.apply()]
    assert calls.mock_calls == expected, f"expected {expected}, got {calls.mock_calls}"


@pytest.mark.parametrize("local_error", [False, True])
def test_muon_async_gather_waits_after_local_work(local_error: bool) -> None:
    """Feature: Run independent Muon work during an asynchronous gather.

    Description: Mock a gather whose output only becomes readable when its work is waited on.
    Expectation: Local work runs before the wait, including when local work raises.
    """
    calls = MagicMock()
    if local_error:
        calls.local_work.side_effect = RuntimeError("local work failed")
    group = MagicMock()
    layout = ParamLayoutSpec(tensor_ndim=2, shard_axes=((0, 0),), replicate_mesh_dims=())
    local = torch.arange(1, 3, dtype=torch.bfloat16).view(1, 2)

    def gather(output, packed, *, group, async_op):
        """Expose gathered data only when the caller waits for the handle."""
        calls.launch(group, async_op)
        calls.wait.side_effect = lambda: output.copy_(packed.repeat(2))
        return calls

    with patch("hyper_parallel.core.optimizer.muon_shard.dist") as dist:
        dist.get_world_size.return_value = 2
        dist.all_gather_into_tensor.side_effect = gather
        if local_error:
            with pytest.raises(RuntimeError, match="local work failed"):
                fused_allgather_dtensor_params([local], [group], layout, while_gathering=calls.local_work)
        else:
            result, = fused_allgather_dtensor_params([local], [group], layout, while_gathering=calls.local_work)
            torch.testing.assert_close(result, local.repeat(2, 1), rtol=0, atol=0)

    expected = [call.launch(group, True), call.local_work(), call.wait()]
    assert calls.mock_calls == expected, f"expected {expected}, got {calls.mock_calls}"


@pytest.mark.parametrize("async_gather", [False, True])
def test_muon_gather_stages_cpu_offload_on_group_device(async_gather: bool) -> None:
    """Feature: Stage CPU-offloaded Muon gathers on the collective device.

    Description: Simulate a collective device distinct from the CPU tensor device.
    Expectation: The gather uses the collective device and returns the full input on CPU.
    """
    layout = ParamLayoutSpec(tensor_ndim=2, shard_axes=((0, 0),), replicate_mesh_dims=())
    group = MagicMock()
    work = MagicMock()
    callback = MagicMock() if async_gather else None
    comm_device = torch.device("meta")

    with FakeTensorMode(), patch.object(muon_shard, "_comm_device_for_group", return_value=comm_device), \
            patch.object(muon_shard, "dist") as dist:
        local = torch.empty((1, 2), dtype=torch.bfloat16, device="cpu")
        dist.get_world_size.return_value = 2
        dist.all_gather_into_tensor.return_value = work

        result, = fused_allgather_dtensor_params([local], [group], layout, while_gathering=callback)

    devices = tuple(tensor.device for tensor in dist.all_gather_into_tensor.call_args.args)
    assert devices == (comm_device, comm_device), f"Expected buffers on {comm_device}, got {devices}"
    assert result.device == local.device, f"Expected NS input on {local.device}, got {result.device}"
    assert result.shape == (2, 2), f"Expected gathered shape (2, 2), got {result.shape}"
    assert work.wait.call_count == int(async_gather), f"Expected {int(async_gather)} waits, got {work.wait.call_count}"


def test_muon_pad_ns_inputs_uses_fallback_only_without_real_inputs() -> None:
    """Feature: Match the communication dtype when a rank has no valid gradient.

    Description: Construct padding for float32 parameters with and without a real NS input.
    Expectation: An explicit fallback controls empty input batches; real inputs take precedence.
    """
    first = torch.nn.Parameter(torch.ones(2, 2))
    second = torch.nn.Parameter(torch.ones(2, 2))
    inputs = build_pad_ns_inputs([first], {}, fallback_dtype=torch.bfloat16)
    torch.testing.assert_close(inputs[0], torch.zeros((2, 2), dtype=torch.bfloat16))

    reference = torch.ones((2, 2), dtype=torch.float64)
    inputs = build_pad_ns_inputs([first, second], {first: reference}, fallback_dtype=torch.bfloat16)
    torch.testing.assert_close(inputs[1], torch.zeros_like(reference))


@pytest.mark.parametrize("param_dtype", [torch.float32, torch.float16, torch.bfloat16])
def test_muon_serial_gather_matches_bf16_payload_without_gradients(param_dtype: torch.dtype) -> None:
    """Feature: Stable Muon communication payloads for ranks without gradients.

    Description: Pack serial shard gathers with and without a real BF16 NS input.
    Expectation: Both payloads have the same dtype and padding, independent of parameter dtype.
    """
    parameter = torch.nn.Parameter(torch.ones(2, 2, dtype=param_dtype))
    optimizer = Muon([parameter])
    process_group = MagicMock()
    records = [ParamRecord(0, parameter)]
    assignment = HSDPGroupAssignment(
        owned_records=records,
        all_records=records,
        owner_by_index={0: ()},
        replicate_group_ranks=(),
        replicate_sizes=(),
        shard_pgs=(process_group,),
        layout_spec=ParamLayoutSpec(2, ((0, 0),), ()),
        is_shard=True,
    )
    payloads = []

    def gather(output: torch.Tensor, packed: torch.Tensor, *, group: object) -> None:
        """Record the real packed payload and simulate two identical shards."""
        assert group is process_group, f"Expected group {process_group}, got {group}"
        payloads.append(packed.clone())
        output.copy_(packed.repeat(2))

    with patch("hyper_parallel.core.optimizer.muon.dist") as muon_dist, \
            patch.object(muon_shard, "dist") as shard_dist, \
            patch.object(optimizer, "_compute_shard_updates", return_value={}):
        muon_dist.get_world_size.return_value = shard_dist.get_world_size.return_value = 2
        muon_dist.get_rank.return_value = 0
        shard_dist.all_gather_into_tensor.side_effect = gather
        for ns_inputs in ({parameter: torch.ones(2, 2, dtype=torch.bfloat16)}, {}):
            optimizer._gather_and_compute_shard_updates(
                [parameter], ns_inputs, assignment, {0: (0,)}, optimizer.param_groups[0], {},
            )

    assert len(payloads) == 2, f"Expected two collective payloads, got {len(payloads)}"
    assert payloads[0].dtype == torch.bfloat16, f"Expected BF16 NS payload, got {payloads[0].dtype}"
    torch.testing.assert_close(payloads[1], torch.zeros_like(payloads[0]), rtol=0, atol=0)


def test_muon_gather_reuses_owner_slot_with_column_shards() -> None:
    """Feature: Reusable pipeline storage for owner NS inputs.

    Description: Gather column shards with padding and unpack only the owner's matrix into reusable storage.
    Expectation: Reused storage contains the next gather and never aliases the raw gather buffer.
    """
    layout = ParamLayoutSpec(tensor_ndim=2, shard_axes=((0, 1),), replicate_mesh_dims=())
    group = MagicMock()
    local = torch.arange(6, dtype=torch.bfloat16).view(3, 2)
    gather_buffers, owner_buffers = {}, {}

    def gather(output, packed, *, group):  # pylint: disable=unused-argument
        """Return a copy of the local shard for each rank."""
        output.copy_(packed.repeat(2))

    with patch("hyper_parallel.core.optimizer.muon_shard.dist") as dist:
        dist.get_world_size.return_value = 2
        dist.all_gather_into_tensor.side_effect = gather
        first, skipped = fused_allgather_dtensor_params(
            [local, local], [group], layout,
            buffer_cache=gather_buffers, keep_indices={0}, owner_buffer_cache=owner_buffers,
        )
        torch.testing.assert_close(first, local.repeat(1, 2), rtol=0, atol=0)
        assert skipped is None, f"Unowned input should be empty, got {skipped}"
        second, = fused_allgather_dtensor_params(
            [local + 1], [group], layout,
            buffer_cache=gather_buffers, keep_indices={0}, owner_buffer_cache=owner_buffers,
        )

    torch.testing.assert_close(second, (local + 1).repeat(1, 2), rtol=0, atol=0)
    assert first.data_ptr() == second.data_ptr(), f"Owner buffer was replaced: {first.data_ptr()}, {second.data_ptr()}"
    assert all(tmp.data_ptr() != second.data_ptr() for tmp in gather_buffers.values()), (
        f"Owner buffer {second.data_ptr()} aliases a raw gather buffer"
    )


@pytest.mark.parametrize("mode", ["legacy", "vanilla"])
@pytest.mark.parametrize("nesterov", [False, True])
@pytest.mark.parametrize("momentum", [0.0, 0.95, (0.7, 0.9)])
def test_muon_momentum_matches_multistep_scalar_reference(
        mode: str, nesterov: bool, momentum: Union[float, Tuple[float, float]],
) -> None:
    """Feature: Selectable Muon momentum formulas.

    Description: Compare both modes and Nesterov settings with multistep scalar recurrences.
    Expectation: BF16 updates and persistent momentum buffers match the reference.
    """
    parameter = torch.nn.Parameter(torch.zeros(2, 2, dtype=torch.float64))
    optimizer = Muon([parameter], momentum=momentum, momentum_mode=mode, nesterov=nesterov)
    update_beta, buffer_beta = momentum if isinstance(momentum, tuple) else (momentum, momentum)
    reference_buffer = [0.0] * 4
    gradients = [[1.0, -2.0, 0.5, 3.0], [-0.5, 1.0, -4.0, 0.25], [2.0, 0.0, 1.0, -1.0]]

    for gradient in gradients:
        parameter.grad = torch.tensor(gradient, dtype=torch.float64).view(2, 2)
        expected_update = []
        next_buffer = []
        for grad, old_buffer in zip(gradient, reference_buffer):
            if mode == "legacy":
                candidate = grad + update_beta * old_buffer
                update = grad + update_beta * candidate if nesterov else candidate
                buffer = grad + buffer_beta * old_buffer
            else:
                candidate = (1 - update_beta) * grad + update_beta * old_buffer
                update = (1 - update_beta) * grad + update_beta * candidate if nesterov else candidate
                buffer = (1 - buffer_beta) * grad + buffer_beta * old_buffer
            expected_update.append(update)
            next_buffer.append(buffer)

        actual = optimizer._update_muon_momentum(  # pylint: disable=protected-access
            optimizer.param_groups[0], [parameter])
        expected = torch.tensor(expected_update, dtype=torch.float64).view(2, 2).to(torch.bfloat16)
        torch.testing.assert_close(actual[parameter], expected, rtol=0, atol=0)
        torch.testing.assert_close(
            optimizer.state[parameter]["momentum_buffer"],
            torch.tensor(next_buffer, dtype=torch.float64).view(2, 2), rtol=1e-14, atol=1e-14,
        )
        reference_buffer = next_buffer


def test_muon_default_step_matches_explicit_legacy() -> None:
    """Feature: Backward-compatible Muon momentum defaults.

    Description: Run the default and explicit legacy optimizers with identical gradients.
    Expectation: Parameter trajectories remain identical across multiple steps.
    """
    first = torch.nn.Parameter(torch.eye(2))
    second = torch.nn.Parameter(torch.eye(2))
    default = Muon([first])
    legacy = Muon([second], momentum_mode="legacy")

    for step in range(3):
        gradient = torch.tensor([[1.0 + step, -0.5], [0.25, 2.0 - step]])
        first.grad = gradient.clone()
        second.grad = gradient.clone()
        default.step()
        legacy.step()
        torch.testing.assert_close(first, second, rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["unknown", None, 1])
def test_muon_rejects_invalid_momentum_mode(mode: object) -> None:
    """Feature: Muon momentum configuration validation.

    Description: Construct Muon with unsupported momentum mode values.
    Expectation: Invalid modes raise a descriptive ValueError.
    """
    with pytest.raises(ValueError, match="momentum_mode"):
        Muon([torch.nn.Parameter(torch.ones(2, 2))], momentum_mode=mode)


def test_muon_rejects_invalid_stored_momentum_mode() -> None:
    """Feature: Muon momentum runtime validation.

    Description: Attempt a step after the stored momentum mode has become invalid.
    Expectation: The optimizer rejects the invalid mode instead of updating the parameter.
    """
    parameter = torch.nn.Parameter(torch.ones(2, 2))
    optimizer = Muon([parameter])
    optimizer._update_muon_momentum_mode = "unknown"  # pylint: disable=protected-access
    parameter.grad = torch.ones_like(parameter)

    with pytest.raises(ValueError, match="momentum_mode"):
        optimizer.step()
    torch.testing.assert_close(parameter, torch.ones_like(parameter), rtol=0, atol=0)


def test_balance_shard_compute_owners_preserves_each_ns_batch():
    """Move whole groups of equal core shape and keep the original peak payload."""
    shapes = [(32, 96), (32, 96), (48, 48), (16, 32), (32, 96)]
    owners = [0, 0, 0, 1, 2]
    balanced = muon_shard.balance_shard_compute_owners(shapes, shapes, owners, 4)

    assert balanced[0] == balanced[1]
    assert balanced[2] != balanced[0]
    assert balanced[4] != balanced[0]
    assert max(sum(rows * cols for (rows, cols), dest in zip(shapes, balanced) if dest == rank)
               for rank in range(4)) <= 2 * 32 * 96 + 48 * 48
    assert balanced == muon_shard.balance_shard_compute_owners(shapes, shapes, owners, 4)


@pytest.mark.parametrize(("w13", "w2", "sizes", "expected"), [
    (0, 12, (5, 5, 2), (6, 6)),
    (0, 6, (5, 1), (6,)),
    (4, 4, (2, 3, 3), (2, 2, 4)),
    (2, 4, (1, 5), (1, 5)),
    (0, 10, (5, 5), (5, 5)),
    (0, 9, (5, 4), (5, 4)),
    (0, 16, (5, 5, 5, 1), (6, 6, 4)),
])
def test_edp2_batches_pair_the_existing_owners_within_the_byte_limit(w13, w2, sizes, expected):
    """Exercise full, mixed, partial and capped assignments without moving a parameter."""
    shapes = ((8, 2816, 4096),) * w13 + ((8, 4096, 1408),) * w2
    owners = tuple(index % 2 for index in range(len(shapes)))
    assert _balanced_edp2_batch_sizes(shapes, owners, sizes) == expected
    assert _balanced_edp2_batch_sizes(shapes, (0,) * len(shapes), sizes) == sizes


@pytest.mark.parametrize("apply_lr", [False, True])
def test_contiguous_owner_outputs_match_restored_updates(apply_lr):
    """Check shape grouping, per-matrix scaling and fresh owner output storage."""
    params = [torch.nn.Parameter(torch.zeros(2, m, 4)) for m in (3, 5, 3)]
    optimizer = Muon(params)
    inputs = {p: torch.arange(p.numel(), dtype=torch.bfloat16).view(p.shape) + k for k, p in enumerate(params)}
    group = _plain_ns_group(apply_lr_in_update=apply_lr)
    reference = optimizer._compute_shard_updates({p: t.clone() for p, t in inputs.items()}, group, 2)
    direct = optimizer._compute_shard_updates(inputs, group, 2, return_owner_outputs=True)
    for p in params:
        assert torch.equal(direct[p], reference[p])
        assert direct[p].untyped_storage().data_ptr() != inputs[p].untyped_storage().data_ptr()


def test_muon_distributed_owner_policy_requires_the_distributed_backend():
    """Accept the balanced policy only when owner-directed exchange is enabled."""
    param = torch.nn.Parameter(torch.ones(4, 4))
    with pytest.raises(ValueError, match="requires distributed_mega_muon"):
        Muon([param], distributed_owner_policy="balanced")
    with pytest.raises(ValueError, match="must be"):
        Muon([param], compute_backend="distributed_mega_muon", distributed_owner_policy="unknown")
    optimizer = Muon([param], compute_backend="distributed_mega_muon", distributed_owner_policy="balanced")
    assert optimizer.distributed_owner_policy == "balanced"


def test_hmc_selection_preserves_cpu_updates():
    """An opt-in HMC backend uses ordinary Muon for unsupported device types."""
    first = torch.nn.Parameter(torch.arange(24, dtype=torch.float32).reshape(4, 6))
    second = torch.nn.Parameter(first.detach().clone())
    expected = Muon([first])
    selected = Muon([second], compute_backend="hyper_multicore")
    for sign in (1.0, -1.0, 1.0):
        first.grad = torch.linspace(-1, 1, 24).reshape_as(first) * sign
        second.grad = first.grad.clone()
        expected.step()
        selected.step()
        torch.testing.assert_close(first, second, rtol=0, atol=0)
        torch.testing.assert_close(expected.state[first]["momentum_buffer"], selected.state[second]["momentum_buffer"],
                                   rtol=0, atol=0)
    with pytest.raises(ValueError, match="compute backend"):
        Muon([first], compute_backend="unknown")


def test_muon_paired_exchange_requires_the_distributed_backend():
    """An explicit paired exchange option needs the distributed executor."""
    param = torch.nn.Parameter(torch.ones(2, 3))
    with pytest.raises(ValueError, match="requires distributed_mega_muon"):
        Muon([param], distributed_paired_exchange=True)
    with pytest.raises(TypeError, match="must be a bool"):
        Muon([param], compute_backend="distributed_mega_muon", distributed_paired_exchange=1)
    optimizer = Muon([param], compute_backend="distributed_mega_muon", distributed_paired_exchange=True)
    assert optimizer.distributed_paired_exchange
