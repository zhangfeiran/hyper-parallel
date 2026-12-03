# Optimizer 使用指南

[English](optimizer.md) | **简体中文**

HyperParallel 提供 Muon+AdamW 链式优化器和学习率调度器，支持分片优化器与 FSDP/HSDP 集成。

## 核心概念

| 优化器 | 说明 | 适用场景 |
|--------|------|----------|
| AdamW | 标准 AdamW 优化器 | 通用训练 |
| Muon | Momentum-based optimizer | 大模型训练 |
| ChainedOptimizer | Muon+AdamW 链式组合 | 混合参数组训练 |

Muon 优化器针对特定参数组（如 embedding、projection 层）使用 momentum-based 更新策略，其余参数使用 AdamW，实现混合优化。

## 接口概览

| 接口 | 说明 |
|------|------|
| `AdamW` | 标准 AdamW 优化器 |
| `Muon` | Momentum-based 优化器 |
| `ChainedOptimizer` | 链式优化器（Muon+AdamW 组合） |
| `get_hyper_optimizer` | 优化器工厂函数 |

---

## 基础使用

### 1. 使用 get_hyper_optimizer 创建链式优化器

```python
from hyper_parallel.core.optimizer import get_hyper_optimizer

optimizer = get_hyper_optimizer(
    model=model,
    muon_params=muon_param_groups,   # Muon 参数组
    adamw_params=adamw_param_groups,  # AdamW 参数组
    muon_kwargs={"lr": 0.02, "momentum": 0.95},
    adamw_kwargs={"lr": 3e-4, "weight_decay": 0.1},
)
```

`get_hyper_optimizer` 内部创建 Muon 和 AdamW 实例，并用 `ChainedOptimizer` 将它们组合。参数分组：

- `muon_params`：Muon 优化的参数组（通常为大型 projection 参数）
- `adamw_params`：AdamW 优化的参数组（通常为 embedding、bias 等参数）
- 任一参数组为空列表时，对应优化器不创建

### 2. 参数分组示例

```python
# 将模型参数分为 Muon 和 AdamW 两组
muon_params = []
adamw_params = []

for name, param in model.named_parameters():
    if not param.requires_grad:
        continue
    # 大型 projection 层用 Muon
    if any(key in name for key in ["q_proj", "k_proj", "v_proj", "o_proj",
                                    "gate_proj", "up_proj", "down_proj"]):
        muon_params.append(param)
    else:
        # embedding、bias、norm 等用 AdamW
        adamw_params.append(param)

optimizer = get_hyper_optimizer(
    model=model,
    muon_params=muon_params,
    adamw_params=adamw_params,
    muon_kwargs={"lr": 0.02, "momentum": 0.95},
    adamw_kwargs={"lr": 3e-4, "weight_decay": 0.1},
)
```

### 3. 训练循环

```python
for epoch in range(num_epochs):
    for batch in dataloader:
        output = model(batch)
        loss = criterion(output)
        loss.backward()

        # ChainedOptimizer 自动处理两个优化器的 step
        optimizer.step()
        optimizer.zero_grad()
        scheduler.step()
```

---

## 分片优化器（FSDP/HSDP 集成）

与 FSDP/HSDP 配合使用时，优化器状态自动分片：

```python
from hyper_parallel import fully_shard, init_device_mesh
from hyper_parallel.core.optimizer import get_hyper_optimizer

mesh = init_device_mesh("npu", (dp_size,), mesh_dim_names=("dp",))
model = fully_shard(model, mesh=mesh)

# FSDP 分片后，优化器状态也自动分片
optimizer = get_hyper_optimizer(
    model=model,
    muon_params=muon_param_groups,
    adamw_params=adamw_param_groups,
    ...
)
```

---

## gradient scaling factor + clip_grad

```python
from hyper_parallel import fully_shard, init_device_mesh

mesh = init_device_mesh("npu", (dp_size,), mesh_dim_names=("dp",))
model = fully_shard(model, mesh=mesh)

# 设置梯度缩放因子
model.set_gradient_scaling_factor(scale_factor=0.5)

# clip_grad 增强：对齐 clip_grad_norm_ reduction 与各 grad 的 process group
# 确保在混合并行场景下 clip_grad 正确工作
```

---

## 性能建议

1. **Muon 参数选择**：通常将大型 projection 层参数分配给 Muon，embedding/bias/norm 分配给 AdamW
2. **学习率配置**：Muon lr 通常比 AdamW lr 大（如 0.02 vs 3e-4）
3. **warmup**：建议使用 warmup_steps，从 0 线性增加到目标 lr
4. **weight_decay**：AdamW 的 weight_decay 建议设为 0.1
5. **与 FSDP 配合**：FSDP 下优化器状态自动分片，无需额外配置

## Sinkhorn and DeepSeek-V4.1 head-wise Muon

`hyper_parallel.core.optimizer.sinkhorn.Sinkhorn` is an independent
`torch.optim.Optimizer`. It maintains FP32 momentum and balances dense 2D
updates using row/column statistics. It has no weight decay. `steps` must be
positive and odd; `correction` multiplies the configured learning rate.

For distributed parameters, Sinkhorn reduces statistics along the mesh axes
that shard the corresponding matrix dimension. Replicated axes do not
participate in these reductions. Each HSDP replica retains its own momentum;
there is no replica ownership or parameter broadcast. Gradients must already
be reduced, and all shards of a matrix must agree on gradient presence.
Sparse gradients and Partial parameter/gradient layouts are unsupported.

The existing factory accepts optional keyword-only `sinkhorn_params` and
`sinkhorn_kwargs`, alongside the existing Muon and AdamW arguments:

```python
optimizer = get_hyper_optimizer(
    model,
    muon_params=matrix_params,
    adamw_params=scalar_params,
    sinkhorn_params=embedding_params,
    sinkhorn_kwargs={"lr": 2.6e-4},
)
```

The YAML builder `hyper_parallel.components.optim.Sinkhorn` partitions
trainable parameters by identity: embeddings and output heads go to Sinkhorn,
other matrices to Muon, and remaining parameters to AdamW. Normalization
parameters use AdamW regardless of dimensionality. Each optimizer config may
supply `param_patterns` to override routing; conflicting selectors across tied
aliases are rejected. `sinkhorn_config.param_groups` supplies nonoverlapping
pattern-selected overrides, such as a different embedding learning rate.
Frozen parameters and `excluded_param_ids` are excluded. Host sparse tables
must remain excluded and managed by their existing sparse optimizer.

This new builder applies AdamW decay to normalization weights by default;
biases, ordinary scalar/vector parameters and explicitly named scales do not
decay. `no_decay_params` overrides those exclusions. Existing AdamW and Muon
builders retain their original defaults.

DeepSeek-V4.1 supplies its own callback through
`hyper_parallel.models.deepseek_v41.adapter.optim.headwise_muon.build_reshape_fn`.
It takes `attention_head_dim` and `indexer_head_dim` and returns a callable for
Muon's existing `reshape_fn` option. The callback produces shared-storage head
views for attention `q_b_proj`/`kv_proj` and indexer `q_b_proj`/`wk`; other
parameters use the original matrix shape. Widths must match the actual model,
including cropped models. No head-wise options are added to the core Muon API.

See the [text example](../../examples/training_demo/deepseek_v41/train_deepseek_v41_online.yaml)
and [VLM example](../../examples/training_demo/deepseek_v41/train_deepseek_v41_vlm_online.yaml)
for nested callback configuration and Engram parameter groups. The examples
configure optimizer hyperparameters; they do not reproduce the report's full
training schedule. Resume with the same optimizer partition and head layout.

## 可选 Gram Newton-Schulz 后端

通过 `muon_ns_backend` 选择带 Quack 加速的 Gram NS：

```python
optimizer = get_hyper_optimizer(
    model, muon_params, adamw_params,
    muon_ns_backend="gram_quack",
)
```

| `muon_ns_backend` | 执行路径 |
| --- | --- |
| `native`（默认） | 使用原生 Muon NS 或已配置的 `zeropower_fn`。 |
| `gram` | 在 CPU 和 CUDA 上使用上游 Torch 算子。 |
| `gram_quack` | 在 Hopper／Blackwell CUDA 上对符合条件的矩阵使用 Quack，CPU 和其他 CUDA 设备走 `gram` 路径。 |

两个 Gram 选项均依赖 `gram-newton-schulz`，支持 CPU 和 CUDA 输入。
传入 NPU 张量会报设备错误，依赖加载、编译或执行失败也会直接报错。

工厂从实际生效的 Muon 参数组读取配置，包含默认值、`muon_kwargs` 和参数组覆盖值，
自动沿用 `legacy`、`asym5` 或 `custom` 系数及 epsilon，并绑定各组所需的最长迭代序列。
各组步数可以不同，但系数前缀必须一致、epsilon 必须相同；不兼容配置或同时传入
`zeropower_fn` 时会报错。没有 Muon 参数时不会加载可选依赖。自动构造使用默认
restart `(2,)` 并关闭编译。可以通过下方的手动工厂自定义 restart、kernel 选择和编译。

Muon 通过 `zeropower_fn` 接收计算回调，也可以经
`get_hyper_optimizer(..., muon_kwargs={"zeropower_fn": callback, ...})` 传入。
使用 `hyper_parallel.components.functional.make_gram_newton_schulz` 适配
Dao-AILab 的可选 Gram NS 包，安装及完整示例见
[functional 文档](../../hyper_parallel/components/functional/README.md#gram-newton-schulz-for-muon)。

工厂显式绑定系数、正数 epsilon 和 restart 位置；Muon 使用 `ns_variant="custom"`
并传入同一份系数及 epsilon。现有回调只接收 `steps`，不接收参数组的系数和 epsilon，
因此各组必须共用绑定配置，步数可以不同。仅在明确选择该后端时创建回调，其他场景
保留 `zeropower_fn=None`。显式选择后端后的错误直接抛出。

上游使用 FP32 归一化、FP16 迭代，与当前 Muon 通常采用的 BF16 NS 路径存在数值差异。
需要针对实际负载验证更新精度和训练收敛，并将预热后性能与首次编译耗时分开测量。
恢复 checkpoint 前，需要使用相同后端及 NS 配置重建回调。加载优化器参数组不会重新
绑定回调，也不会恢复编译缓存。

### Ascend910_9382 上的 HyperMulticore 后端

对 `Muon` 设置 `compute_backend="hyper_multicore"`，或向 `get_hyper_optimizer` 传入
`muon_kwargs={"compute_backend": "hyper_multicore"}`。默认值为 `"native"`。此路径需要安装
提供 `muon_nesterov_step` 和 `apply_muon_update_` 的 HyperMulticore。
在 `torch_npu 2.7.1.post8` 的 Ascend910_9382 上，它融合 FP32 legacy Nesterov 动量更新，
并为 HY106 已验证的五轮 BF16 asym5 矩阵选择融合的 Newton–Schulz。其余形状沿用原生正交化。
普通的本地矩阵可融合参数写回。启用 packed swap 时，无通信且无自定义回调的批次可在动量更新后开始回传，
与最后一个单元的正交化重叠。自定义 `zeropower_fn` 保留原有的输入与调用方式。
后端选择随优化器构造配置恢复。

### 分片更新通信

对 `Muon` 设置 `overlap_shard_comm=True`，可将下一批的 gather、前一批的更新通信与 Newton–Schulz 计算重叠。
启用 packed 动量交换时，流水线可跨主机动量分区推进。额外设置 `dense_shard_return=True` 后，每批通过一次
all-to-all 将 BF16 更新发给持有对应本地分片的 NPU。此选项要求开启通信重叠，分片组覆盖全部 rank，且该批
所有张量都是等长、非空的连续行分片。其他布局使用已有的回传方式。这两个选项均默认关闭，也可通过
`get_hyper_optimizer` 的 `muon_kwargs` 传入。

设置 `compute_backend="distributed_mega_muon"` 后，HyperMulticore 在同一条流水上预取分片、在 owner 上对完整矩阵执行 NS 并回传本地更新。此设置自动开启通算重叠。分片组中的等长、非空、单轴 NPU 张量可以使用此路径，包括专家分片组。非均匀和多轴布局使用现有路径。packed Swap 可跨分区继续执行同一条流水。所安装的 HMC 需要提供 `experimental.DistributedMegaMuon` 和 `experimental.MuonShardPlan`。

`distributed_owner_policy="balanced"` 按矩阵维度估算每组 NS 调用的成本，允许把整组调用迁移到另一计算 rank。原 NS 分批与顺序保留，每批最大的 BF16 owner 收发负载以原分配为上限。各 rank 使用同一配置。默认 `"size"` 和自定义 NS 或矩阵变换沿用原 owner。
A3 EDP2 的等长专家分片使用内置 Muon 数学时，策略还会在同一 assignment 内将既有 owner 配对。纯 W2 可从每批 5 个扩为 6 个以减少收发，每个 owner 最多接收 3 个 W2。配套 HMC 支持连续分片布局时，owner 将缩放后的 W13/W2 更新按本地分片顺序直接返回。
配套 HMC 支持两 rank 合并收发时，所有 rank 可传入 `distributed_paired_exchange=True`，让连续分片的 dispatch 和 return 共享一次 HCCL 交换。默认关闭。

设置 `distributed_resident_overlap=True` 后，符合 A3 EDP2/FSDP32 packed 布局的稠密 owner 批次会在专家状态等待前执行。适用布局使用等长分片，并有四个实际搬运的专家分区。所有 rank 需使用相同选项。
设置 `distributed_owner_epilogue=True` 后，符合条件的连续分片路径返回未缩放的 BF16 更新，由配套 HMC 写回算子按完整矩阵尺度计算。两项默认关闭。

以下选项也默认关闭。所有 rank 使用相同配置。

| 选项 | 适用范围与行为 |
| --- | --- |
| `distributed_dense_coalesce` | 配合常驻工作交错，在同一 FSDP32 分区内合并两组各 11 张大矩阵。22 个计算 owner 每个接收一张完整矩阵。 |
| `distributed_early_offload` | 配合常驻工作交错，最后一批的独立 BF16 输入就绪后，将专家 FP32 动量的 D2H 加入搬运队列。 |
| `distributed_split_expert_swap` | 配合常驻工作交错且 `swap_times >= 16` 时，按 HSDP assignment 拆分符合条件的 HY106 专家分区。分区变小后，两个 staging arena 的容量降低，搬运字节相同。 |
| `distributed_direct_momentum` | 连续专家分片的 legacy Nesterov 直接把 BF16 结果写入发送缓冲。与合并收发同时使用时，须配套支持直接填写合并发送缓冲的 HMC。 |
| `distributed_expert_drain` | 配合专家拆批和双流搬运，在符合条件的 A3 调度中先提交已有专家回包，再等待倒数第二批 W13 的上传。 |
| `distributed_w13_wave_overlap` | 配合 balanced owner 和目的端 epilogue，将符合条件的 EDP2 W13 批分为两组四专家分别收发。每个原参数更新一次动量，两组分别写入本地参数的对应切片。 |

在已验证的 A3 W13 布局上，若尾批有足够空闲 owner，可把原本顺序执行的两个四专家组分配到不同 rank。优化器仍更新一次动量，并把两组结果写入本地参数互不重叠的切片。
