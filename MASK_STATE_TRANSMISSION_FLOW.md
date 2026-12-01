# 基于 State Mask 的低带宽动作保持方案

## 1. 目标

当前 Catching 策略接收完整状态 `state`，输出机器人动作：

```text
state ──> 已训练好的 Catching Policy ──> action
```

希望增加一个 Mask 模型。Mask 模型同样接收完整 `state`，选择其中少量重要维度；接收端将未传输的维度补零，再交给原策略，使新动作尽量接近完整状态下的动作：

```text
发送端：state ──> MaskNet ──> mask ──> 仅发送被选中的 state 值及其索引
接收端：稀疏数据 ──> 恢复 masked_state ──> 冻结的 Catching Policy ──> masked_action
```

训练目标同时包含两部分：

1. `masked_action` 与原始 `action` 尽量相同；
2. mask 中保留的 state 维度尽量少。

这可以看成一个“带通信成本约束的策略蒸馏”问题。原 Catching Policy 是 teacher，MaskNet 是唯一需要训练的模型。

> 重要：仅计算 `state * mask` 并不会自动减少传输量。实际通信时必须只发送被保留的数值及其索引，或者使用双方约定的固定 mask。若发送完整 mask 和完整 masked state，通信量可能反而增加。

## 2. 当前工程中的数据流

根据现有代码，Catching 的输入并不是环境中包含 arm joint position 的完整 36 维 observation，而是 `obs2tensor()` 拼接出的 30 维 state：

| 下标 | 状态内容 | 维数 |
|---|---|---:|
| `0:2` | base `v_lin_2d` | 2 |
| `2:5` | arm `ee_pos3d` | 3 |
| `5:9` | arm `ee_quat` | 4 |
| `9:12` | arm `ee_v_lin_3d` | 3 |
| `12:15` | object `pos3d` | 3 |
| `15:18` | object `v_lin_3d` | 3 |
| `18:30` | hand joint state | 12 |

相关代码：

- `gym_dcmm/algs/ppo_dcmm/ppo_dcmm_catch_two_stage.py::obs2tensor`
- `gym_dcmm/algs/ppo_dcmm/ppo_dcmm_catch_two_stage.py::model_act`
- `gym_dcmm/algs/ppo_dcmm/models_catch.py::ActorCritic`

当前推理流程为：

```text
raw state (30)
  ├─ 前 18 维 ──> running_mean_std_track
  └─ 后 12 维 ──> running_mean_std_hand
             ↓
normalized state x (30)
  ├─ x[:, 0:18] ──> actor_mlp_t ──> mu_t (6)
  └─ x[:, 2:30] ──> actor_mlp_c ──> mu_c (12)
             ↓
       concat(mu_t, mu_c)
             ↓
         action mu (18)
```

因此第一版建议直接对归一化后的 30 维向量 `x` 学习 mask。这样 MaskNet 与策略看到的是同一数值尺度，也避免不同物理量量纲差异影响选择。

## 3. 推荐的整体训练流程

### 阶段 A：准备并冻结 teacher 策略

1. 加载已经训练好的 Catching checkpoint。
2. 加载对应的 `running_mean_std_track` 和 `running_mean_std_hand`。
3. 将 Catching Policy 和两个 RunningMeanStd 切换到 `eval()`。
4. 将它们的参数全部设为 `requires_grad=False`。
5. Mask 训练期间不要更新 teacher 的权重和归一化统计量。

冻结 teacher 很关键。否则策略可能主动适应被大量删除的输入，虽然 action loss 会下降，但无法保证新输出仍与原策略一致。

### 阶段 B：收集 state 数据集

优先使用已训练 teacher 在环境中 rollout 得到的状态，而不是完全随机采样：

```text
teacher 与环境交互
    ↓
保存每一步 raw state、normalized state、episode/stage 信息
    ↓
形成 mask 训练数据集
```

建议数据覆盖：

- 小球飞行的不同位置、速度和方向；
- tracking 与 grasping/catching 的过渡时刻；
- 成功、失败和接近失败的轨迹；
- 不同物体随机化、观测噪声及 action delay；
- episode 开始、接触发生和接住后稳定阶段。

训练时可以实时 rollout，也可以先保存离线数据。第一版推荐离线数据，因为 teacher 输出固定，调试和复现实验更简单。

### 阶段 C：MaskNet 前向

MaskNet 输入归一化状态 `x ∈ R^30`，输出每一维的保留概率或 logit：

```text
logits = MaskNet(x)                 # [batch, 30]
soft_mask = sigmoid(logits / T)     # [batch, 30]
hard_mask = (soft_mask > threshold) # [batch, 30]
masked_x = x * mask
```

建议初始结构：

```text
Linear(30, 128) -> ELU
Linear(128, 64) -> ELU
Linear(64, 30)
```

MaskNet 输出应当是近似二值 mask，而不是长期停留在任意连续缩放值。连续 mask 只能表示“衰减特征”，不能直接对应“该维是否需要传输”。

训练时可采用 Straight-Through Estimator（STE）：前向使用 0/1 hard mask，反向使用 sigmoid 的梯度。

```python
soft_mask = torch.sigmoid(logits / temperature)
hard_mask = (soft_mask >= threshold).float()
mask = hard_mask.detach() - soft_mask.detach() + soft_mask
masked_x = x * mask
```

温度 `temperature` 可从 `1.0` 逐渐降低到 `0.1`，使后期 mask 更接近二值。

### 阶段 D：计算 teacher action 与 masked action

对同一个 batch 计算两次冻结策略输出：

```text
a_teacher = Policy(x)
a_masked  = Policy(x * mask)
```

这里应比较确定性动作均值 `mu`，不要比较从 Normal 分布随机采样得到的 action，否则采样噪声会污染监督信号。

现有 actor 有两个分支，因此 masked state 必须继续按原来的方式切片：

```python
teacher_input = {
    "obs": x,
    "obs_t": x[:, :18],
    "obs_c": x[:, 2:],
}

masked_input = {
    "obs": masked_x,
    "obs_t": masked_x[:, :18],
    "obs_c": masked_x[:, 2:],
}
```

只为保持 action 时，不需要匹配 critic value；如果以后还要用 masked state 继续 PPO 训练，再考虑加入 value loss。

### 阶段 E：优化目标

推荐的基本 loss：

```text
L_total = L_action + λ_sparse * L_sparse + λ_binary * L_binary
```

#### 1. 动作保持损失

```text
L_action = mean((a_masked - a_teacher)^2)
```

由于 18 维 action 对应 base、arm、hand，且实际反归一化尺度不同，最好按动作组分别记录和加权：

```text
L_action = w_base * MSE(a[:, 0:2])
         + w_arm  * MSE(a[:, 2:6])
         + w_hand * MSE(a[:, 6:18])
```

第一版可令三个权重都为 1；如果更关注实际控制误差，可以先乘现有的 `action_catch_denorm = [1.5, 0.025, 0.15]`，在物理动作尺度上计算 MSE。

#### 2. 稀疏损失

```text
L_sparse = mean(soft_mask)
```

它会惩罚被保留的维度数。`λ_sparse` 越大，传输越少，但 action 偏差通常越大。

#### 3. 二值化损失（可选）

```text
L_binary = mean(soft_mask * (1 - soft_mask))
```

该项鼓励概率靠近 0 或 1。若使用 Hard-Concrete/L0 regularization，可用其替代 STE、稀疏 loss 和二值 loss。

#### 4. 关键动作误差保护（推荐）

仅优化平均 MSE 可能掩盖少数危险时刻。可以增加最大误差或容差 loss：

```text
L_guard = mean(relu(abs(a_masked - a_teacher) - action_tolerance)^2)
```

最终可使用：

```text
L_total = L_action
        + λ_guard  * L_guard
        + λ_sparse * L_sparse
        + λ_binary * L_binary
```

## 4. 推荐的两阶段训练策略

直接从随机 mask 同时追求动作一致和极高稀疏度，容易得到全 0 mask 或训练不稳定。建议：

### 第一阶段：先保证动作一致

- MaskNet 输出层 bias 初始化为较大的正数，例如 `3～5`，使初始 mask 接近全 1；
- `λ_sparse` 从 0 开始；
- 先训练到 masked action 与 teacher action 基本一致。

### 第二阶段：逐步压缩

- 逐渐增加 `λ_sparse`；
- 逐渐降低 sigmoid temperature；
- 持续观察动作误差、成功率和平均保留维度；
- 当成功率或动作误差超过容忍范围时停止增加稀疏强度。

可使用如下示意配置：

```yaml
mask:
  input_dim: 30
  hidden_units: [128, 64]
  learning_rate: 1.0e-4
  batch_size: 1024
  temperature_start: 1.0
  temperature_end: 0.1
  threshold: 0.5
  lambda_sparse_start: 0.0
  lambda_sparse_end: 0.01
  lambda_binary: 0.001
  lambda_guard: 1.0
  action_tolerance: 0.02
```

以上数值只是起点，最终应根据 action 误差—通信量曲线选择。

## 5. 动态 mask 与固定 mask 的选择

### 动态 mask

MaskNet 每个时刻根据当前 state 输出不同 mask。

优点：

- 能根据小球飞行阶段选择不同状态；
- 通常能以更少的平均维度保持动作。

代价：

- 每帧除了数值还要传索引或 bit mask；
- mask 快速变化时不利于压缩，也可能造成控制抖动；
- 发送端必须拥有完整 state 并运行 MaskNet。

建议加入时间稳定项：

```text
L_temporal = mean(abs(mask_t - mask_(t-1)))
```

或者限制每隔 `K` 个控制步才更新一次 mask。

### 固定 mask

训练完成后统计每一维平均保留概率，选出固定 Top-K 维度。

优点：

- 双方预先约定下标，只传 K 个值，无需逐帧传 mask；
- 部署简单，通信成本固定。

代价：

- 无法适应不同阶段，通常需要保留更多维度。

建议先训练动态 MaskNet用于分析重要性，再同时评估动态 mask 和固定 Top-K mask。若固定 mask 的成功率足够，它通常更适合真实通信系统。

## 6. 通信协议与真实传输量

30 维 float32 完整 state 的载荷是：

```text
30 × 4 = 120 bytes/frame
```

动态稀疏传输可发送：

```text
header + 30-bit mask + K 个 float32 数值
```

由于只有 30 维，完整 bit mask 只需 4 bytes，比逐值发送 1-byte index 更合适。近似载荷为：

```text
4 + 4K bytes/frame（未计协议 header）
```

例如 `K=8` 时约为 36 bytes/frame，相比 120 bytes 减少约 70%。固定 mask 时只需发送 K 个值，约为 `4K bytes/frame`。

部署前必须统一：

- state 的维度顺序；
- mask bit 与 state 下标的映射；
- float 精度和字节序；
- 丢包、延迟和旧数据的处理方式；
- 未收到维度的填充值。

还可以在稀疏化后继续将值量化成 FP16 或 INT8，这与 mask 方法正交。

## 7. 关于“补零”和归一化的约定

推荐第一版在归一化空间做 mask：

```text
raw state -> 固定 RunningMeanStd -> normalized x -> x * mask -> Policy
```

接收端重建的是 `masked normalized state`，未传维度直接补 `0`。这里的 0 表示该维处于训练数据均值附近，通常比 raw state 的物理 0 更合理。

对应部署方式有两种：

1. 发送端完成归一化，再稀疏传输归一化值；
2. 发送端传 raw value，接收端先按索引重建，再只对收到的值归一化，缺失维度直接设为归一化空间的 0。

不要采用“raw state 先补 0，再对整个向量归一化”，因为 raw 0 经过 `(0-mean)/std` 后通常不为 0，会给被删除维度注入固定偏置信号。

## 8. 训练伪代码

```python
# 1. 加载并冻结原策略
policy.load_state_dict(checkpoint["model"])
policy.eval()
for p in policy.parameters():
    p.requires_grad_(False)

normalizer_track.eval()
normalizer_hand.eval()
mask_net.train()

for raw_state in dataloader:
    # 2. 使用 checkpoint 中固定的统计量归一化
    x_track = normalizer_track(raw_state[:, :18])
    x_hand = normalizer_hand(raw_state[:, 18:30])
    x = torch.cat([x_track, x_hand], dim=-1)

    # 3. teacher 确定性动作
    with torch.no_grad():
        a_teacher = policy.act_inference({
            "obs": x,
            "obs_t": x[:, :18],
            "obs_c": x[:, 2:30],
        })

    # 4. 生成近似二值 mask
    logits = mask_net(x)
    soft = torch.sigmoid(logits / temperature)
    hard = (soft >= 0.5).float()
    mask = hard.detach() - soft.detach() + soft
    masked_x = x * mask

    # 5. masked action；梯度穿过冻结 policy 回传到 mask_net
    a_masked = policy.act_inference_with_grad({
        "obs": masked_x,
        "obs_t": masked_x[:, :18],
        "obs_c": masked_x[:, 2:30],
    })

    # 6. loss
    action_loss = mse(a_masked, a_teacher)
    sparse_loss = soft.mean()
    binary_loss = (soft * (1.0 - soft)).mean()
    loss = action_loss + lambda_sparse * sparse_loss \
                       + lambda_binary * binary_loss

    optimizer.zero_grad()
    loss.backward()
    clip_grad_norm_(mask_net.parameters(), 1.0)
    optimizer.step()
```

注意：当前 `act_inference()` 带有 `@torch.no_grad()`，因此 masked 分支不能直接调用它，否则梯度无法从冻结 policy 回传到 MaskNet。实现时应增加一个不带 `no_grad` 的确定性 `mu` 前向接口；冻结 policy 参数不会被更新，但仍允许对其输入求梯度。

## 9. 评估指标

离线 action MSE 只能作为训练指标，最终必须在环境闭环 rollout 中验证。至少记录：

| 类别 | 指标 |
|---|---|
| 动作一致性 | 总 action MSE、base/arm/hand 分组 MSE、最大绝对误差、P95/P99 误差 |
| 任务效果 | episode reward、catch success rate、接住后稳定时间、失败类型 |
| 稀疏性 | 平均 K、P95 K、各维保留概率、mask 切换频率 |
| 通信效果 | bytes/frame、bytes/episode、压缩率、加上索引/mask 后的真实载荷 |
| 实时性 | MaskNet 推理时间、编码/解码时间、端到端控制延迟 |

测试集要按 trajectory 或 episode 划分，不能随机打散相邻帧后再划分，否则训练集和测试集会包含高度相似的连续状态。

## 10. 必做的对照实验

建议依次完成：

1. 完整 state：原 teacher，作为成功率和 reward 上限；
2. 随机 Top-K：确认学习到的 mask 优于随机删除；
3. 固定 Top-K：根据训练集平均重要性选择固定维度；
4. 动态 Top-K：每帧严格保留 K 维，通信预算确定；
5. 动态阈值 mask：保留数量可变，比较平均流量和峰值流量；
6. 不同 K（如 4、8、12、16、20）的 action 误差—成功率—通信量曲线；
7. 加入真实 delay、丢包和量化后的闭环测试。

如果需要严格限定每帧最多传 K 维，推荐让 MaskNet 输出 30 个 score，再用 Top-K + STE，而不是只依靠 `L_sparse`。后者只能约束平均保留量，不能保证单帧通信上限。

## 11. 推荐实施顺序

1. 新增独立的 `MaskNet`，不改原 ActorCritic 权重；
2. 增加 teacher rollout 数据收集脚本，保存 30 维 raw state；
3. 增加离线 mask 训练脚本和配置；
4. 增加不带 `@torch.no_grad()` 的 policy action-mean 前向接口；
5. 先训练 soft/STE 动态 mask，画出稀疏率与 action error 曲线；
6. 在环境里加载 `policy + mask_net` 做闭环测试；
7. 导出固定 Top-K 与动态 Top-K 两种部署版本；
8. 最后加入真实通信编码、量化、delay 和丢包测试。

## 12. 第一版验收标准建议

可先采用一个保守目标：

- 平均保留维度 `K <= 12/30`；
- 相比完整 state，catch success rate 下降不超过 2～5 个百分点；
- base、arm、hand 的 P95 动作误差均在预设容差内；
- 计算 bit mask/header 后，真实 state payload 至少下降 50%；
- 在当前 action delay 设置下，闭环 rollout 无明显额外抖动。

最终目标不要只写成“action 尽量相同”，而应明确为一个可测的约束，例如：

```text
在 catch success rate 下降不超过 2% 的前提下，最小化平均 bytes/frame。
```

这个定义更容易指导 `K`、`λ_sparse` 和部署协议的选择。
