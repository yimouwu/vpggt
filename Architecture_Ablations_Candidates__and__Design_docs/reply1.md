我会接着审查，重点核对 Opus 新补丁是否真正修复了问题、有没有引入新的训练或评测错误，再给出能开始小规模实验的最小修改集，不重复旧答复。

先澄清：`ran into a problem answering this request` 只说明请求处理失败，不能据此判断问题的智能水平。我能使用的是本窗口中可见的代码和交流；没有访问你未贴出的 Memory、容器或实验日志。复核发现，Opus 的新补丁不能直接照搬：它会在恢复状态后重新创建 scheduler；C0 同时改变了 dropout，而且在生成数据集字符串之后修改 `prior_clean_prob`，不会更新已经写入字符串的值。

另一个需要收窄的判断是“双重分片”：上游当前的 `AnchorFrameSampler` 明确把分片交给 Accelerate，所以仍要看你本地实际使用的 sampler，不能仅凭传入了 `world_size/rank` 就判错。我会把这些纠正落实到下一版启动方案里。# 接手后的判断：保留 C1/C2 主线，但不要直接执行旧版或 Opus 的整包补丁

**我支持你现在推进实验，而不是继续无限扩展架构讨论。**不过，支持的是：

> **修复会改变训练含义的问题 → 通过小规模验收 → 跑 C1/C2 → 用同一评测协议分析结果。**

不是“当前代码已经没有问题，可以直接启动两次正式训练”。

我重新检查了你贴出的代码、前两份审计和 Opus 的补丁，并查阅了相关上游实现。**下面的代码是供你落地和测试的实现候选；我没有运行你的容器，不能把静态检查写成实际验收通过。**

本轮最重要的取舍是：**不重新设计 PRC，不增加门控，不把 Scale 拖进主机制实验；先把第一组实验做成可解释、可复查的实验。**

---

## 一、先固定研究问题，而不是固定想得到的结论

### 1.1 当前最值得跑的对照

| 实验 | 初始化 | 训练配方 | PRC | 本轮用途 |
|---|---|---|---|---|
| Released OmniVGGT | 官方权重 | 不训练 | 关 | 原始条件化基线 |
| Zero-training PRC | 同一官方权重 | 不训练 | 开 | 检查改动在训练前产生什么作用 |
| **C1** | 同一官方权重 | noisy-prior mixture | 关 | 主要训练对照 |
| **C2** | 同一官方权重 | **与 C1 相同** | 开 | 测量 PRC 的增益 |
| C0 | 同一官方权重 | clean prior；**其他采样不变** | 关 | 分离 noisy formulation 与额外训练的贡献 |
| S | 验证集选出的模型 | 冻结几何模型，训练尺度读出 | 继承胜者 | 后置实验 |

**执行优先级：C1/C2 先，C0 随后，S 再后。**

如果论文把“noisy formulation 的独立贡献”与 PRC 并列为主要贡献，C0 就不是可有可无的装饰；如果暂时没有预算，可以先完成 C1/C2，但必须相应收窄 formulation 的归因。

### 1.2 本轮不增加的候选

- 不恢复 dense adaptive injection。
- 不恢复 C4。
- 不恢复静态或学习式门控。
- 不训练 C2-K2。
- 不新增 scale token。
- 不先做 few-shot adaptation。

这些都不是被证明无效，而是**目前没有比主对照更高的实验信息价值**。

另外，“最优架构”需要限定数据分布、任务、传感器条件和预算。我们现在寻找的是：

> **在明确部署条件与计算预算下，准确率、稳定性、延迟和复杂度之间更好的方案。**

不是通过一次两模型比较找到普遍最优结构。

---

## 二、Opus 的补丁也必须修正：不能把审计意见机械翻译成代码

下面是本次复核中最重要的新增裁决。

### 2.1 “随机序列不配对，所以 C1/C2 实验无效”说得过重

需要区分：

- **采样分布不同**：确实破坏控制变量。
- **同一分布下随机 realization 不同**：增加比较方差，但不自动使实验无效。
- **使用共同随机数进行配对**：通常有助于降低比较方差，但也不是有效性的充分条件。

我建议配对，但不会把“不完全配对”等同于“实验必须作废”。

同样，**场景 bootstrap 不能替代训练多 seed**：前者主要反映固定 checkpoint 在评测样本上的变化，后者反映训练过程的变化。机器学习 benchmark 中，这些是不同的方差来源。([arxiv.org](https://arxiv.org/abs/2103.03098))

因此：

- 第一轮允许单 seed 的 C1/C2 pilot。
- 把结果称为 pilot，不提前宣称稳定优势。
- 如果优势值得继续，优先复跑主对照，而不是立刻增加五种新架构。

### 2.2 Opus 的 scheduler/resume 重写存在确定问题

Opus 让你保留原来的前半段，却又在 `load_state()` 后：

```python
lr_scheduler = build_cosine_warmup_scheduler(...)
accelerator.register_for_checkpointing(lr_scheduler)
for _ in range(global_step):
    lr_scheduler.step()
```

这可能造成：

1. 旧 scheduler 已经注册并恢复，新 scheduler 却被训练循环使用。
2. 同一次运行注册两个 scheduler。
3. 下一次恢复时，自定义 checkpoint 数量与注册对象数量不匹配。
4. 用 replay 替代恢复真实 scheduler 状态。

Accelerate 的恢复逻辑会检查自定义 checkpoint 数量与注册对象数量。([raw.githubusercontent.com](https://raw.githubusercontent.com/huggingface/accelerate/v1.10.1/src/accelerate/accelerator.py))

**正确原则只有一个：**

> scheduler 创建一次、注册一次、在 `load_state()` 之前完成；恢复后不要重建，也不要 replay。

而且，**scheduler 没有经过 `prepare()` 本身并不会让学习率快四倍**。如果它只在实际 optimizer update 后调用一次，就是可以工作的。错误来自调用频率或恢复生命周期，不是“未 prepare”这几个字。

### 2.3 Opus 的 C0 不是干净的 clean/noisy 对照

它写的是：

```python
prior_clean_prob = 1.0
cam_drop_prob = 0.0
```

这样同时改变了：

- 先验是否有噪声；
- 先验缺失分布。

此外，当前配置先 `exec(_abl_common.py)`，其中已经生成了 `train_dataset` 的 f-string，再修改 `prior_clean_prob`，**不会更新已经生成的字符串**。f-string 在执行到该表达式时求值，不是延迟绑定。([peps.python.org](https://peps.python.org/pep-0498/))

正确 C0 应只改变 clean/noisy 源选择，保留 C1 的 camera/depth dropout、覆盖分布和训练预算。具体补丁见后文。

### 2.4 Opus 的权重白名单仍然允许错误初始化

它允许缺少：

```python
camera_adapters
pose_embeddings
depth_patch_embed
depth_placeholder
```

但 C1/C2 的前提就是从**完整 OmniVGGT 权重**开始。

允许这些全部缺失，就可能把 VGGT 权重误当成 OmniVGGT 初始化而不报错。**对于 C1/C2，这些不是“允许新建的模块”。**

本轮应当：

- C1/C2：不允许缺失既有模块。
- S：只允许明确新增的整套 scale-head 参数缺失。
- 评测中禁用某个 head：另外明确声明允许忽略哪些键。
- 不使用模糊的子串白名单兜底。

### 2.5 “双重分片已经成立”不能直接下结论

这次我进一步查看了上游 sampler，而不只看 `get_data_loader()`。

**当前上游 `AnchorFrameSampler` 明确把数据分片交给 Accelerate，自己的 `__iter__()` 不按 rank 再切片。**因此，不能仅看到 `world_size/rank` 被传入，就判定双重分片。其他 sampler 或 fallback 路径则可能不同。([raw.githubusercontent.com](https://raw.githubusercontent.com/Livioni/OmniVGGT-official/master/omnivggt/datasets/base/batched_sampler.py))

必须核实的是你本地实际使用的 sampler 类和 `__iter__()`。

还有一个更具体的问题：上游 `ResizedDataset.set_epoch()` 重建自身索引映射，但没有向内部叶子 dataset 继续传播 epoch。**仅给 `EmbodiedScenes` 添加 `set_epoch()`，不保证它会被调用。**([raw.githubusercontent.com](https://raw.githubusercontent.com/Livioni/OmniVGGT-official/master/omnivggt/datasets/base/easy_dataset.py))

### 2.6 Opus 的评测修改还有几处未闭合

| 修改 | 尚存问题 |
|---|---|
| `window_seed(realpath)` | 同一机器上稳定，但换挂载位置会改变结果；也没有固定全域和 per-env 的场景集合 |
| 使用 `isfinite(tra)` 排除无效对 | 如果预测失败用 `inf` 表示，会把失败样本一起删除，抬高分数 |
| 排除低于窗口中位基线 1% 的对 | 这是新的评测规则，不是纯粹修复零基线 bug |
| 新增 `n_pairs_tra` | 分层汇总仍按旧 `n_pairs` 加权，就不能得到正确的 RTA 汇总 |
| scale 估计与打分分离 | 新 scoring 仍在 oracle scale 无效时提前返回，可能连可计算的 metric ATE 也丢掉 |
| `--pin arch=sha8` | 仍没有消除 seed、protocol、base weights、profile 等身份碰撞 |
| GT 相机先转成 `pose_enc` 再用于 GLB | 会丢掉非居中的 principal point，不应称为忠实 GT 重建 |

上游的九维 camera encoding 确实只编码平移、四元数和两个 FoV；解码时将 principal point 设为图像中心。**GT/先验可视化应直接使用实际 E/K，而不是为了适配 helper 改写 GT 相机。**([raw.githubusercontent.com](https://raw.githubusercontent.com/Livioni/OmniVGGT-official/master/omnivggt/utils/pose_enc.py))

---

## 三、从第一性原理保留哪些机制判断

### 3.1 PRC 的价值是直接参数化，不是最终精度保证

对锚定帧，当前实现可以理解为：

\[
g^{(0)}=H_\theta(z,\text{empty}),
\]

\[
a=\operatorname{AlignScale}(g^{(0)},\tilde g),
\]

\[
g^{(k)}=g^{(k-1)}+\Delta_\theta(z,g^{(k-1)}),\qquad k\ge1.
\]

这里值得检验的优点是：

- 先验不必完全通过 backbone 的特征编码、混合和 head 解码才能成为估计。
- 后续 head 直接在先验对应的估计状态附近学习修正。
- 不增加 trainable parameters。

但是：

\[
\text{有直接先验路径}
\;\not\Rightarrow\;
\text{最终输出不劣于先验}.
\]

残差仍然可能抵消先验。`detach()` 也意味着它不是一条保持 identity Jacobian 的反向传播通路。

“零修正返回先验”需要进一步限定为：

- 保留 IT0 用来估计尺度；
- 只关闭 **IT1 及以后的修正**；
- 在锚定帧上成立；
- 使用当前兼容的激活和非退化尺度；
- K 足以返回锚定后的状态。

**不能把整个 `pose_branch` 全部置零后，仍声称测试了正常的 gauge 对齐。**

### 3.2 IT0 不是始终独立的纯视觉证据

C2 有先验输入时，IT0 读到的 token 已经经过 OmniVGGT 条件化。

所以应该称为：

> **先验条件化特征的初始 camera readout。**

这很重要：否则会把“先验条件化分支与先验融合”误写成“两条独立证据的融合”。

### 3.3 K 接口就此收敛，不再来回移动

本轮采用你倾向的简单方案：

```python
CameraHead.forward(..., num_iterations=4)
VPGGT.forward(..., num_iterations=4)
VPGGT.inference(..., num_iterations=4)
```

训练显式传 `cfg.camera_iterations`，评测显式传 `eval_K`。

| K | 当前实现返回的最终状态 |
|---:|---|
| 1 | IT0；换底虽然执行了，但换底后的状态没有作为最终输出返回 |
| 2 | IT0 + 一次锚定后的 refinement |
| 4 | IT0 + 三次锚定后的 refinement |

`trunk_depth=4` 是每次 refinement 内部四个 block；K 是调用共享 trunk 的次数。

**K 越大不保证越好。**先利用已有迭代输出比较前缀精度；如果需要延迟结论，再真实计时 K=2/4，而不能只从前缀输出推算端到端速度。

以后若训练 K=2，还要处理原 loss 阶段系数总量从 0.544 变为 0.8 的问题。保持旧 K=4 的阶段系数总量时，K=2 的 camera loss 外部权重可以从 5 调为：

\[
5\times\frac{0.544}{0.8}=3.4.
\]

但这只是一个控制方案，不是本轮要立即改的东西。

---

## 四、Scale 的最终解释与本轮边界

### 4.1 你现在的 ScaleHead 不是一个新 token

实际结构是：

```text
既有 camera + 4 register tokens
        │  已参与 aggregator 的 attention
        ▼
最后一层特征，跨帧和特殊 token 平均
        ▼
LayerNorm → MLP → 一个 log(alpha)
```

- 没有新增参与 attention 的 scale token。
- ScaleHead 自身是 attention 之后的读出。
- 当前读取 camera+register，而不是 register-only。
- 只读 register 可以作为小型读出对照。
- `detach()` 让尺度损失不修改 backbone。

关键不是哪个 token “天生带米”，而是输入和训练是否让它获得可用的尺度信息。

### 4.2 当前显式度量因子没有被送进 backbone

固定 RGB 和有效 mask，将所有先验平移、深度乘以同一个正数 \(c\)，在截断和 epsilon 不主导的范围内，当前归一化会基本消掉这个 \(c\)。

因此，仅改变池化 token，不能恢复一个输入过程中被删除的任意尺度因子。

但这**不意味着 token 完全没有尺度预测能力**：语义、场景类型、物体尺寸统计等隐式线索仍可能存在。

### 4.3 MapAnything 的统一尺度通道值得参考，但不要神化

MapAnything 将归一化后的几何和独立尺度因子分别编码，并使用参与多视图 attention 的 scale token 做读出。这个设计明确保留了度量输入的信息。([raw.githubusercontent.com](https://raw.githubusercontent.com/facebookresearch/map-anything/main/mapanything/models/mapanything/model.py))

但“有 metric 输入就近乎数值精确”不成立。其论文 Table 5(b) 中，universal 模型在 Images+Intrinsics+Metric Poses、Images+Metric Depth 条件下的尺度相对误差仍分别为 0.05 和 0.06；这些结果也不是与你当前的 `scale_err_pose` 同定义的直接对照。([arxiv.org](https://arxiv.org/html/2509.13414v3))

对我们而言：

- 可以未来增加尺度输入元数据。
- 可以从已有 checkpoint 微调，不必重新从零预训练。
- 是否需要新增 token、是否需要 backbone 梯度，要由具体实验决定。

### 4.4 本轮不要让 Scale 阻挡 C1/C2，也不要让它污染结论

我建议本轮：

1. **C1/C2 保持 `enable_scale=False`。**
2. 保留归一化 pose/depth/point 输出。
3. 暂不依据 `scale_err_pose` 选模型。
4. 全 GT/full coverage 下的零误差标记为 **oracle-coincident consistency check**，不要叫几何退化。
5. S 开始前统一训练目标与评分定义。

尤其不能把：

\[
\hat\alpha_{\rm pose}
=\operatorname{fitScale}(\hat C,C_{\rm GT})
=\alpha^\star
\]

产生的零误差解释成“重建非常准确”。

闭式尺度读出仍依赖网络预测的形状。它可审计，但不自动继承传感器精度。

**我也不建议现在把 depth 的 ratio-of-sums 偷换成 LS 作为默认。**两者都是可讨论的估计准则；先修职责分离、有效性与评分解释，再比较估计器。

---

# 五、当前可以落地的最小实现包

下面所有路径都以**包含 `train_vpggt.py`、`configs/`、`eval/` 的仓库根目录**为基准。

**以你贴出的原始文件为基线应用。不要先叠加 Opus 的大补丁，再不看 diff 地叠加下面的代码。**

---

## 5.1 新增 `vpggt/utils/experiment_state.py`

这部分不向模型权重中加入 RNG counter。

```python
from dataclasses import asdict, dataclass
import hashlib
import json

import numpy as np


def rng_at(seed: int, *address):
    """Deterministic RNG addressed by experiment/sample coordinates."""
    payload = json.dumps(
        [int(seed), *address],
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")
    entropy = int.from_bytes(
        hashlib.sha256(payload).digest()[:16], "little"
    )
    return np.random.default_rng(entropy)


def accumulation_group_size(n_batches: int, microbatch: int, steps: int):
    if steps < 1 or not 0 <= microbatch < n_batches:
        raise ValueError((n_batches, microbatch, steps))
    group_start = (microbatch // steps) * steps
    return min(steps, n_batches - group_start)


@dataclass
class TrainCursor:
    contract: dict
    epoch: int = 0
    next_microbatch: int = 0
    updates: int = 0

    def state_dict(self):
        return asdict(self)

    def load_state_dict(self, state):
        if state["contract"] != self.contract:
            raise RuntimeError(
                "Resume contract mismatch.\n"
                f"saved={state['contract']}\n"
                f"current={self.contract}"
            )
        for key in ("epoch", "next_microbatch", "updates"):
            value = int(state[key])
            if value < 0:
                raise ValueError(f"Invalid cursor: {key}={value}")
            setattr(self, key, value)


def set_dataset_epoch_tree(dataset, epoch, seen=None):
    """For dataset wrappers whose set_epoch operations are idempotent."""
    if seen is None:
        seen = set()
    if id(dataset) in seen:
        return
    seen.add(id(dataset))

    setter = getattr(dataset, "set_epoch", None)
    if callable(setter):
        setter(int(epoch))

    child = getattr(dataset, "dataset", None)
    if child is not None and child is not dataset:
        set_dataset_epoch_tree(child, epoch, seen)

    children = getattr(dataset, "datasets", ())
    if isinstance(children, (list, tuple)):
        for child in children:
            set_dataset_epoch_tree(child, epoch, seen)
```

这里最后一个 helper 是为了兼容你目前这类 dataset wrapper 树；**仍需核对本地 `set_epoch` 是赋值/确定性重建，而不是每调用一次就累计改变状态。**

无种子的 `np.random.default_rng()` 不受全局 `np.random.seed()` 控制；显式地址化 RNG 比每次从系统熵抽种子更适合复现。([numpy.org](https://numpy.org/doc/stable/reference/random/generator.html))

也没有必要为了这个问题把训练计数写进 NN buffer：DDP 默认会同步模型 buffer，它不适合被随意当成独立的 rank-local 训练状态容器。([docs.pytorch.org](https://docs.pytorch.org/docs/2.7/generated/torch.nn.parallel.DistributedDataParallel.html))

---

## 5.2 CameraHead 和 VPGGT：只改接口，不改 PRC 数学

### `camera_head.py`

删除：

```python
# 从 __init__ 删除
num_iterations: int = 4,

# 删除成员赋值
self.num_iterations = int(num_iterations)

# 从 forward 删除
num_iterations = num_iterations or self.num_iterations
```

`forward` 保持：

```python
def forward(
    self,
    aggregated_tokens_list: list,
    num_iterations: int = 4,
    prior_pose_enc: torch.Tensor = None,
    prior_mask: torch.Tensor = None,
) -> list:
    if (
        isinstance(num_iterations, bool)
        or not isinstance(num_iterations, int)
        or num_iterations < 1
    ):
        raise ValueError("num_iterations must be a positive integer")

    tokens = aggregated_tokens_list[-1]
    pose_tokens = self.token_norm(tokens[:, :, 0])

    return self.trunk_fn(
        pose_tokens,
        num_iterations,
        prior_pose_enc,
        prior_mask,
    )
```

本轮保留原来的 gauge 公式。诊断至少记录：

- `last_gauge_s`；
- IT0 首帧平移范数；
- 锚定帧数量；
- 预测与先验的基线统计。

**不要在每次 forward 内新增大量 `.tolist()` 和 `.item()`。**在日志间隔处读取诊断即可。

### `vpggt.py`

构造函数删除 `camera_iterations`，构造 head 时不再传 `num_iterations`。

训练 `forward` 增加一个与权重无关的参数：

```python
def forward(
    self,
    images,
    extrinsics=None,
    intrinsics=None,
    depth=None,
    mask=None,
    num_iterations: int = 4,
    prior_rng=None,
):
```

调用 aggregator 时加入：

```python
prior_rng=prior_rng,
```

调用 camera head 时保持：

```python
num_iterations=num_iterations,
```

### `vpggt_aggregator.py`

训练 `forward` 增加 `prior_rng=None`，把原来的两次采样替换为：

```python
if prior_rng is None:
    raise ValueError(
        "Training forward requires an explicit prior_rng"
    )

camera_prior_index = self.select_camera_prior(
    S, self.cam_drop_prob, rng=prior_rng
)
depth_prior_index = self.select_depth_prior(
    S, self.depth_drop_prob, rng=prior_rng
)

# Optional CPU-side diagnostics; not parameters or buffers.
self.last_prior_indices = {
    "camera": tuple(camera_prior_index),
    "depth": tuple(depth_prior_index),
}
```

两个 `select_*` 的开头统一改为：

```python
if rng is None:
    raise ValueError("rng must be supplied explicitly")
```

**保留现在的 dropout + `k∈[0,S]` 采样法。**这一轮修复随机性的来源，不顺便改变采样分布。

当前覆盖索引在一个 batch 内由所有样本共享；这也是现有配方的一部分，不要一边做 C1/C2 对照一边改成另一种 per-item 采样法。

---

## 5.3 Dataset：统一 RNG，避免 C0 改动顺带改变 crop 抽签

在 `EmbodiedScenes.__init__` 中加入：

```python
self._epoch = 0
```

新增：

```python
def set_epoch(self, epoch):
    self._epoch = int(epoch)
```

在文件顶部导入：

```python
from vpggt.utils.experiment_state import rng_at
```

`__getitem__` 中将显式 seed 分支替换为：

```python
if self.seed is not None:
    self._rng = rng_at(
        int(self.seed),
        "dataset-item",
        self.dataset_label,
        int(self._epoch),
        int(idx),
        int(ar_idx),
        int(num),
    )
elif not hasattr(self, "_rng"):
    self._rng = np.random.default_rng(
        seed=torch.initial_seed()
    )
```

`_get_views` 开头加入：

```python
# Separate prior-source draws from frame/crop draws.
source_rng = np.random.default_rng(
    int(rng.integers(0, 2**63))
)
```

采样帧改为：

```python
full_idx = [anchor] + rng.choice(
    np.asarray(rest),
    size=num - 1,
    replace=True,
).tolist()
```

先验源选择改用 `source_rng`：

```python
if (
    self.noisy_extrinsics
    and source_rng.random() >= self.prior_clean_prob
):
    versions = sorted(self.noisy_extrinsics)
    version = versions[
        int(source_rng.integers(0, len(versions)))
    ]
    prior_pose_list = [
        self.noisy_extrinsics[version][i]
        for i in full_idx
    ]
else:
    prior_pose_list = list(camera_pose_list)
```

这样是否抽到 noisy 版本，不会继续改变后续 crop 使用的 RNG 状态。

### 缺少 noise cache 的检查必须放在 `return` 前

在 `if use_cache:` 内、打印和 `return` 前加入：

```python
if self.prior_clean_prob < 1.0:
    required = set(prior_noisy_versions)
    found = set(self.noisy_extrinsics)

    if not required:
        raise ValueError(
            "Noisy training requires non-empty prior_noisy_versions"
        )

    missing = required - found
    if missing:
        raise FileNotFoundError(
            f"{annotation_dir}: missing noisy versions "
            f"{sorted(missing)}"
        )

    for version in required:
        if len(self.noisy_extrinsics[version]) != len(self.full_idxs):
            raise ValueError(
                f"Noise cache v{version} length mismatch"
            )
```

这比“只要找到一个 noisy 文件就继续”更符合四版本训练的声明。

**注意：这些修改还不能单独保证多 worker 中途恢复逐位一致。**ColorJitter 等其他 augmentation 的随机源、worker 重建和 sampler 状态仍要检查。第一轮不要把“seed 可控”写成“整个训练已经证明 exact resume”。

---

## 5.4 C0 配置：修复执行顺序，保留 dropout

在 `_abl_common.py` 中，生成 `train_dataset` **之前**加入：

```python
prior_clean_prob = globals().get("prior_clean_prob", 0.2)
```

四个 dataset 构造字符串都显式加入：

```python
prior_clean_prob={prior_clean_prob}
```

新的 `configs/abl_C0_clean_prior.py`：

```python
# Set BEFORE _abl_common constructs train_dataset.
prior_clean_prob = 1.0

exec(open("configs/_abl_common.py").read())

exp_name = "abl-C0-clean-prior"

# Do not change camera/depth dropout or coverage sampling.
assert use_prior_init is False
assert cam_drop_prob == 0.1
assert prior_clean_prob == 1.0
```

不要添加 `cam_drop_prob=0.0`。

启动前检查**实际 dataset 对象中的** `prior_clean_prob`，不能只看最外层 cfg。

---

## 5.5 权重加载：C1/C2 不允许静默缺失 Omni 模块

在 `train_utils.py` 中保留模型构造和参数冻结逻辑，但把原来加载权重的 fallback/try-except 块替换成下面的严格路径。

模型构造中也要删除：

```python
camera_iterations=cfg.get("camera_iterations", 4),
```

加载代码：

```python
from pathlib import Path
import hashlib


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


model_path = cfg.get("model_path")
if not model_path or not Path(model_path).is_file():
    raise FileNotFoundError(
        f"Explicit model_path is required: {model_path}"
    )

if str(model_path).endswith(".safetensors"):
    from safetensors.torch import load_file
    state_dict = load_file(str(model_path))
else:
    state_dict = torch.load(
        model_path,
        map_location="cpu",
        weights_only=True,
    )
    for wrapper_key in ("model", "state_dict"):
        if (
            isinstance(state_dict, dict)
            and isinstance(state_dict.get(wrapper_key), dict)
        ):
            state_dict = state_dict[wrapper_key]
            break

if not isinstance(state_dict, dict):
    raise TypeError("Checkpoint is not a state dictionary")

model_keys = set(model.state_dict())
checkpoint_keys = set(state_dict)

missing = model_keys - checkpoint_keys
unexpected = checkpoint_keys - model_keys

allowed_new = set()
if cfg.get("enable_scale", False):
    allowed_new = {
        key for key in model_keys
        if key.startswith("scale_head.")
    }

# Either no missing keys, or the entire explicitly new ScaleHead.
valid_missing = not missing or missing == allowed_new

if not valid_missing or unexpected:
    raise RuntimeError(
        "Checkpoint/model mismatch.\n"
        f"missing={sorted(missing)}\n"
        f"unexpected={sorted(unexpected)}"
    )

model.load_state_dict(state_dict, strict=not bool(missing))
model._init_weight_sha256 = file_sha256(model_path)

logger.info(
    f"Loaded {model_path} "
    f"sha256={model._init_weight_sha256} "
    f"missing={len(missing)} unexpected={len(unexpected)}"
)
```

如果真实 checkpoint 有已知额外 head，这里会报错。**这是为了让我们显式确认它，而不是再次自动放行。**

---

## 5.6 训练控制逻辑：一次创建 scheduler，一次 backward，正确处理尾组

这是本轮训练控制逻辑的替换方案，**仅用于 C0/C1/C2**。S 先不运行。

在原始 `train_vpggt.py` 中：

1. 保留模型、dataset、optimizer、criterion 的构造。
2. 保留：

   ```python
   model, optimizer, train_dataloader = accelerator.prepare(
       model, optimizer, train_dataloader
   )
   ```

3. 删除这之后原来的 scheduler、resume、训练循环、epoch-tail step、final-save 代码。
4. 用下面这一个版本替换，避免同时存在两个控制循环。

它沿用 Accelerate 的累积接口；prepared optimizer 会根据同步状态控制 `step/zero_grad`，而这里的 scheduler 由我们在成功更新后显式调用。([huggingface.co](https://huggingface.co/docs/accelerate/usage_guides/gradient_accumulation))

```python
import json
import math
from pathlib import Path

from vpggt.utils.experiment_state import (
    TrainCursor,
    accumulation_group_size,
    rng_at,
    set_dataset_epoch_tree,
)

if cfg.get("enable_scale", False):
    raise RuntimeError(
        "This phase-C loop is for C0/C1/C2. "
        "Do not launch Stage S before its target/readout audit."
    )

A = accelerator.gradient_accumulation_steps
N = len(train_dataloader)
epochs = int(cfg.num_train_epochs)
K_train = int(cfg.get("camera_iterations", 4))

if N < 1 or K_train < 1:
    raise ValueError((N, K_train))

# Check all ranks have the same number of local microbatches.
rank_lengths = accelerator.gather(
    torch.tensor([N], device=accelerator.device, dtype=torch.long)
)
if not bool((rank_lengths == rank_lengths[0]).all()):
    raise RuntimeError(f"Unequal local loader lengths: {rank_lengths}")

updates_per_epoch = math.ceil(N / A)
total_updates = epochs * updates_per_epoch

# Construct ONCE, before load_state.
lr_scheduler = build_cosine_warmup_scheduler(
    optimizer,
    warmup_steps=int(cfg.get("warmup_steps", 500)),
    total_steps=total_updates,
    eta_min_factor=float(cfg.get("eta_min_factor", 0.1)),
)

base_model = accelerator.unwrap_model(model)
cursor = TrainCursor(
    contract={
        "format": "phase-C-runtime-1",
        "world_size": accelerator.num_processes,
        "accumulation_steps": A,
        "local_microbatches": N,
        "epochs": epochs,
        "train_K": K_train,
        "seed": int(cfg.get("seed", 42)),
        "use_prior_init": bool(cfg.get("use_prior_init", False)),
        "init_sha256": base_model._init_weight_sha256,
        "train_dataset": cfg.train_dataset,
    }
)

accelerator.register_for_checkpointing(lr_scheduler)
accelerator.register_for_checkpointing(cursor)

resume_path = cfg.get("resume_model_path")
if resume_path:
    resume_path = Path(resume_path)
    if not (resume_path / "COMPLETE").is_file():
        raise RuntimeError(
            f"Missing COMPLETE marker: {resume_path}"
        )
    accelerator.load_state(str(resume_path))

    if cursor.next_microbatch >= N:
        raise RuntimeError("Invalid resume microbatch")
    if cursor.next_microbatch % A != 0:
        raise RuntimeError(
            "Only checkpoints at accumulation boundaries are supported"
        )

# No scheduler recreation and no scheduler replay after this point.

def save_checkpoint(path):
    path = Path(path)
    exists = accelerator.reduce(
        torch.tensor(
            int(path.exists()),
            device=accelerator.device,
            dtype=torch.long,
        ),
        reduction="sum",
    )
    if int(exists.item()) != 0:
        raise FileExistsError(f"Refusing to overwrite {path}")

    accelerator.wait_for_everyone()
    accelerator.save_state(str(path))
    accelerator.wait_for_everyone()

    if accelerator.is_main_process:
        (path / "progress.json").write_text(
            json.dumps(cursor.state_dict(), indent=2),
            encoding="utf-8",
        )
        (path / "COMPLETE").write_text("ok\n", encoding="utf-8")

    accelerator.wait_for_everyone()


log_keys = (
    "objective", "loss_T", "loss_R", "loss_FL",
    "loss_conf_depth", "loss_conf_point",
)
log_every = int(cfg.get("num_save_log", 20))
save_every = int(cfg.get("checkpointing_steps", 5000))
stop_after = cfg.get("stop_after_updates", None)
stop_after = int(stop_after) if stop_after is not None else None

logger.info(
    f"local_microbatches={N} updates_per_epoch={updates_per_epoch} "
    f"planned_updates={total_updates} K_train={K_train} A={A}"
)

start_epoch = cursor.epoch
stop_requested = (
    stop_after is not None and cursor.updates >= stop_after
)

optimizer.zero_grad(set_to_none=True)

for epoch in range(start_epoch, epochs):
    if stop_requested:
        break

    model.train()

    if hasattr(train_dataloader, "set_epoch"):
        train_dataloader.set_epoch(epoch)
    elif hasattr(train_dataloader.sampler, "set_epoch"):
        train_dataloader.sampler.set_epoch(epoch)

    set_dataset_epoch_tree(train_dataloader.dataset, epoch)

    skip = cursor.next_microbatch if epoch == start_epoch else 0
    loader = (
        accelerator.skip_first_batches(train_dataloader, skip)
        if skip else train_dataloader
    )
    if hasattr(loader, "set_epoch"):
        loader.set_epoch(epoch)

    progress_bar = tqdm(
        total=math.ceil((N - skip) / A),
        desc=f"Epoch {epoch + 1}",
        disable=not accelerator.is_local_main_process,
    )

    log_sum = torch.zeros(len(log_keys), device=accelerator.device)
    log_count = 0
    last_mb = None

    for mb, raw_batch in enumerate(loader, start=skip):
        last_mb = mb
        q = accumulation_group_size(N, mb, A)

        with accelerator.accumulate(model):
            batch = merge_dicts(raw_batch)

            # Preserve model inputs before replacing supervised targets.
            inputs = {
                "images": batch["images"],
                "extrinsics": batch.get(
                    "extrinsic_prior", batch["extrinsic"]
                ).clone(),
                "intrinsics": batch["intrinsic"],
                "depth": batch["depth"].clone(),
                "mask": batch["valid_mask"].clone(),
            }

            new_e, _, new_points, new_depth = (
                normalize_camera_extrinsics_and_points_batch(
                    extrinsics=batch["extrinsic"],
                    cam_points=None,
                    world_points=batch["world_points"],
                    depths=batch["depth"],
                    point_masks=batch["valid_mask"],
                )
            )

            batch["extrinsic"] = new_e
            batch["world_points"] = new_points
            batch["depth"] = new_depth

            predictions = model(
                **inputs,
                num_iterations=K_train,
                prior_rng=rng_at(
                    int(cfg.get("seed", 42)),
                    "coverage",
                    int(epoch),
                    int(mb),
                    int(accelerator.process_index),
                ),
            )

            if len(predictions["pose_enc_list"]) != K_train:
                raise RuntimeError("Camera K did not take effect")

            with torch.amp.autocast("cuda", enabled=False):
                loss_dict = train_criterion(predictions, batch)

            objective = loss_dict["objective"]
            if not objective.requires_grad:
                raise RuntimeError(
                    "Objective has no gradient; do not hide this with tether"
                )

            bad = accelerator.reduce(
                (~torch.isfinite(objective.detach())).to(torch.long),
                reduction="sum",
            )
            if int(bad.item()) != 0:
                raise FloatingPointError("Non-finite objective")

            log_sum += torch.stack([
                torch.as_tensor(
                    loss_dict[key], device=accelerator.device
                ).detach().float()
                for key in log_keys
            ])
            log_count += 1

            # Accelerate divides by A. A/q corrects a short final group.
            accelerator.backward(objective * (A / q))

            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(
                    model.parameters(),
                    float(cfg.get("max_grad_norm", 1.0)),
                    error_if_nonfinite=True,
                )

            optimizer.step()

            did_update = (
                accelerator.sync_gradients
                and not accelerator.optimizer_step_was_skipped
            )
            if did_update:
                lr_scheduler.step()
                cursor.updates += 1

            optimizer.zero_grad(set_to_none=True)

        end_epoch = mb + 1 == N
        cursor.epoch = epoch + 1 if end_epoch else epoch
        cursor.next_microbatch = 0 if end_epoch else mb + 1

        if accelerator.sync_gradients:
            if did_update:
                progress_bar.update(1)

            if (
                cursor.updates <= 3
                or cursor.updates % log_every == 0
                or end_epoch
            ):
                mean_log = accelerator.reduce(
                    log_sum / log_count, reduction="mean"
                ).cpu().tolist()
                details = dict(zip(log_keys, mean_log))
                progress_bar.set_postfix(**details)

                if accelerator.is_main_process:
                    details["scheduler_last_epoch"] = lr_scheduler.last_epoch
                    for group in optimizer.param_groups:
                        details[f"lr/{group['name']}"] = group["lr"]

                    if cfg.get("wandb", False):
                        wandb.log(details, step=cursor.updates)
                    if writer is not None:
                        for key, value in details.items():
                            writer.add_scalar(
                                f"train/{key}", value, cursor.updates
                            )

            log_sum.zero_()
            log_count = 0

            stop_requested = (
                stop_after is not None
                and cursor.updates >= stop_after
            )
            periodic_save = (
                did_update and save_every > 0
                and cursor.updates % save_every == 0
            )

            if end_epoch or periodic_save or stop_requested:
                name = (
                    f"checkpoint-epoch-{epoch + 1}"
                    if end_epoch else
                    f"checkpoint-step-{cursor.updates:08d}"
                )
                save_checkpoint(Path(save_dir) / name)

            if stop_requested:
                break

    progress_bar.close()

    if not stop_requested and last_mb != N - 1:
        raise RuntimeError(
            "Dataloader yielded a different number of batches than len(loader)"
        )

    gc.collect()
    torch.cuda.empty_cache()

accelerator.wait_for_everyone()

if accelerator.is_main_process:
    if cfg.get("wandb", False):
        wandb.finish()
    if writer is not None:
        writer.close()
```

### 这段代码解决了什么，尚未证明什么？

解决：

- 双 backward。
- optimizer step 与 scheduler step 的生命周期。
- 恢复后错误地重建 scheduler。
- microbatch 与 optimizer step 的混淆。
- 最后不足 A 个 microbatch 的组。
- 所有 rank 参与保存。
- 明确的完成标记。
- 可以正常停止的 smoke，而不是依赖 Ctrl-C。

尾组修正来自 Accelerate 仍按配置的 A 缩放 loss 这一行为。([raw.githubusercontent.com](https://raw.githubusercontent.com/huggingface/accelerate/main/src/accelerate/accelerator.py))

**没有因此自动证明：**

- 本地 sampler 没有分片问题；
- multi-worker augmentation 中途恢复逐位一致；
- 数据集与噪声 cache 的内容没有变化；
- 所有数值与官方代码逐位一致。

而且这里优化的是**microbatch 目标的平均**。你现有 loss 包含 mask、quantile filtering 等操作，不应声称它一定等价于把所有像素合并成一个大 batch 后重新计算 loss。

保存状态必须由所有 rank 到达，因为 Accelerate 也保存按进程区分的随机状态。([raw.githubusercontent.com](https://raw.githubusercontent.com/huggingface/accelerate/main/src/accelerate/checkpointing.py))

---

## 5.7 一个真正轻量的 CameraHead 测试

新增 `tests/test_camera_contract.py`。它不构造 VPGGT，不加载 DINO，不需要下载权重。

```python
import pytest
import torch

from vpggt.heads.camera_head import CameraHead


def make_case():
    torch.manual_seed(7)
    head = CameraHead(
        dim_in=32,
        trunk_depth=1,
        num_heads=4,
        use_prior_init=False,
    ).eval()

    tokens = [torch.randn(2, 4, 6, 32)]

    prior = torch.zeros(2, 4, 9)
    prior[:, :, 3] = 1.0
    prior[:, :, 7:] = 1.0
    prior[:, 1:, 0] = torch.tensor([1.0, 2.0, 3.0])

    mask = torch.ones(2, 4)
    return head, tokens, prior, mask


def test_empty_prior_preserves_base_computation():
    head, tokens, prior, mask = make_case()

    with torch.no_grad():
        base = head(tokens, num_iterations=4)
        head.use_prior_init = True
        empty = head(
            tokens, num_iterations=4,
            prior_pose_enc=prior,
            prior_mask=torch.zeros_like(mask),
        )

    for a, b in zip(base, empty):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_it0_unchanged_with_prior():
    head, tokens, prior, mask = make_case()

    with torch.no_grad():
        base = head(tokens, num_iterations=4)
        head.use_prior_init = True
        anchored = head(
            tokens, num_iterations=4,
            prior_pose_enc=prior, prior_mask=mask,
        )

    torch.testing.assert_close(
        base[0], anchored[0], rtol=0, atol=0
    )


def test_K_prefix_with_prior():
    head, tokens, prior, mask = make_case()
    head.use_prior_init = True

    with torch.no_grad():
        out4 = head(
            tokens, num_iterations=4,
            prior_pose_enc=prior, prior_mask=mask,
        )
        out2 = head(
            tokens, num_iterations=2,
            prior_pose_enc=prior, prior_mask=mask,
        )

    assert len(out4) == 4
    assert len(out2) == 2
    for a, b in zip(out2, out4[:2]):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


@pytest.mark.parametrize("K", [0, -1, True, 2.5])
def test_reject_invalid_K(K):
    head, tokens, _, _ = make_case()
    with pytest.raises(ValueError):
        head(tokens, num_iterations=K)
```

这验证的是 **head 内部合同**，不等于验证了 VPGGT 与官方 OmniVGGT 的完整等价性。

---

## 5.8 两卡累积与状态保存测试：不用真实数据，不用大模型

新增 `tests/check_accumulation.py`：

```python
import argparse
import copy
from pathlib import Path

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed
from torch.utils.data import DataLoader, TensorDataset

from vpggt.utils.experiment_state import accumulation_group_size


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    A = 4
    accelerator = Accelerator(
        gradient_accumulation_steps=A,
        mixed_precision="no",
    )
    set_seed(7)

    x = torch.arange(22, dtype=torch.float64).reshape(-1, 1) / 10
    y = 2 * x + 0.3
    loader = DataLoader(
        TensorDataset(x, y),
        batch_size=1,
        shuffle=False,
        num_workers=0,
    )

    model = torch.nn.Linear(1, 1).double()
    reference = copy.deepcopy(model).to(accelerator.device)

    optimizer = torch.optim.SGD(model.parameters(), lr=0.05)
    reference_optimizer = torch.optim.SGD(
        reference.parameters(), lr=0.05
    )

    model, optimizer, loader = accelerator.prepare(
        model, optimizer, loader
    )

    schedule = lambda step: 1.0 / (1.0 + 0.1 * step)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, schedule
    )
    reference_scheduler = torch.optim.lr_scheduler.LambdaLR(
        reference_optimizer, schedule
    )
    accelerator.register_for_checkpointing(scheduler)

    N = len(loader)
    xs, ys = [], []

    for mb, (xb, yb) in enumerate(loader):
        q = accumulation_group_size(N, mb, A)
        xs.append(xb)
        ys.append(yb)

        with accelerator.accumulate(model):
            loss = (model(xb) - yb).square().mean()
            accelerator.backward(loss * (A / q))
            optimizer.step()
            if accelerator.sync_gradients:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        if accelerator.sync_gradients:
            all_x = accelerator.gather(torch.cat(xs))
            all_y = accelerator.gather(torch.cat(ys))

            reference_optimizer.zero_grad(set_to_none=True)
            ref_loss = (reference(all_x) - all_y).square().mean()
            ref_loss.backward()
            reference_optimizer.step()
            reference_scheduler.step()

            for actual, expected in zip(
                accelerator.unwrap_model(model).parameters(),
                reference.parameters(),
            ):
                torch.testing.assert_close(
                    actual, expected, rtol=1e-10, atol=1e-10
                )

            assert (
                scheduler.last_epoch
                == reference_scheduler.last_epoch
            )
            xs, ys = [], []

    out = Path(args.out)
    already_exists = accelerator.reduce(
        torch.tensor(
            int(out.exists()), device=accelerator.device
        ),
        reduction="sum",
    )
    if int(already_exists.item()):
        raise FileExistsError(out)

    snapshot = copy.deepcopy(
        accelerator.unwrap_model(model).state_dict()
    )
    saved_lr = optimizer.param_groups[0]["lr"]
    saved_scheduler_epoch = scheduler.last_epoch

    accelerator.save_state(str(out))
    accelerator.wait_for_everyone()

    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1)

    scheduler.step()
    accelerator.load_state(str(out))

    for key, value in accelerator.unwrap_model(model).state_dict().items():
        torch.testing.assert_close(
            value, snapshot[key], rtol=0, atol=0
        )

    assert optimizer.param_groups[0]["lr"] == saved_lr
    assert scheduler.last_epoch == saved_scheduler_epoch

    accelerator.wait_for_everyone()
    accelerator.print(
        f"PASS: accumulation including tail; scheduler; state save/load. "
        f"world_size={accelerator.num_processes}, local_batches={N}. "
        "This does NOT test real-dataset restart equivalence."
    )


if __name__ == "__main__":
    main()
```

两卡运行时，22 个单样本 batch 会产生每卡 11 个 microbatch，最后一组只有 3 个，正好测试尾组。

---

## 六、评测先做一个可信的最小版本，不急着生成七张表

### 6.1 RTA 的有效性必须只由 GT 决定

建议区分：

- GT 平移方向未定义：`NaN`，不进入 RTA 分母。
- GT 有有效平移，而预测坍缩或失败：`inf`，**进入分母并计为失败**。

因此，汇总时不能用：

```python
valid = np.isfinite(tra)
```

而应在保证 sentinel 语义后使用：

```python
valid_gt_translation = ~np.isnan(tra)
```

最小汇总函数可以替换为：

```python
def summarize(rot, tra):
    rot = np.asarray(rot, dtype=np.float64)
    tra = np.asarray(tra, dtype=np.float64)

    if rot.shape != tra.shape or rot.ndim != 1:
        raise ValueError("Expected matching 1-D error arrays")
    if np.isnan(rot).any():
        raise ValueError(
            "Rotation prediction failures must be encoded as inf, not nan"
        )

    valid_t = ~np.isnan(tra)
    result = {
        "n_pairs": int(rot.size),
        "n_pairs_tra": int(valid_t.sum()),
    }

    for threshold in (2, 5, 15):
        result[f"RRA{threshold}"] = (
            float(100 * np.mean(rot < threshold))
            if rot.size else float("nan")
        )
        result[f"RTA{threshold}"] = (
            float(100 * np.mean(tra[valid_t] < threshold))
            if valid_t.any() else float("nan")
        )

    for threshold in (15, 30):
        if valid_t.any():
            errors = np.maximum(rot[valid_t], tra[valid_t])
            grid = np.arange(1, threshold + 1)
            result[f"AUC{threshold}"] = float(
                100 * np.mean(errors[:, None] < grid[None, :])
            )
        else:
            result[f"AUC{threshold}"] = float("nan")

    return result
```

这里刻意保留你当前的 **1° 网格 AUC**，不把它偷偷改成另一种积分定义。

相应地：

- RRA 汇总按旋转有效对数量加权。
- RTA/AUC 汇总按相应有效对数量加权。
- AA/AU/UU 表只放真正按 pair 分桶的指标。
- 预测失败不能通过跳过场景或像素悄悄消失。

**不要把任意 1% 基线过滤作为“bug fix”混入本轮。**若以后采用，应单独定义、做敏感性分析并修改 protocol ID。

### 6.2 先存下足够重新评分的相机结果

每个 window/condition 至少保存：

```text
canonical scene ID
实际 frame ID，而不只是 list index
先验来源、版本或噪声种子
camera/depth prior indices
GT c2w
实际输入 prior c2w
每个 IT 的预测 c2w 或 pose encoding
checkpoint SHA256
代码版本与 protocol ID
失败状态
```

这些相机数组很小。存下它们以后，修改 RTA/AUC 汇总规则、画阈值曲线、检查不同 K，不必重跑整个 backbone。

建议 `.npz` 保存数值数组，JSON 保存 metadata；避免用 object-array pickle 装整包字典。

### 6.3 Manifest 要固定的是身份，不只是 RNG

稳定地址应像：

```text
tartanair_v2/OldTownNight/Hard/P000
```

而不是：

```text
/root/autodl-tmp/.../P000
```

更不能使用本次遍历的 `scene_index`。

正式评测应固定：

- 场景集合；
- 每个场景实际帧号；
- 先验 realization；
- eligibility 条件。

全域表、per-env 表、strata 和 GLB 都是同一批记录的不同视图，**不要重新各跑一遍并重新抽窗口**。

当前全域 `max_scenes=100`、各环境又分别 `max_scenes=100`，即使 seed 修复了，场景集合仍可能不同。

### 6.4 暂时不要依赖旧 `make_tables.py` 得到最终主表

`--pin` 只解决 checkpoint 选择的一部分。正式的记录身份至少应包含：

```text
checkpoint + base checkpoint
model flags
train run / eval seed
protocol / manifest
camera prior kind + profile/spec + severity
actual coverage + depth coverage
K + preprocessing/precision settings
row type
```

**pilot 可以先读逐条件 CSV 和原始窗口记录。**不需要等七张复杂表全部重写完才开始训练，但不能用旧表格脚本的静默覆盖结果支持论文结论。

---

## 七、噪声与数据：先验证你实际训练时看到了什么

这里最重要的一点容易被长篇架构讨论掩盖：

> **你的训练 sampler 选的是排名靠前的视图集合，并且允许重复；它不等于连续 24 帧时间窗。**

因此，只验证 `frames=10,stride=3` 的时间窗，不能证明实际训练中的 priors 位于你声称的 light-noise regime。

在正式两次训练前，从实际 dataloader 抽取一批样本，记录：

- 每个样本的 S；
- 不重复帧数量；
- 最大时间跨度；
- GT 基线；
- 实际 noisy prior 的 RRA/RTA；
- clean/noisy 源比例；
- camera/depth 先验为空的比例。

这比现在新增一种 adapter 更重要。

### 噪声描述的边界

本轮可以保留当前 pose-level surrogate，但应准确描述：

- roll/pitch 每步增量累积，并没有实现长期 gravity-bounded tilt；
- `vel_bias*dt` 是速度偏差型短窗 surrogate，不是完整加速度偏置双积分；
- mean camera-up 是姿态方向集中度启发式，不是重力可观测性的测试；
- `iid` tracker 分支不使用该重力轴估计；
- `acc_nograv_body`、GT 初始姿态和初始速度构成理想化条件。

标准 IMU 传播包含比力与重力项；噪声密度到离散样本的转换也需要明确采样约定。([docs.openvins.com](https://docs.openvins.com/propagation.html))

**可以在这些明确条件下研究 PRC；没有必要为了开始 pilot 先实现完整 INS。**但 measurement-level IMU 正式行必须先检查实际时间戳和积分输出时刻，而不能仅依靠注释中的精度数字。

---

## 八、其他原问题的裁决

### 8.1 C4 与 dense

仍然暂存，不恢复。

- noisy conditioning 比 none 好，不能证明 head-only prior fusion 不会更好。
- 禁用 OmniVGGT 的 pose 输入，不等于恢复官方 VGGT。
- 预算受限的 dense 探针失败，不足以证明整个设计类别失败。

Fig. 2 如果保留，应该明确区分：

1. learned representation conditioning；
2. explicit output-state residual parameterization。

不要把 GeoAdapter 的加法注入直接等同于先验到输出的 identity mapping。

### 8.2 VGGT baseline

VGGT 只跑纯视觉主 baseline。

你当前的 `ZeroAggregator` 在 VGGT 权重下可能留下随机初始化的 `depth_patch_embed`，因此不能直接跑完整 depth-prior suite 后仍标成“VGGT”。

官方 HF 文件名是 `model.pt`。建议保留文件名，下载到：

```text
checkpoints/VGGT-1B/model.pt
```

然后让脚本使用这个实际路径，不再混用 `VGGT-1B.pt`。([huggingface.co](https://huggingface.co/facebook/VGGT-1B/tree/main))

没有证据，不推测其他团队 cherry-pick。用一致协议同时报告 VGGT-none 和 OmniVGGT-none 即可。

### 8.3 VGGT‑Ω

截至 **2026 年 9 月 5 日**，官方仓库仍显示 **2026 年 8 月 18 日**的公告：released 1B 的祖先 checkpoint 可能存在 benchmark contamination，受影响的是公告所指 Table 1/2 的相关成绩，调查期间不应依赖这些成绩。不要把公告扩大成整个工作无效。([github.com](https://github.com/facebookresearch/vggt-omega))

它的 camera head 确实采用单次预测，但论文也指出原 VGGT 的 iterative refinement 可以带来进一步精度收益，所以它不能替我们决定 K。([arxiv.org](https://arxiv.org/html/2605.15195v1))

没有其权重：

- 不阻止 C1/C2 的内部控制实验。
- 限制跨 backbone 泛化和 SOTA 主张。
- 当前 PRC 依赖 IT0 与后续 refinement，不能声称原样即插即用到单次 head。

### 8.4 W&B

采用现有手动管理方式即可：

```python
wandb = True
wandb_entity = "vpggt"
wandb_project = "vpggt"
```

`setup_wandb` 从 cfg 读取，并打印实际 `run.url/entity/project`。W&B 的 entity 是用户或 team，不是上层 organization。([docs.wandb.ai](https://docs.wandb.ai/models/ref/python/functions/init))

既然使用手动 `wandb.init/log`，就先删除未初始化 tracker 的 `accelerator.log` 调用，避免两套管理混在一起。

评测应使用独立 eval run，通过 checkpoint hash 和 evaluation ID 关联训练；可以上传 scalar、Table 和 artifact，不必限制为只上传 CSV。

### 8.5 Legacy

可以归档，但：

- 不使用 `git tag -f` 覆盖旧历史标记。
- 不把所有 `rm -rf` 简单文本替换成 `mv`；命令参数和目标路径需要重新组织。
- 先 dry-run，随后移动到唯一时间戳目录。
- 原路径的 Git 删除由审查后的 `git add -u` 记录。
- `.gitignore` 不自动保证所有递归扫描、pytest 或代码上传都会忽略该目录，需要分别排除。

保存旧代码不是问题。**把已经看过的评测结果当成从未看过，才是问题。**

---

# 九、现在具体做什么：从小到大启动，不再一口气跑完整 suite

## 第一步：保存当前实际状态，收集本地实现

先不要重新贴全部历史。保存实际 diff，并记录环境：

```bash
# 在包含 train_vpggt.py 的仓库根目录执行
mkdir -p outputs/audit

git status --short > outputs/audit/git-status.txt
git diff --binary > outputs/audit/working-tree.patch

python - <<'PY' > outputs/audit/environment.txt
import sys
import torch
import accelerate
import numpy
import scipy

print("python:", sys.version)
print("torch:", torch.__version__)
print("accelerate:", accelerate.__version__)
print("numpy:", numpy.__version__)
print("scipy:", scipy.__version__)
print("cuda runtime:", torch.version.cuda)
print("gpu count:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    print(i, torch.cuda.get_device_name(i))
PY

bash vpggt/scripts/inventory.sh > outputs/audit/inventory.txt
```

不要凭空升级全部依赖；先固定当前环境。

## 第二步：应用最小补丁，跑无大模型验收

```bash
PYTHONPATH=. python -m pytest \
  tests/test_camera_contract.py -q
```

然后两卡小模型测试：

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0,1 \
accelerate launch \
  --multi_gpu --num_processes 2 --mixed_precision no \
  tests/check_accumulation.py \
  --out outputs/runtime-check-$(date -u +%Y%m%dT%H%M%SZ)
```

**这一步通过，再进入真实数据 smoke。**不要把 `skipped` 当作 GPU 验收通过。

## 第三步：确定 split，构建和验证 cache

本地 split 未定稿前，不要调用当前仍含空 `TEST_*` 的脚本后就宣布有 held-out test。

构建缓存时显式传：

```bash
python vpggt/datasets/tartanair_v1.py \
  --build \
  --root datasets/splits/tartanair_v1_train \
  --ann datasets/annotations/tartanair_v1_train
```

其他域同理。

随后生成 noise cache，并保存：

- 注释 cache 的 hash；
- profile 常数；
- noise 代码版本；
- fps；
- seed；
- versions；
- 序列对应关系。

数据冻结后再启动训练，训练过程中不要覆盖重建同一套 cache。

## 第四步：真实数据 C1/C2 各跑 200 个 optimizer updates

新增：

```python
# configs/smoke_C1_runtime.py
exec(open("configs/abl_C1_omnivggt_noisy.py").read())
exp_name = "smoke-C1-runtime"
stop_after_updates = 200
checkpointing_steps = 100
```

```python
# configs/smoke_C2_runtime.py
exec(open("configs/abl_C2_prc_full.py").read())
exp_name = "smoke-C2-runtime"
stop_after_updates = 200
checkpointing_steps = 100
```

启动：

```bash
PYTHONPATH=. CUDA_VISIBLE_DEVICES=0,1 \
accelerate launch \
  --multi_gpu --num_processes 2 --mixed_precision bf16 \
  train_vpggt.py --config configs/smoke_C1_runtime.py

PYTHONPATH=. CUDA_VISIBLE_DEVICES=0,1 \
accelerate launch \
  --multi_gpu --num_processes 2 --mixed_precision bf16 \
  train_vpggt.py --config configs/smoke_C2_runtime.py
```

这两个 smoke：

- 不替代正式 C1/C2。
- 不修改正式计划的 scheduler 总步数。
- 不用 200 步结果判定哪种架构更好。
- 主要检查输入形状、梯度、checkpoint、吞吐和数值稳定性。

**尤其你有 500 warm-up steps，200 步仍在 warm-up 内。**不要因它尚未显著改进而放弃 PRC，也不要因偶然提高就宣布成功。

## 第五步：小型 problem eval，再进入正式训练

先在明确的 development 场景集合上跑：

- OmniVGGT none；
- OmniVGGT GT；
- zero-training PRC GT；
- 两者相同 realization 的 noisy prior；
- IMU 时间对齐验收后，再加 IMU。

先保存全部 camera iteration 和输入 prior，确认：

- none/GT/noisy 使用相同图像窗口；
- prior row 在两个方法之间一致；
- IT0 等价关系符合预期；
- GT 零基线对没有被计入正确平移方向；
- 输入形状和数值范围正确。

然后才放行正式 C1/C2。

**不需要等论文排版、GLB 展示和七张表全部完成。**但正式训练之前，应明确实际 sampler、数据分布、初始化和训练控制没有待决的高风险问题。

两张 GPU 被训练独占时，不要再把评测塞进 GPU 1。CPU 数据检查和论文修改可以并行。

---

## 十、结果回来后怎样决定下一步

| 观察 | 下一步 |
|---|---|
| C2 在精确和 noisy priors 下都优于 C1，none/depth 没有明显回退 | 优先复跑主对照，再做 S |
| C1/C2 都改进，但 C2 没有可靠额外收益 | 让结论偏向 formulation，不为维护 PRC 叙事而堆模块 |
| C2 精确先验很好，noisy 情况低于 C1/输入 prior | 先检查实际噪声分布、gauge 和 residual；再考虑 K 或新息条件化 |
| 两者 none 行显著下降 | 优先检查领域适配遗忘、LR、数据混合与缺失先验比例 |
| gauge 经常坍缩或极大 | 先修几何/数值问题，不先加 learned gate |
| K=2 精度相近而明显更快 | 值得作为部署点；是否训练 K=2 是另一个受控实验 |
| S 的归一化尺度目标能拟合，但 metric 几何仍差 | 检查预测自身尺度偏差和多 head 一致性，不自动归因于 token 不够 |

few-shot 和更强的“foundation model”主张，放在这些结果之后。没有 support/query 分离的适配实验，就写潜在用途，而不是已验证能力。

---

## 十一、你下一条发这些就够了

### 先发，决定能否放行真实数据训练

1. `outputs/audit/environment.txt`
2. `outputs/audit/inventory.txt`
3. 实际 `git diff`，不要再贴多份不同版本的整包回复。
4. 本地：
   - `vpggt/datasets/__init__.py`
   - `vpggt/datasets/base/easy_dataset.py`
   - `vpggt/datasets/base/batched_sampler.py`
   - `vpggt/datasets/base/base_stereo_view_dataset.py`
5. CameraHead pytest 输出。
6. 两卡 accumulation/save-load 测试输出。

### smoke 后发

- 实际 `B,S,H,W` 和图像数值范围；
- 全部 optimizer group 与 trainable count；
- `local_microbatches / updates_per_epoch / planned_updates / K_train`；
- 前几步和第 100、200 步的 loss、LR、gradient norm；
- 每张卡显存峰值和 optimizer updates/s；
- checkpoint 文件列表、`progress.json`；
- C1/C2 前若干样本的帧 ID、先验源和 coverage 记录。

### 正式评测后发

优先发**逐窗口原始记录和完整实验身份**，再发汇总表。仅给一张最终平均表，不足以区分：

- 模型真正改进；
- 少数场景贡献；
- 无效样本被过滤；
- 窗口或先验 realization 不一致；
- 不同 checkpoint 被混到一起。

---

**最终判断：你的研究主线值得继续，但下一步最有价值的产物不是另一篇宏大的架构说明，而是第一组训练与评测都能追溯的 C1/C2 结果。**

我们保留直觉和 taste 来决定候选，保留数学来约束说法，保留小测试来检查实现，再让开发集实验推动迭代、让独立测试检验结论。**现在按上述小步顺序启动；不需要先造一个更复杂的网络。**

*Thinking...*

> **Evaluating citation needs**
> 
> I'm thinking about how to approach user requests that involve web sources. It seems I shouldn't provide raw data unless the user specifically asks for links. Maybe citations are needed for external content, but I should keep it clear and consistent. If the user doesn't request links directly, I should still ensure that my references are reliable and well-cited. That way, I can maintain trust while providing useful information.
> 
> **Analyzing bootstrap scenes**
> 
> I'm considering that bootstrap scenes aren't able to estimate the training algorithm's random variability when using a fixed checkpoint. It seems there's uncertainty with the evaluation seed. I'd like to include a clean probability formula from the same source to ensure accurate results. I should also look into generating a full file version 1 to 4 with common independent seeding streams for the configuration settings. This approach could help clarify the situation.
> 
> **Evaluating sampling and noise contribution**
> 
> In the original `_get_views`, after making a choice, if there's a noise source, I sample an integer; otherwise, I don’t. This affects cropping. If C1 and C2 both draw from the same source, they get the same sample — that's good. However, if C0 differs, the noise contribution could vary due to augmentation differences, not strict pairing. Still, C0 is expected to match the independent distribution but aligns with the intended desire.
> 
> **Considering module usage**
> 
> I’m pondering the necessity of a full module before a pilot, especially if "disable_metric" is involved. It seems important to reflect on the user’s original statement, “GPT觉得我们实现就是好的 start,” which suggests there's a correct path but isn't unconditional. I'm noting that there are no experiments yet, so I want to ensure I’m approaching this thoughtfully. It’s crucial to fully understand the user’s goal here!
> 
> **Sanitizing inputs for validation**
> 
> I’m working with a vectorized valid mask defined by `m = (mask>0)&isfinite(depth)&(depth>0)`. If the output is zero and the input mask has invalid values, that suggests an issue with depth being zero. So, I need to sanitize both depth and mask before making a selection. Also, the `valid_mask` code is passed from a safe stage, so I could verify it and raise an error if there are invalid masked values. It's important to ensure everything is correct!
> 
> **Evaluating function parameters**
> 
> I’m considering the differences between inconsistent and silencedefuse. The clean function should return both depth and mask, and I need to make sure the mask normalizes to ensure positive and finite input. If there's no index in the forward training, I should ensure that I can handle that situation correctly during inference, maybe by substituting zeros for missing inputs without incurring large costs. I need to be really careful about this!
> 
> **Addressing camera priors and tensor handling**
> 
> I’m trying to figure out the issue with missing camera priors in CLI. The input rejection points to `camera_prior_index`, which doesn’t support tensor truths. I’ll need a helper to handle Torch's behavior after converting lists to numpy arrays. I must ensure tensor inputs are handled properly, especially when checking duplicates and ranges. There are complications with dimensions for unbatched probabilities—it’s crucial that frame0 is valid. I need to navigate these tensor requirements carefully!
> 
> **Clarifying aggregator behavior and model loading**
> 
> I’m looking at the aggregator behavior and need to clarify that setting "no grad" doesn’t automatically freeze the head; I need to explicitly set that to false. Regarding DINO, I wonder if the hub is downloading models every time I run a forward pass—maybe that adds unnecessary overhead. It might be better to preload later. Also, I’m checking that local normalization tests return shapes as expected and need to be careful with git commands to avoid pushing any accidental credentials.
> 
> **Evaluating data sampling strategy**
> 
> I’m considering the data sampler audit file request before a formal launch. I can execute a smoke test using single GPU without sharding risk, then test with two GPUs. I'll ensure to use an audit logger for no duplicates, focusing on the first 100 unique records. It’s crucial to compare this against a planned global list and avoid blindly selecting images to manage expected overlaps and legitimate duplicates effectively.
> 
> **Exploring bootstrap methods**
> 
> I'm thinking about how to apply bootstrap methods in a clustered statistics environment. The idea is about figuring out how trajectories relate in independent scenes and approximating them. I wonder if I can use within-domain random sampling for clustering. It seems crucial to consider multi-environment usage, especially if I have enough domains to work with. Otherwise, I might only be left with arbitrary scenarios, and I need to think about how to manage duplicate windows in the group.