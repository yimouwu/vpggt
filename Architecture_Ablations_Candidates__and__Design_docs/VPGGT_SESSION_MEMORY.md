下面是一份可直接保存为 **`VPGGT_SESSION_MEMORY.md`** 的交接记录。它按“**当前决定—实现状态—未解决问题—历史依据—下一步**”组织，尽量避免新窗口把旧方案、旧数字或尚未执行的补丁误当成当前事实。

**重要边界：**这份记录总结了本窗口可见的有效上下文，但不能替代最新源代码的逐字快照，也不能证明任何未提供日志的程序已经运行通过。为满足你“未修改处保持原样、注释和空行也尽量不动”的要求，换窗口时应同时提供**这份 Memory + 最新代码文件或压缩包**。

---

# VPGGT / Deep Prior Learning：完整 Session Memory

**整理日期：2026 年 9 月 8 日**

## 0. 新窗口首先必须知道的事情

### 0.1 项目和用户

用户正在研究：

> **Deep Prior Learning for Embodied Scene Reconstruction and Tracking**

模型名称：

> **VPGGT：Vision-Prior Geometry Grounded Transformer**

当前直接基于：

> **OmniVGGT 的开源代码和 released checkpoint**

OmniVGGT 又继承 VGGT 的视觉几何架构。

论文计划面向 **ICLR 2027**。作者草稿包含：

- Yimou Wu
- Jiaxin Guo
- Yun-hui Liu
- Zheng Li
- 单位：The Chinese University of Hong Kong
- 后两位在草稿中作为通讯作者

这些是用户提供的项目信息，不需要在下一轮反复询问。

### 0.2 对话中的协作角色标签

用户把当前独立审计助手称为 **GPT-6-Astra**，其他参与者标签包括：

- Claude-Opus-5
- Claude-Fable-5
- GPT-5.6-Sol
- Claude-Fable-5.1

历史记录中有大量其他助手回答的转贴，包括 Fable‑5.2、5.3、5.4、5.5，以及 GPT 的独立审计。

**这些标签不意味着任何回答已经被验证。不要以“另一位 AI 说已经通过”为依据放行代码。**

### 0.3 当前最高优先级

**先完成 Stage 1 的可信实验，不做 Scale，不继续扩张架构。**

当前主线：

1. 修复明确的代码合并错误。
2. 保持 OmniVGGT 原版结构和训练配方尽可能不变。
3. 建立可运行、可解释的 baseline / C1 / C2 对照。
4. 保存训练日志、checkpoint、逐窗口评测和 GLB。
5. 用户回贴结果后，再分析并决定下一步。
6. Stage 1 明确后，再研究 Stage 2 的尺度模块。

### 0.4 信息优先级

出现冲突时，采用以下优先级：

1. **用户新上传的实际文件、实际运行日志。**
2. 本 Memory 中明确标注的“当前决定”。
3. 最近一次提供的补丁方案。
4. 更早的设计草案和旧实验数字。
5. 其他助手的解释性推断。

尤其注意：

> **最近一次给出的完整代码也是“待落地、待测试的交付草案”，不是已经执行成功的状态。**

---

# 1. 用户明确的工作方式和代码要求

这是整个合作中非常重要的上下文。

## 1.1 必须基于原版修改，不要重新设计整套工程

用户反复强调：

- 以其贴出的 **OmniVGGT 原版文件**为基线。
- 不需要修改的部分保持不动。
- 尽可能保留原来的：
  - 函数结构；
  - 章节分隔；
  - 注释；
  - 空行；
  - 缩进；
  - 本地日志；
  - print / logger；
  - 可视化；
  - checkpoint 保存。
- **不要为了“更现代”“更统一”“更短”重写整个训练框架。**
- 不要把 400 多行的原训练脚本压成一百多行，并声称只是小修。
- 代码 compact 指的是**职责清楚、修改必要、读起来专业简洁**，不是把多条语句挤在一行。

## 1.2 交付代码的格式要求

- 修改多：给出完整可复制文件。
- 修改少：给出明确的局部替换块。
- 局部替换必须说明：
  - 文件；
  - 函数；
  - 搜索定位文字；
  - 从哪里替换到哪里；
  - 完整上下文。
- 不要给：
  ```python
  ...
  # 原来的代码保持
  ```
  这类让用户无法准确合并的补丁。
- 修改行旁边加标记，例如：
  - `[PRC]`
  - `[K]`
  - `[FIX]`
  - `[LOG]`
  - `[VIS]`
- 新增或整体替换块可用 `begin/end` 标注。
- 不要无依据承诺“未标注的所有字节都与上游完全一致”；实际源文件对照才是依据。

## 1.3 用户不希望继续扩张防御性检查和诊断框架

用户不认可为了内部固定配置不断添加：

- K 类型检查；
- 通用参数验证框架；
- 复杂数据集递归遍历；
- 大量可有可无的 flag；
- 新的训练基础设施。

当前态度：

- **CameraHead 不增加 K 类型检查。**
- 已有的先验索引检查可以保留，但不继续扩写。
- 必要约束可以写进文档。
- 但是明确会造成错误实验的地方仍然需要修复，不能因为“不属于架构贡献”就忽略。

## 1.4 研究原则

用户希望：

- 第一性原理；
- 专业学术判断；
- 简洁、优雅、可扩展；
- 用直觉和 taste 提出候选；
- 训练、评测、分析、再迭代；
- 不要求一次正确，但最终必须有实践证据。

合作时应将其落实成：

> 直觉提出假设，代码和数学明确实现，开发集支持迭代，独立测试检验结论。

不要用宏大的“哲学科学文明智能”措辞替代具体实验设计，也不要为了迎合用户宣称当前方案已经“最优”“完美”“开创新范式”。

---

# 2. 当前研究问题与核心 Insight

## 2.1 问题 A：Noisy Prior Formulation

真实具身系统提供的几何输入通常不是 GT：

- IMU / odometry 提供有漂移的位姿；
- wheel odometry 有尺度偏差和运动相关误差；
- EM / optical tracker 有定位噪声；
- 深度传感器也不是 GT。

当前 Stage 1 的研究重点是：

> **训练和评测使用不完整、带噪声的 pose priors，而 GT 始终作为监督。**

当前深度先验仍使用 clean GT，属于明确的理想化条件。

**Stage 1 并没有实现 raw-depth 的 Deep Prior Learning。**

## 2.2 问题 B：Prior Dilution

历史观察：

- 将非常准确甚至 exact 的位姿先验送入 prior-conditioned 模型，最终输出仍可能低于先验本身。
- 某些 noisy 先验比视觉预测好，但融合输出仍低于先验。
- 更差的先验又可能把视觉预测拖坏。

操作性问题：

> 模型是否能利用先验，而不是在不必要时把好先验变差，或把坏先验的误差继承到输出？

## 2.3 三种经验 regime

历史讨论采用：

1. **prior ≫ vision**：输出未充分达到先验质量，称为 dilution 现象。
2. **prior ≈ vision**：可能出现融合增益。
3. **prior ≪ vision**：可能出现噪声继承或负迁移。

这只是经验描述，不是定律。

横轴更适合用：

> **先验自身的实测质量，例如 prior RTA@5**

而不是只用噪声生成参数 `level`。

原因：同一 level 在不同轨迹速度、基线、窗口和场景中对应的实际位姿误差不同。

## 2.4 不应过度归因

不能仅凭输出分数推导：

- token 中的信息一定不可逆丢失；
- head 一定看不到视觉与先验的不一致；
- 表征空间注入只能学到常数信任；
- 缺少 identity path 是唯一原因；
- 更多注入次数在原理上不可能有效。

这些是可能的解释，不是当前实验已经证明的事实。

**C1/C2 的价值首先是检验 PRC 是否有效，不是自动证明全部内部机制解释。**

---

# 3. 当前实验候选：Stage 1

| ID | 结构 | 训练 pose prior | 目的 |
|---|---|---|---|
| released OmniVGGT | 官方结构、官方权重 | 不新增训练 | 现成 prior-conditioned baseline |
| VGGT-1B | 纯视觉 baseline | 不新增训练 | 补充 vision-only 参照 |
| A1 | released OmniVGGT + PRC | 零训练 | 检验直接加 PRC 的行为 |
| **C0** | OmniVGGT 结构，PRC off | clean source，dropout 保持 | 控制新增数据和额外训练预算 |
| **C1** | OmniVGGT 结构，PRC off | clean/noisy source mixture | 测 noisy-prior training |
| **C2** | OmniVGGT conditioning + PRC | 与 C1 相同 | 测 PRC 在同一 noisy 配方下的贡献 |
| C2-K2 | 与 C2 相同，训练 K=2 | 与 C2 相同 | 可选，目前不自动启动 |

## 3.1 为什么加入 C0

比较：

```text
released OmniVGGT → C1
```

同时改变了：

- 数据域；
- 训练预算；
- noisy formulation。

所以不能把全部提升归因于 noisy formulation。

C0/C1 控制结构、数据和预算，只改变 prior source distribution。

**如果预算不够可以先跑 C1/C2，但“noisy formulation 的独立贡献”应收窄。**

## 3.2 当前不恢复的候选

### Dense Adaptive Injection

旧名出现过：

- A4
- C3
- dense adaptive injection
- `use_global_inject`

旧方案：

- 在 OmniVGGT 原有注入之外，再在 global attention 之后追加 pose prior 注入；
- 为下一次 frame attention 再提供先验；
- 约 23 个额外 encoder–adapter 对；
- 约 24M 参数。

当前：

- 不进入主线；
- 不恢复 flag；
- 保留历史归档；
- 旧探针负结果不足以宣称整个方案不行；
- 不因为需要“看起来做了很多消融”而放进论文。

### C4 / PRC-only

旧方案：

- 关闭 pose-prior token injection；
- pose prior 只进入 head 的 PRC；
- depth 路径可能保留。

当前：

- 搁置；
- 不作为默认候选；
- 不能写成已经被反驳。

重要纠正：

> 关闭 OmniVGGT 的 pose 输入通路，不等于官方 VGGT + PRC。

因为：

- 预训练权重不同；
- depth 路径可能不同；
- learned adapter bias / placeholder 仍可能存在。

### Gates / tether / A2

历史曾讨论：

- static anchor gate；
- input-dependent gate；
- innovation-conditioned gate；
- tether 用零值参数项保证 backward；
- A2：向 adaLN 增加当前状态与 prior 的差值。

当前：

- gate / tether 已退出主线；
- 不恢复；
- A2 只作为历史备选，不是已决定要实现的模块；
- “A2 是唯一有理论地位的加法”是过强说法，不能沿用。

---

# 4. 两阶段计划

## 4.1 Stage 1：当前唯一实现重点

研究：

- Prior Dilution；
- Noisy Prior Formulation；
- C0/C1/C2；
- 完整/部分先验覆盖；
- 位姿精度与深度表现；
- 训练和评测可靠性。

**不实现 metric scale 模块。**

## 4.2 Stage 2：在 Stage 1 选定模型上研究尺度

用户偏好：

> dedicated scale token + scale head

可能需要：

- 在 prior 归一化时保留被除掉的度量尺度因子；
- 将其 log 值作为输入通道；
- 有度量 prior 时使用这些信息；
- 没有度量 prior 时根据视觉/几何线索预测；
- 和闭式尺度对齐基线比较。

但：

- 专用 scale token 目前是候选，不是已被证明的最优结构；
- 不要现在把最终架构写死；
- Stage 2 改变 backbone 后，必须重新评测完整系统的 Stage 1 指标。

## 4.3 关于 minimum-bias 的重要纠正

用户强调 VGGT 的 minimal-bias 思路，并不喜欢 camera+register pooling 的 ScaleHead。

尊重这一设计偏好，但不能说：

> VGGT 的原则规定“一种输出必须有一种专用 token”。

更准确的是：

- VGGT 强调较少的 3D inductive biases；
- 它的不同 head 读取不同表示；
- 专用 token 与 pooling 都可以作为设计；
- 应由对照实验选择。

register 不直接被输出 head 读取，也不意味着它不受 loss 的间接训练：attention 会使它影响其他 token。

---

# 5. 项目目录与路径约定

项目根目录是包含：

```text
train_vpggt.py
train_utils.py
configs/
eval/
vpggt/
```

的目录。

用户曾使用：

```text
/root/autodl-tmp/vpggt
```

有效相对路径：

```text
vpggt/models/vpggt.py
vpggt/models/vpggt_aggregator.py
vpggt/models/aggregator.py

vpggt/heads/camera_head.py
vpggt/heads/dpt_head.py
vpggt/heads/head_act.py
vpggt/heads/utils.py

vpggt/loss.py

vpggt/datasets/embodied.py
vpggt/datasets/__init__.py
vpggt/datasets/utils/sensor_noise.py
vpggt/datasets/utils/imu_dr.py

vpggt/scripts/*.py
vpggt/scripts/*.sh

eval/eval_prior_pose.py
eval/make_tables.py
eval/export_prior_glb.py
```

用户粘贴的：

```text
vpggt/vpggt/heads/camera_head.py
```

通常是把“仓库目录名 + 包目录名”都写出来了。

**不要在已经进入项目根目录后，再给出错误的双 `vpggt/vpggt/` 相对路径。**

---

# 6. 基线架构：哪些必须保持

## 6.1 Aggregator

默认：

- 输入图像宽度配置 518；
- patch size 14；
- embedding dimension 1024；
- DINOv2 ViT-L/14 register 编码器；
- 24 个 alternating-attention stage；
- 每 stage：
  1. frame attention；
  2. global attention。
- 每帧：
  - 1 个 camera token；
  - 4 个 register token；
  - patch tokens。
- 输出每层 frame/global 特征拼接；
- 拼接维度为 2048。

注意：aggregator 的 register tokens 和 DINO 图像编码器内部的 register tokens 不要混为一谈。

## 6.2 OmniVGGT pose-prior 注入

相机编码：

```text
absT_quaR_FoV
```

9 维：

```text
translation 3 + quaternion 4 + FoV 2
```

先验处理：

1. 选中 camera prior 帧；
2. 相对于选中集合的首帧归一化；
3. 平移除以平均参考基线；
4. 编码成 9 维；
5. 通过 layer-specific pose embedding；
6. 通过 adapter；
7. 加入 camera token。

默认注入位置：

- AA blocks 前一次；
- 每个 frame attention block 之后、global attention 之前一次；
- 默认 24 stages 下总计 25 组。

**本轮保持这条 conditioning 路径，不增加注入密度。**

## 6.3 Depth prior 注入

- depth 输入通常为 `[B,S,H,W,1]`；
- mask 为 `[B,S,H,W]`；
- 对选中深度帧的有效像素归一化；
- depth + mask 两通道进入 `depth_patch_embed`；
- 加到 patch tokens；
- 无输入帧使用 learned depth placeholder。

重要：

> `depth_patch_embed` 不是像 camera adapter 那样零初始化。

所以将纯 VGGT checkpoint 装进 ZeroAggregator 后，不能给它 depth priors 再把结果叫“纯 VGGT baseline”。

## 6.4 输出 heads

- `CameraHead`：迭代预测 9 维相机编码；
- `DepthHead`：DPT，输出 depth / depth_conf；
- `PointHead`：DPT，输出 world_points / world_points_conf。

默认配置：

```python
point_head:
    output_dim=4
    activation="inv_log"
    conf_activation="expp1"

depth_head:
    output_dim=2
    activation="exp"
    conf_activation="expp1"
```

当前没有：

- camera covariance；
- Kalman gain；
- 显式 pose confidence head；
- 流式状态；
- point tracking head 的实际研究实现。

---

# 7. PRC 的实际机制

## 7.1 当前采用的最初 PRC

输入：

```python
prior_pose_enc: [B,S,9]
prior_mask: [B,S]
```

camera head 流程：

1. IT0 按原始 head 运行。
2. 将 IT0 激活后的输出加入 `pose_enc_list`。
3. 用 IT0 平移范数估计 prior → model 的 gauge 比例。
4. 已锚定帧的运行状态换成 gauge-aligned prior。
5. 未锚定帧保留 IT0 运行状态。
6. 状态 detach。
7. IT1 到 IT(K−1) 使用原本共享的 refinement operator。

默认公式：

\[
s=
\frac{\sum_{i\in A}\|\hat t_i^{(0)}\|}
     {\sum_{i\in A}\|\tilde t_i^{\rm norm}\|}.
\]

对应原始 PRC 核心：

```python
m = mask.to(pred.dtype).unsqueeze(-1)
prior = prior.to(pred.dtype)

num = (
    pred[..., :3].norm(dim=-1, keepdim=True) * m
).sum(dim=1, keepdim=True)

den = (
    prior[..., :3].norm(dim=-1, keepdim=True) * m
).sum(dim=1, keepdim=True)

s = torch.where(
    den > 1e-4,
    num / den.clamp(min=1e-6),
    torch.ones_like(num),
)

anchor = torch.cat(
    [s * prior[..., :3], prior[..., 3:]],
    dim=-1,
)

return (m * anchor + (1.0 - m) * pred).detach()
```

这里替换的是完整相机编码，包括 quaternion 与 FoV；当前 noisy formulation 主要腐蚀 extrinsics，内参并没有相应的真实噪声模型。

## 7.2 帧 0 排除修改：当前决定是撤回

中间一轮擅自增加过：

```python
mg = m.clone()
mg[:, 0] = 0.0
```

然后用 `mg` 算尺度。

用户明确质疑：这不是原定研究内容，为什么未经实验改变机制？

**最近一次决定：撤回，恢复用 `m` 的最初公式。**

因此：

- 不是新增贡献；
- 不是已证明正确的 bug fix；
- 不再同时尝试多种 gauge 公式；
- 已经用 exclude-frame0 版本得到的结果不能直接与恢复版混用；
- 新 A1/C2 应标明实现版本。

## 7.3 PRC 的正确保证

在**相同权重、相同 token 输入、相同数值执行条件**下：

| 情况 | 关系 |
|---|---|
| PRC off | 应与对应基线 head 一致 |
| PRC on + empty prior mask | 与 PRC off 一致 |
| 有 prior 时 IT0 | 与 PRC off 的 IT0 一致 |
| 有 prior、K≥2 的最终输出 | 通常不同 |
| C2 训练后 none 输出 | 不保证等于训练前 OmniVGGT |

必须纠正：

- 零新增参数 ≠ 零函数改变；
- 同 checkpoint 初始化 ≠ 同最终初始输出；
- identity path ≠ 最终先验精度保证；
- residual 可以抵消 anchor；
- detach 后不存在完整的恒等梯度传播保证。

论文可以说：

> 构造了一条直接 prior-to-estimate 路径；修正是否保留或改善先验质量由实验测量。

不能说：

> 有 GT prior 就由构造保证最终输出 GT。

## 7.4 IT0 不是始终纯视觉

C2 保留 OmniVGGT prior conditioning。

因此，有 prior 时的 IT0 是：

> **prior-conditioned features 的初始读出**

不是独立的视觉估计。

## 7.5 Gauge 仍是启发式

原始范数比可以保留，但未证明最优或精确。

未完全消除的风险：

- 预测帧 0 不严格为原点；
- 极小预测平移使 s 接近 0；
- partial coverage 的两类状态参考系误差；
- AU pairs 的平移一致性；
- pose/depth 是否足够共享实际预测 gauge。

本轮只保留现有诊断，不追加新 gauge 模块。

## 7.6 两个诊断属性

```python
self.last_gauge_s = None
self.last_t0_norm = None
```

含义：

- 本次 PRC 的 s；
- 本次 IT0 的帧 0 平移范数。

它们：

- 不是 `nn.Parameter`；
- 不参与优化；
- 不进入当前普通 state_dict；
- 不影响输出；
- 每次 head 调用重置；
- 现有 evaluator 会读取，因此本轮保留。

---

# 8. K：最终接口与实验政策

## 8.1 原版已经有迭代次数

原始 CameraHead：

```python
def forward(
    self,
    aggregated_tokens_list,
    num_iterations=4,
):
```

不是 VPGGT 新发明的迭代。

两个“4”不同：

- `trunk_depth=4`：一次 refinement 内部的 4 个 block；
- `num_iterations=4`：共享 refinement operator 的外层迭代次数。

## 8.2 当前接口决定

- CameraHead 构造函数不存 K。
- 不增加 K 类型检查。
- 不进行额外 `int(num_iterations)` 强制转换。
- 保留原版 forward 参数。
- VPGGT 的 `forward/inference` 透传 K。
- 训练通过：
  ```python
  predictions = model(
      **inputs,
      num_iterations=cfg.get("camera_iterations", 4),
  )
  ```
- metadata 保存 train K。
- 正常评测默认使用 checkpoint 的 train K。

用户不希望维护一个自由调参产品接口；可以在发布规范上规定固定 K。

但必须明确：

> 当前 state_dict 不会自动存函数默认值 K；K 需要和配置一起保存。

不建议为 K=2/K=4 维护两份 CameraHead 源文件。

## 8.3 默认不做 K sweep

早期计划是 eval K∈{1,2,3,4}。

最近一次决定：

- 正常评测固定 train K；
- K sweep 默认关闭；
- 只有显式 `K_SWEEP=1` 和 mismatch override 才做诊断；
- C2-K2 不自动启动。

## 8.4 K=1 的特殊语义

当前 PRC：

- 先记录 IT0；
- 再换底；
- K=1 时立刻退出。

所以返回的是 IT0，不是 prior，也不是一次 PRC 修正。

## 8.5 K2 训练的 loss 混杂

当前 camera loss：

\[
L=\frac1K\sum_{k=0}^{K-1}\gamma^{K-1-k}L_k,
\qquad \gamma=0.6.
\]

阶段系数总量：

- K=4：0.544；
- K=2：0.8。

所以改 K 同时改变阶段权重总量，约相差 1.47 倍。

这是**系数总量**差异，不等于实际梯度一定整体乘 1.47；各阶段预测和损失也会改变。

若以后跑 K2，需明确训练预算和 loss 归一化政策。

不能称为“等价 EKF 一步”，因为没有 EKF 的协方差、观测模型和 Kalman gain。

---

# 9. Loss：当前不改研究目标

Stage 1 继续使用 OmniVGGT 的 multitask loss：

- camera；
- depth；
- point。

默认权重：

```text
camera 5.0
depth 1.0
point 1.0
```

Camera：

- L1；
- γ=0.6；
- translation weight 1；
- quaternion weight 1；
- FoV weight 0.5；
- 每轮输出都监督；
- 最后除以迭代数。

K=4 的阶段系数：

```text
IT0 0.216
IT1 0.36
IT2 0.6
IT3 1.0
```

然后整体除以 4。

PRC 下：

- IT0 监督换底前的输出；
- IT1–3 监督换底后的修正输出；
- 原版每轮状态 detach 保持；
- 不做完整跨迭代 BPTT。

重要实现细节：

```python
point_masks[:, 0].sum(...)
```

得到的是**样本级有效性**：首帧有效点足够则监督这个样本的相机序列，不是逐帧 mask。

当前只允许一个小修：

```python
gradient_loss_fn = gradient_loss_fn or ""
```

放在 `regression_loss` 入口，覆盖原有默认 None。

不重新设计 quaternion loss、confidence loss、quantile、gradient loss。

Scale loss 当前退出 Stage 1；旧注释残留可以清理，但不应再启用。

---

# 10. 数据集与数据合同

## 10.1 四个训练域

| 类 | 域 | processed 根目录 | 默认 train split | z_far |
|---|---|---|---|---:|
| `TarTanAirV1` | 合成多平台/常以 aerial 表述 | `datasets/processed/tartanair` | `datasets/splits/tartanair_v1_train` | 1000 |
| `Vkitti2` | 车辆 | `datasets/processed/processed_vkitti` | `datasets/splits/vkitti2_train` | 655 |
| `TumRGBD` | 手持 | `datasets/processed/tum` | `datasets/splits/tum_train` | 10 |
| `C3VD` | 内窥镜 | `datasets/processed/c3vd` | `datasets/splits/c3vd_train` | 0.15 |

开发 benchmark：

```text
datasets/processed/tartanair_v2
```

注释 cache：

```text
datasets/annotations/tartanair_v1_train
datasets/annotations/vkitti2_train
datasets/annotations/tum_train
datasets/annotations/c3vd_train
```

## 10.2 单场景磁盘合同

```text
<scene>/
    000000_rgb.png 或 .jpg
    000000_depth.npy 或 .png
    000000_cam.npz
    000000_imu.npz       # V2 可有
    000000_mask.npy      # C3VD 可有
```

`*_cam.npz`：

```text
camera_pose        [4,4] OpenCV c2w
camera_intrinsics  [3,3]
```

单位：

- `.npy` depth：预处理后期望为米；
- VKITTI2 PNG：uint16 厘米，除以 100；
- 不应把所有原始 RGB-D PNG 都假定同一比例，必须遵守预处理合同。

## 10.3 Cache 内容

```text
rgb_paths.json
depth_paths.json
extrinsics.joblib
intrinsics.joblib
rankings.joblib
seq_ranges.joblib

noisy_extrinsics_v1.joblib
...
noisy_extrinsics_v5.joblib
```

注意：

> cache 中 `extrinsics.joblib` 实际保存 c2w camera_pose；dataset 在取样后再转成 w2c。

## 10.4 `EmbodiedScenes` 的职责

- 查找含 `*_cam.npz` 的叶场景目录；
- 构建路径、pose、K、ranking、sequence ranges；
- 支持 include/exclude；
- 支持 symlink split；
- 原始 cache build 跳过少于 24 帧的序列；
- 根据 anchor 的 nearest-camera ranking 抽其他 views；
- 默认 top_k=64；
- 有放回采样；
- 训练视图集合**不是必然时间连续、不是必然按时间排序**。

不要再把：

```text
train_batch_images=24
```

直接写成：

```text
每个训练 item 都是 24 帧连续时间窗
```

## 10.5 先验来源选择

每个 multi-view item：

- 概率 `prior_clean_prob`：整组 clean GT；
- 否则：选择一个 noisy version，整组所有帧都用该版本。

**不在同一个 item 中混合 clean 和 noisy 来源。**

随后模型独立做先验可见性 dropout。

默认：

```text
prior_clean_prob = 0.2
训练 noisy versions = 1,2,3,4
version 5 = 归档/可用于额外噪声 realization 检查
```

version 5 本身不等于未见场景测试集。

监督始终来自 GT。

训练字典：

```text
images
depth
extrinsic
extrinsic_prior
intrinsic
world_points
valid_mask
true_shape
label
instance
dataset
```

模型输入取 `extrinsic_prior`，loss 取 GT `extrinsic` 归一化后的结果。

## 10.6 Prior dropout 的真实比例

相机 selector：

1. whole-window drop probability d；
2. 否则均匀抽 k∈{0,…,S}；
3. 取前缀 `[0,…,k−1]`。

因此相机先验为空：

\[
P(\varnothing)=d+(1-d)/(S+1).
\]

clean 非空：

\[
P(clean)=(1-d)\frac S{S+1}p_c.
\]

noisy 非空：

\[
P(noisy)=(1-d)\frac S{S+1}(1-p_c).
\]

d=.1，pc=.2：

| S | empty camera prior | nonempty clean | nonempty noisy |
|---:|---:|---:|---:|
| 10 | 18.18% | 16.36% | 65.45% |
| 24 | 13.60% | 17.28% | 69.12% |

这不是全部模态同时缺失的比例，因为 depth 独立抽样。

历史写过的：

```text
0.1 / 0.2 / 0.7
0.10 / 0.18 / 0.72
```

都不是当前 selector 下的精确分布。

## 10.7 RNG 状态与待核问题

实际出现过：

- `_get_views` 使用全局 `np.random.choice`；
- 已建议/用户已贴出改为 `rng.choice`；
- `seed + idx` 是否结合 epoch，需本地 wrapper / set_epoch 判断；
- 不可声称“两个 epoch 噪声多样性恰好减半”。

额外重要发现：

- noisy source 分支多抽一次 version；
- crop/resize 后续共用同一 RNG；
- C0/C1 因分支不同可能得到不同 crop。

建议过：从原 rng 无条件抽一次 seed，创建独立 `prior_rng` 专用于 clean/noisy/version 选择。

**这项是否已落地尚无确认。**

---

# 11. DataLoader / sampler：最终不要继续无依据重构

## 11.1 用户提供的 `get_data_loader`

支持：

```python
world_size=None
rank=None
```

并调用：

```python
dataset.make_sampler(
    batch_size,
    shuffle=shuffle,
    world_size=world_size,
    rank=rank,
    drop_last=drop_last,
)
```

DataLoader：

```python
batch_size=1
persistent_workers=False
```

外层 `batch_size=1` 是特定数据集/sampler 管线约定，不要修改。

## 11.2 双重分片争议的最终结论

早期助手认为：

> sampler 分片一次，Accelerate 再分片一次，必然双重分片。

后续审计纠正：

- 上游 `AnchorFrameSampler` 的某个版本明确不在 `__iter__` 中按 rank 分片；
- 它把分配交给 Accelerate；
- 仅看函数接收 world_size/rank，不能判断是否实际分片。

**最近一次建议：恢复原版 `build_dataset` 单返回值，调用时不强制 world_size=1/rank=0。**

前提：

> 本地确实使用与核查版本一致的 AnchorFrameSampler，而不是另一个会分片的 sampler。

尚需本地文件：

```text
vpggt/datasets/base/easy_dataset.py
vpggt/datasets/base/batched_sampler.py
vpggt/datasets/utils/misc.py 中 merge_dicts
```

## 11.3 不再使用错误的长度判断

错误说法：

```text
after_prepare ≈ before_prepare/world ⇒ 双重分片
```

实际：

- 原始 loader 未分片时，这通常正是正常的一次分片。

也不能通用地要求：

```text
after_prepare == N/(24*2)
```

因为 24 是自定义图像预算，未必等于 dataset item 数量。

当前只需：

- 记录 sampler 类；
- 检查实际采样行为；
- 不围绕这个问题扩张架构候选或训练框架。

---

# 12. Stage 1 训练配方

当前共享配方：

## 12.1 模型和数据

```text
model_path = checkpoints/OmniVGGT.safetensors

enable_camera = True
enable_depth = True
enable_point = True
enable_checkpoint = True

camera_iterations = 4
use_prior_init = False       # C2 改 True
prior_clean_prob = 0.2       # C0 改 1.0
```

数据组成字符串：

```text
40_000 @ TarTanAirV1
 8_000 @ Vkitti2
 4_000 @ TumRGBD
 4_000 @ C3VD
```

合计 56,000 个配置采样额度。

**实际 epoch microbatch 数、实际序列数和图像数由 wrapper/sampler 决定，不要直接推算成固定 56k 个 24 帧时间窗。**

共同 dataset 参数：

```text
use_cache=True
top_k=64
aug_crop=16
transform=ColorJitter
seed=985
prior_clean_prob=0.2
```

分辨率：

```python
[
    (518, 518), (518, 490), (518, 462),
    (518, 434), (518, 406), (518, 378),
    (518, 350), (518, 336), (518, 322),
    (518, 294), (518, 266), (518, 252),
    (518, 238), (518, 210), (518, 182),
    (518, 168),
]
```

## 12.2 优化

```text
mixed_precision = bf16
seed = 42
num_train_epochs = 2

train_batch_images = 24
num_workers = 8

gradient_accumulation_steps = 4
max_grad_norm = 1.0

cam_drop_prob = 0.1
depth_drop_prob = 0.3

optimizer = AdamW
beta1 = 0.9
beta2 = 0.95
epsilon = 1e-8
weight_decay = 0.01

lr = 2e-5
lr_patch_embed = 1e-5
lr_camera_head = 2e-5
lr_depth_head = 2e-5
lr_point_head = 2e-5

warmup_steps = 500
eta_min_factor = 0.1
```

## 12.3 保存和可视化：最近建议恢复

```text
num_save_log = 20
num_save_visual = 5000
checkpointing_steps = 5000

save_each_epoch = True
save_final_checkpoint = True

save_glb_visualization = True
save_visual_each_epoch = True

vis_conf_threshold = 0.2
vis_filter_by_frames = All
vis_mask_black_bg = False
vis_mask_white_bg = False
vis_show_cam = True
vis_mask_sky = False
vis_prediction_mode = Predicted Depth

resume_model_path = None
max_steps = None
```

`vis_conf_threshold` 在上游可视化里按百分位语义解释，不是一般概率。保持原数值，不为了图好看随意更改。

---

# 13. 训练脚本：最近一次建议与实际状态

## 13.1 发生过的演变

1. 最初保留 OmniVGGT 原训练脚本。
2. 多次追加 probe / tether。
3. 出现同一 microbatch 两次 backward 的明确错误。
4. Fable‑5.5 重写成短脚本，用 `accelerator.accumulate`。
5. 用户强烈要求恢复原结构、日志、GLB、final checkpoint。
6. 最近一次建议恢复为：
   - 原版七章节；
   - 原版手动梯度累积；
   - 保留必要修复；
   - 恢复可视化与本地日志。

**不要再次擅自改回压缩版或重新设计 engine。**

## 13.2 最近建议的训练结构

```text
1 Configuration and Initialization
2 Dataset and DataLoader
3 Optimizer and Loss
4 Prepare for Distributed Training
5 Resume from Checkpoint
6 Training Information
7 Training Loop
```

采用：

```python
model, base_sha = load_model(cfg, accelerator.device)

train_dataloader = build_dataset(
    dataset=cfg.train_dataset,
    batch_size=cfg.get("train_batch_images", 24),
    num_workers=cfg.get("num_workers", 8),
    test=False,
)

raw_dataset = train_dataloader.dataset
raw_sampler = train_dataloader.sampler
```

`build_dataset` 不再返回三元组，也不再接受那个新版 `require_noisy` 参数。

## 13.3 仍保留的正确性修复

- 单 microbatch 只 backward 一次；
- 不使用 tether；
- 不使用 retain_graph 掩盖双 backward；
- local steps/epoch 包含尾部组；
- 尾部组更新进入同一 optimizer branch；
- scheduler 只在成功 optimizer update 后推进；
- 训练 prior RNG 明确设置；
- 所有 rank 保存 accelerator state；
- 显式 train_state 记录恢复位置；
- 本地 checkpoint 加载失败即停止；
- optimizer 参数组不遗漏 patch_embed；
- 变量先赋值再打印。

## 13.4 手动累积的当前约定

Accelerator 仍设置：

```python
gradient_accumulation_steps=A
```

`accelerator.backward` 会除以 A。

为了让末尾 r 个 microbatch 的组仍按其实际组大小平均，最近建议：

```python
group_start = (step // A) * A
group_size = min(A, actual_local_batches - group_start)

accelerator.backward(
    loss_dict["objective"] * (A / group_size)
)
```

更新边界：

```python
last_batch = step + 1 == actual_local_batches

if (step + 1) % A == 0 or last_batch:
    clip_grad_norm
    optimizer.step()
    optimizer.zero_grad()

    if not optimizer_step_was_skipped:
        scheduler.step()
        global_step += 1
```

这是 microbatch 等权约定，不是重新设计 mask/像素加权的 multitask objective。

完整组倍率为 1。

## 13.5 用户关于 NVLink 的看法与正确边界

用户认为 H800+NVLink 应该让训练基础设施不成为研究重点，希望不再纠缠。

应回应：

- 不再做无关通信优化；
- 保留原始训练形态；
- 但 NVLink 不会修复：
  - 双 backward；
  - 累积归一化；
  - 跳错恢复 batch；
  - scheduler 步数；
  - checkpoint RNG 保存。

不必每轮重新讲长篇，只需在必要修复处明确它不是新架构。

## 13.6 Checkpoint / resume 当前约定

最近建议保存：

```text
epoch
microbatch_in_epoch
global_step
world_size
gradient_accumulation_steps
camera_iterations
use_prior_init
local_batches_per_epoch
```

另存：

```text
train_state.json
vpggt_meta.json
```

metadata 包含：

- 初始化 checkpoint 路径和 hash；
- git revision；
- train K；
- PRC flag；
- gauge 版本 `sum_anchored_norms`；
- W&B run ID；
- 数据配置；
- 实际形状；
- 训练卡数；
- 步数；
- prior diagnostics。

正常恢复：

- 从 optimizer-update boundary 开始；
- 不从文件夹名猜测进度；
- 不把 optimizer steps 当成 microbatch 数；
- 同卡数、同累积、同 K；
- 切换卡数的恢复不应声称逐位重现。

**多 worker augmentation 的精确恢复仍未通过实际测试。**

## 13.7 本地日志语义

最近版本故意保留上游日志风格：

- 主 rank；
- 当前/最后 microbatch loss；
- 不冒充全 rank、完整累积组均值。

系统指标建议命名：

```text
sys/img_per_s_rank0
sys/peak_mem_GB_rank0
```

`prior_stats` 当前只包含：

```text
calls
S
cam_empty
cam_frames
dep_empty
dep_frames
```

**没有 clean/noisy source 统计，不能声称记录了完整三种 source 比例。**

---

# 14. `train_utils.py`：最后用户贴出文件中的状态

必须避免新窗口再误判已解决项。

## 14.1 最后用户贴出的实际状态

- 有 **两个同名 `build_dataset`**：
  - 一份原版；
  - 一份强制 world_size=1/rank=0。
- Python 实际用后定义的函数。
- `build_cosine_warmup_scheduler` 已在文件底部恢复。
  - **现在不是缺失状态。**
  - 位置在底部没有问题。
- `patch_embed` optimizer group 已恢复。
  - **不应再删除。**
- optimizer 尾部仍有：
  - 在赋值前打印 `n_grad/n_all/n_opt`；
  - 后面又重复计算打印。
- `load_model` 返回 `(model, sha)`。
- 路径检查原先在构造 VPGGT 之后。

## 14.2 最近一次建议

1. 删除重复 `build_dataset`，只保留原版单返回值。
2. scheduler 不再改、不再复制。
3. optimizer 尾部：
   - 参数对象集合检查保留一份；
   - 计数后再打印；
   - 删除重复审计尾部。
4. `load_model` 先检查 path，再构造模型。
5. 保持本地 checkpoint 优先、失败停止。
6. W&B、TensorBoard、logging helpers 保持现有版本。

尚未收到用户确认这些修改已粘贴、运行。

---

# 15. 噪声模型：现有实现与准确描述

## 15.1 生成原则

- 对完整时间顺序 c2w 轨迹生成噪声；
- 在采样、首帧对齐、尺度归一化之前；
- 保持米制；
- noisy joblib 与 GT cache 索引一致；
- 一个序列一个设备 severity / grade；
- 同一序列同一 realization 内 biases 固定。

## 15.2 当前 pose-level profiles

| Profile | mode | 主要参数 |
|---|---|---|
| `inertial_consumer` | `drift_time` | yaw_bias_std=0.00437 rad/s；yaw_white_std=0.00192；rp_white_std=0.02°；vel_bias_std=0.076 m/s；pos_white_std=0.001 m |
| `inertial_handheld` | `drift_time` | yaw_bias_std=1°/60 s；yaw_white_std=0.08°；rp_white_std=0.03°；vel_bias_std=0.0045 m/s；pos_white_std=0.0009 m |
| `odometric_wheel` | `drift_distance` | yaw_bias_std=0.3°/60 s；yaw_white_std=0.03°；rp_white_std=0.02°；scale_bias_std=.01；trans_frac_white=.01；pos_floor=.0005 m |
| `em_tracker` | `iid` | pos_std=.00003 m/axis；ang_std=.05°/axis |

grade：

```python
GRADE_LOG_RANGE = (np.log(0.6), np.log(1.8))
```

旧论文中的 `(0.4,2.5)` 已与当前代码不一致。

时间白噪声参考：

```text
REF_DT = 0.1 s
white_std *= sqrt(dt / REF_DT)
```

不要把参考采样率参数直接解释成任意 fps 下同一“每帧标准差”。

## 15.3 Drift 的真实代码语义

每一步：

```python
T_rel = inv(c2w[k-1]) @ c2w[k]

dR = rotation_noise(...)

T_noisy.R = dR @ T_rel.R
T_noisy.t = T_rel.t + d_t

out[k] = out[k-1] @ T_noisy
```

`drift_time`：

```python
d_t = vel_bias * dt + white
```

这是速度偏差导致的一阶时间增长 surrogate，不是加速度偏差的完整双积分。

`drift_distance`：

```python
d_t = scale_bias * step_translation + white
```

其中白噪声与步长有关，小运动下分辨率 floor 可关闭，静止时理论上不增加位移噪声。

## 15.4 Roll/pitch 的争议：已经分清

当前每步独立抽 pitch/roll 增量，再累乘。

静止、小角度近似：

\[
\operatorname{Var}(\theta_N)\approx(N-1)\sigma^2.
\]

因此：

- 是随机游走；
- 不是由代码自动“重力有界”；
- 没有 gravity correction；
- 没有 mean reversion。

这和 body→camera 轴映射是否正确是两个独立问题。

**用户表示此前已经做过 IMU axis 检查。不要无依据否定其已做检查，也不要因此认定 roll/pitch 有界性已被验证。**

## 15.5 Camera-up heuristic

当前：

```python
up = -c2w[:, :3, 1].mean(0)
n = norm(up)
return up / n if n > 0.5 else None
```

它测的是 camera-up 方向集中度，不是真正重力可观测性。

稳定侧倾的相机也可能通过阈值，但方向不是物理重力。

准确表述：

> camera-up heuristic

若有可信重力元数据，应优先使用。

C3VD 当前走 iid 分支，不调用 drift 的 up-axis 逻辑，因此不能把它的 heuristic acceptance ratio 解释为实际 fallback 使用率。

## 15.6 历史错误结论必须撤回

不能继续声称：

- 换轴后 RRA 分布必然不变；
- level=2 会让所有指标恰好差一倍；
- 所有 profile 在所有场景都是 light；
- 30 μm tracker 噪声等价于真实在体 EM sensor 精度；
- 当前完整误差分布已经由 datasheet 严格推出。

当前更恰当：

> sensor-inspired / calibrated short-window pose-level surrogate

其真实有效范围需要实验。

---

# 16. Measurement-level IMU 路径

## 16.1 数据与文件字段

`imu_dr.py` 使用：

```text
t_imu
gyro
acc_nograv_body
t_start
vel_world
t_cam
```

历史设定：

- V2 图像约 10 Hz；
- IMU 约 100 Hz；
- shipped stream 为模拟、无噪声导数流；
- 通过添加测量级 bias 和 white noise，再积分得到 prior。

这些是项目当前采用的设定；实际预处理字段、时间约定仍应以本地文件验证。

## 16.2 轴映射

默认：

```python
DEFAULT_AXIS_MAP = np.array([
    [0., 1., 0.],
    [0., 0., 1.],
    [1., 0., 0.],
])
```

可从：

```text
outputs/imu_axis_map.json
```

读取 `perm/signs`。

用户自述之前做过 gyro/acc 轴检查，但本窗口没有完整日志。

## 16.3 测量噪声 profile

```python
clean = None

mems_consumer:
    gyro_bias = radians(0.10)
    gyro_nd = radians(0.010)
    acc_bias = 0.030
    acc_nd = 2e-3

mems_tactical:
    gyro_bias = 1.75e-4
    gyro_nd = 8.7e-6
    acc_bias = 1.96e-2
    acc_nd = 3.3e-4
```

当前离散噪声约定：

```python
sample_std = noise_density * sqrt(rate)
```

应固定和声明连续/离散噪声约定，不跨定义比较 datasheet 数字。

## 16.4 积分器经历的修改

历史：

- rectangle；
- trapezoidal；
- coning compensation；
- 跨 frame chunk 保留上一 IMU sample；
- 处理 `vel_world[-1]` 和 `t_cam` 的时间差；
- 最新一轮改为显式 `state["t"]`；
- 积分后用最后测量 ZOH 传播到 camera time。

coning 项：

\[
\Delta\theta
=\frac12(\omega_{j-1}+\omega_j)\Delta t
+\frac{\Delta t^2}{12}(\omega_{j-1}\times\omega_j).
\]

## 16.5 不能称为未经限定的真实 unaided INS

当前：

- 输入已经是 `acc_nograv_body`；
- 初始 pose/attitude 来自 GT；
- 初速度来自 `vel_world`；
- 缺失时还可能用未来 GT 位移差分。

准确标签：

> measurement-corrupted simulated inertial prior with oracle initialization and gravity-compensated acceleration

不等于真实部署完整 unaided INS，也不等于 raw IMU 已全部正确建模。

## 16.6 当前积分器待测试边界

最新三个解析测试只覆盖：

- constant velocity；
- constant acceleration；
- constant angular rate；
- 最后 IMU sample 恰好在 `t_cam`。

仍未覆盖：

- 最后 sample 早于 `t_cam`；
- chunk 重复 sample；
- 乱序时间戳；
- sample 晚于当前 `t_cam`；
- 空 chunk；
- 变化角速度；
- 变化加速度。

已识别风险：

- 当前代码可能先积分到晚于 `t_cam` 的 sample；
- `dt<=0` 时刷新旧测量记忆可能不妥；
- 只处理速度时间偏差并不能自动保证 pose 时间对齐；
- 缺失 RGB 后列表下标与 IMU 文件帧号可能不一致；
- 新 evaluator 加了连续从 0 编号的检查，但这只是限制输入合同。

**不应继续凭注释宣布积分器“完全通过”。**

## 16.7 实际测试文件路径

用户实际保存：

```text
vpggt/scripts/test_imu_dr_synthetic.py
```

因此应运行：

```bash
python -m pytest -q vpggt/scripts/test_imu_dr_synthetic.py
```

不是早期回复中的：

```text
tests/test_imu_dr_synthetic.py
```

测试中曾残留：

```python
np.einsum(...) * 0 + np.stack(...)
```

建议只保留：

```python
np.stack([R_.T @ acc_w for R_ in R])
```

---

# 17. 什么变化需要重生成数据？

| 修改 | GT cache | offline noisy joblib | 评测 |
|---|---|---|---|
| 仅改注释 | 不动 | 不动 | 通常不需要 |
| `np.random.choice → rng.choice` | 不动 | 不动 | 新训练采样需核对 |
| prior/crop RNG 隔离 | 不动 | 不动 | 新训练版本需记录 |
| PRC gauge 公式变化 | 不动 | 不动 | 模型相关结果重测 |
| `sensor_noise.py` 数值公式/轴/常数变化 | 不必重建 | **重生成** | synthetic noisy 行重测 |
| `imu_dr.py` 积分变化 | 不必重建 | 不自动要求 | **IMU 行重测** |
| 切分或 cache 索引变化 | **重建** | **重生成** | 重测 |

原因：

```text
generate_noisy_priors.py
    → sensor_noise.corrupt_trajectory
```

并不调用 measurement-level IMU integrator。

但是若 surrogate 常数声称校准到旧积分器，新积分器变化后需要重新检查这个校准主张。

不要每次改训练脚本就把全部 noisy 数据重生成。

---

# 18. 评测协议与指标

## 18.1 当前 evaluator

文件：

```text
eval/eval_prior_pose.py
```

历史主协议版本：

```text
PROTOCOL = "v3.4"
```

随后又提出若干补丁；因此真正跑正式实验前需要固定实际代码 revision，不能认为所有叫 v3.4 的结果完全同协议。

默认：

```text
frames = 10
stride = 3
max_scenes = 100
fps = 10
seed = 4242
ratios = 1.0
depth_ratio = 0
```

先验：

```text
none
gt
noisy
imu
```

支持：

- dump_iters；
- depth metrics；
- partial coverage buckets；
- copy-on-anchors；
- 逐窗口 JSONL。

## 18.2 窗口

一个场景一个 contiguous strided window：

\[
span=(S-1)\cdot stride+1.
\]

主窗：

```text
10 × stride 3
```

压力窗：

```text
(2,3)
(10,1)
(10,5)
(24,3)
(24,5)
```

并非“窗口越长视觉必然更差”：更多视图也可能有帮助。只能说它改变运动跨度、视角和误差积累条件。

## 18.3 当前窗口种子

中间版本：

```python
seed + scene_index
```

有问题：全域/per-env 遍历会改变 scene_index。

之后改成：

```python
crc32(realpath(scene))
```

可以让同机器 symlink 解析后一致，但：

> **换挂载目录或机器可能变 seed。**

最终建议使用：

```text
dataset ID + canonical scene ID + explicit frame IDs
```

保存 window manifest。

这项最终 manifest 尚未确认实现。

## 18.4 Pairwise metrics

对所有 i<j：

- relative rotation error；
- relative translation-direction error。

指标：

```text
RRA@2, @5, @15
RTA@2, @5, @15
AUC@15, @30
ATE with Sim(3)
Depth AbsRel and delta<1.25 after median alignment
```

当前 AUC 代码：

```python
mean([
    mean(max(rotation_error, translation_error) < t)
    for t in range(1, threshold + 1)
])
```

它是整数角度阈值网格平均。

不能说 AUC 完全消除了阈值依赖：

- 仍依赖积分/平均上限；
- 仍依赖离散定义；
- 与其他论文必须对照固定版本实现。

## 18.5 零基线与失败预测

GT 没有平移基线时：

- translation direction 未定义；
- RTA/AUC 不应给它满分；
- RRA 可以继续计入。

当前分开：

```text
n_pairs_R
n_pairs_T
```

旧 validator 仍读 `n_pairs`，需改。

最近建议：

- 非有限 pose 输入立即报错；
- 不让失败预测变成 NaN 后从分母被删除；
- GT 可以用米制有效基线阈值；
- 预测不能使用同一个米制绝对阈值，因为预测 gauge 任意；
- 最近最小补丁对预测采用 `nb == 0.0` 判断坍缩，记 90°；
- 仍需缩放不变性测试。

## 18.6 AA/AU/UU

partial coverage：

- AA：两帧都有 prior；
- AU：一帧有、一帧没有；
- UU：两帧都没有。

默认 camera coverage 是前缀，而不是所有任意 subset 都已评测。

不要把全窗口的：

- ATE；
- depth；
- scale；

重复填在 AA/AU/UU 行里冒充分桶结果。

## 18.7 Copy-on-anchors

当前实现：

1. 先得到无 camera prior 的预测；
2. 用 ≥3 个 anchor 的位置做 Sim(3) 对齐到 prior；
3. anchor 帧用 prior 覆盖；
4. 其他帧使用对齐后的预测。

注意：

- depth prior 若仍开启，该分支不是真正纯 RGB；
- 当前对少于 3 anchors 不返回 copy；
- 对退化位置布局的处理仍有限；
- 这是一个 stitching baseline，不严格等于“PRC 去掉修正后的状态”；
- 不应要求所有 AA/AU/UU 都必须超过 copy；
- clean AA copy 本来就可能达到满分。

## 18.8 κ 与 empirical margin

\[
\kappa=\frac{M_{\rm out}-M_{\rm none}}
{M_{\rm prior}-M_{\rm none}}.
\]

解释：

- 只在 prior 比 none 好、分母稳定时作描述；
- 不是“传递了多少信息”的严格信息论度量；
- @2 与 @5 不同很正常；
- noisy prior 不是理论 ceiling；
- 融合可能超过 prior，κ可以大于1。

经验参照：

\[
M_{\rm out}-\max(M_{\rm none},M_{\rm prior}).
\]

这是经验比较量，不是已证明的 no-regret guarantee。

不能要求对每个未知样本都保证误差不大于两个输入估计中更好的那个。

## 18.9 统计

- 比较同一窗口、同一 noisy realization；
- 使用成对差异；
- bootstrap 单位优先场景/轨迹，不把一个窗口的所有 pair 当独立样本；
- “不低于 baseline 一个 CI”不是合适的非劣效定义；
- 应预先规定允许退化边界，再报告差异 CI；
- 有预算时多个训练 seed 比大量未经控制的新架构更有价值。

---

# 19. 评测记录、表格与仍存在的问题

## 19.1 当前输出

```text
outputs/bench/{problem,abl}/
    <arch>__<data>__f<F>s<S>.txt
    <arch>__<data>__f<F>s<S>.jsonl
    <arch>__<data>__f<F>s<S>.windows.jsonl
```

aggregate metadata 曾包含：

- arch；
- checkpoint path/hash；
- base checkpoint path/hash；
- flags；
- git；
- protocol；
- eval_id；
- train meta；
- K/train K；
- data root/name/window/seed；
- prior kind/profile/level/spec/coverage/depth ratio。

window record 包含：

- scene；
- window start；
- idx；
- prior kind；
- 各 row 的 rot/tra；
- cam_idx。

## 19.2 最近补丁

- exactly one full window 也应有效：
  ```python
  if n < span:
      continue
  ```
- `_jsonable` 不提前 round 到 3 位；
- 只在展示时四舍五入；
- 非有限预测停止，不生成误导 aggregate；
- 正常 eval K 从 checkpoint metadata 读取；
- differing K 需 explicit diagnostic override。

## 19.3 `make_tables.py`

生成：

```text
rows.csv
main_table.csv
main_table.tex
regime.csv
coverage.csv
iter.csv
ksweep.csv
perenv.csv
stress.csv
strata.csv
duplicates.txt
pins.json
```

中间版本按 checkpoint pin，但仍有：

```python
idx = {
    (arch, data, frames, stride, K, cond, ratio, depth_ratio, row):
    metrics
}
```

丢弃：

- seed；
- flags；
- base hash；
- 实际 evaluator 身份。

最近补丁：

- 最终 display key 碰撞就报错；
- 相同 identity 但不同 metrics，不再 latest wins；
- 分层 RRA 用 `n_pairs_R`；
- RTA/AUC 用对应有效平移 pair 数。

**这些是最小防错，不是已经实现多 seed 汇总和完整实验数据库。**

## 19.4 其他未完全关闭的问题

- `max_scenes=100` 不自动等于“全部 V2”；
- per-env 多次运行不如从同一逐窗口表聚合可靠；
- profile 没进入某些简化 `cond` 字符串；
- fps、z_far、preprocess、noise-code hash 未在全部 identity 中完整保存；
- base checkpoint overlay 可能掩盖 candidate key 缺失；
- `allow_missing` 应只允许明确纯视觉缺失项，不能容忍视觉主干缺失；
- pure VGGT none 之外不应启用 depth-prior 注入；
- 部分 CSV 尚存在隐藏条件或过滤不充分的问题；
- 没有实际 table round-trip 验收结果。

---

# 20. GLB、训练可视化和 W&B

## 20.1 可视化是用户的明确硬需求

不得再次删除：

- 训练中 GLB；
- epoch 附近的可视化；
- 本地保存；
- final checkpoint；
- 在线记录。

用户愿意：

- 在 W&B 看；
- 或下载 GLB 用在线/本地 viewer 看；
- 如果 GLB 在线展示不便，至少本地必须保留。

## 20.2 训练 GLB 与 checkpoint GLB 必须区分

原版训练可视化来自当前训练 batch 的预测。

通常：

- 预测先发生；
- optimizer step 后保存该预测的 GLB。

因此它是**训练快照**，不是严格由保存后的 checkpoint 重新前向得到的评测结果。

最近方案：

- 训练继续保存快照；
- epoch checkpoint evaluator 重新推理，提供对应权重的正式可视化。

## 20.3 可视化字典的重要合同

上游：

```python
get_world_points_from_depth(predictions)
```

会读取：

```text
pose_enc
```

并重新解码 E/K。

因此：

- 对模型真实 `pred` 字典，通常可以沿用；
- 对手工构造仅含 depth/E/K 的 GT/prior 字典，不能直接调用。

手工 E/K 可视化应直接：

```python
unproject_depth_map_to_point_map(depth, extrinsic, intrinsic)
```

然后交给 GLB export。

如果用 GT depth + noisy poses，可视化必须标：

```text
GT-depth-assisted
```

不能装作 pose-only 方法自己重建出的形状。

## 20.4 `export_prior_glb.py` 的实际合并问题

用户最后若仍使用旧混合版，存在：

- 旧 `prepare_frame` import；
- evaluator 已没有该函数；
- `load_scene` 变四返回值，旧函数仍接三返回值；
- 新增 `to_glb` 但旧 `run_and_export` 不调用；
- README 用 `--variants`，实际 CLI 只有 `--modes none gt`。

之前已给过定点修复方案：

- 保留简单 `--modes none gt`；
- 删旧 prepare_frame；
- 用 prep_images；
- 四返回值；
- 同窗口采样；
- 模型输出转 NumPy 后调用 to_glb；
- 不强行增加 MODELS/variants 框架。

**没有用户确认该 exporter 已完全修好。**

最近又在主 evaluator 增加 GLB 路径；这不自动修复独立 exporter。

## 20.5 W&B 账号配置

用户实际登录输出：

```text
logged in as yimouwu0
team/entity: vpggt
```

项目目标：

```text
entity = vpggt
project = vpggt
```

用户提到上层 organization：

```text
yimouwu-cuhk-org
```

不能把 organization 自动当成 `entity`。

凭据已在本地登录环境；不需要用户上传 `.netrc` 或 API key。

## 20.6 当前 W&B 所有权

最近方案：

- 手动 `wandb.init/log/finish`；
- 手动 TensorBoard writer；
- `Accelerator(log_with=None)`；
- 不再混用未初始化的 `accelerator.log`；
- 主 rank 初始化；
- 记录 run.id 到 metadata。

原 `setup_wandb` 会上传代码，需排除 legacy/outputs，不上传无关大目录或凭据。

## 20.7 GLB 到 W&B

最近一次回答据上游 SDK 核查，建议：

```python
wandb.Object3D(glb_path)
```

和：

```python
artifact = wandb.Artifact(..., type="reconstruction")
artifact.add_file(glb_path)
wandb.log_artifact(artifact)
```

两条路径：

- interactive preview；
- downloadable artifact。

**本地 W&B SDK 版本和实际 GLB 显示仍未验证。**新窗口不要把“代码路径存在”当成已在用户账号显示成功。

GLB 不自动等于视频。视频需要额外渲染，Stage 1 不因此引入渲染引擎。

## 20.8 评测 W&B 是独立接入

最近提供过补丁：

- evaluator 支持：
  ```text
  --wandb
  --wandb_entity
  --wandb_project
  --save_glb
  --visual_scenes
  ```
- 从 checkpoint `train_state.json` 读训练步数；
- 根据 training run ID 建 evaluation run；
- 使用 `checkpoint_step` 自定义横轴；
- 上传：
  - RRA/RTA/AUC；
  - ATE；
  - depth metrics；
  - JSONL；
  - window JSONL；
  - GLB。

**当前 evaluator 没计算 MultitaskLoss，因此不能假装已有 eval/loss 曲线。**

可展示几何指标随 checkpoint 变化；若以后要 validation loss，需真实计算，另行实现。

---

# 21. 单卡 / 双卡运行政策

资源：

- 用户早期暂时无 GPU；
- 最新说明以后会有 **1 张或 2 张 H800**；
- 两卡有 NVLink；
- 不能假定本窗口已经占用了 GPU 或已经开始训练。

最新 launcher：

单卡：

```bash
python -u train_vpggt.py --config ...
```

双卡：

```bash
accelerate launch \
    --multi_gpu \
    --num_processes 2 \
    --num_machines 1 \
    --mixed_precision bf16 \
    train_vpggt.py --config ...
```

脚本使用：

```text
NG=1 / NG=2
SMOKE=1
EVAL_EPOCHS=all 或 last
```

预算：

- 2 GPU × 24 × accumulation 4：名义约192图像/update；
- 1 GPU × 24 × accumulation 4：名义约96；
- 若想保持名义192，单卡 accumulation 可设8。

但：

- 实际 sampler 形状应记录；
- 同一轮 C0/C1/C2 使用同设置；
- 改卡数/RNG/累积不保证同一训练轨迹；
- 不建议在“精确 resume”中切换卡数；
- 1/2卡变化若重新开始实验，标明新配方即可。

两卡训练时不要再在 GPU1 同时跑大评测。

---

# 22. 最新 launcher 与评测执行安排

## 22.1 `run_abl.sh`

最近一次建议的行为：

1. 选择 C0/C1/C2/C2k2；
2. NG=1 用 python；
3. NG=2 用 accelerate；
4. tee 保存完整本地日志；
5. smoke 完成后退出，不跑全 suite；
6. 正式训练结束后评测 checkpoint；
7. `EVAL_EPOCHS=all` 可在训练完成后依次评测所有 epoch；
8. 较早 epoch 输出放：
   ```text
   outputs/epoch_evaluations/<exp>/epoch-<n>
   ```
9. 选定最后 epoch 输出放：
   ```text
   outputs/bench/abl
   ```
10. 不自动把不同 epoch checkpoint 混进主表；
11. 不自动运行旧 archive；
12. 联合表格由用户明确选择 checkpoint 后生成。

注意：

> `EVAL_EPOCHS=all` 是训练完成后逐 epoch checkpoint 评测，不是训练进程中每 epoch 在线 validation。

## 22.2 `eval_suite.sh`

最近建议：

- 修 `stress()` 参数覆盖 bug；
- 统一可选 W&B / GLB flags；
- `K_SWEEP=0` 默认关闭；
- `RUN_TEST=0` 默认不消费最终测试集；
- `NONE_ONLY=1` 给纯 VGGT；
- `QUICK=1` 只跑核心开发部分。

`stress()` 不能继续使用：

```bash
set -- $FS
run ... "${@:3}"
```

它会覆盖原调用参数，丢掉 data_root/prior 等。

## 22.3 Final test 不应自动随每个候选反复执行

旧 suite F 段每次训练后自动跑最终四平台 test。

已决定：

- routine development eval 不跑 final test；
- 只有显式 `RUN_TEST=1` 才运行；
- 如果后来根据 test 结果继续改模型，这部分就不再是独立 final test。

---

# 23. 当前实际运行状态：必须如实交接

## 23.1 本窗口确实提供了什么

- 多轮完整代码粘贴；
- 多轮修改建议；
- 用户自述已逐步修改不少文件；
- 用户提供 W&B 登录成功信息；
- 用户自述此前做过 axis check、noise/视觉探针；
- 用户提供 Figure 1 图片；
- 用户说明可用硬件计划。

## 23.2 本窗口没有提供什么

**没有本轮 Stage 1 的实际完整运行结果：**

- 没有当前代码的 GPU smoke 完整日志；
- 没有当前代码的 upstream equivalence 输出；
- 没有最新 IMU synthetic pytest 输出；
- 没有实际 inventory；
- 没有 finalized split lists；
- 没有当前 noisy validator 输出；
- 没有 C0/C1/C2 正式训练曲线；
- 没有当前 epoch checkpoint；
- 没有当前 protocol 的完整 bench JSONL；
- 没有恢复测试结果；
- 没有 W&B GLB 显示成功截图。

所以绝不能在新窗口说：

```text
C2 已训练完成
当前模型达到目标
所有测试通过
真实未知只剩两个
可以无条件直接开正式训练
```

## 23.3 最新补丁是否已应用？

**未确认。**

最后一次助手提供了：

- 原始 PRC gauge 恢复；
- CameraHead 完整文件；
- train_utils 三个局部替换；
- 原版风格完整手动累积训练脚本；
- 恢复 GLB/final checkpoint；
- 整理后的 configs；
- 单/双卡 launcher；
- evaluator W&B/GLB/K 补丁；
- table collision 修复；
- 执行顺序。

之后用户直接要求本次 Memory 总结，没有回贴新文件或日志。

因此：

> 新窗口第一件事是确认用户实际采用了哪一版文件，不要把最后建议自动当成磁盘状态。

---

# 24. 已发现的实现问题清单：区分已修、待应用、待验证

| 项目 | 当前交接状态 |
|---|---|
| 重复 backward / tether | 更早错误；最新 v3.4 用户训练代码已是一遍 backward，最近手动版也一遍 |
| K 构造默认覆盖 | 已从当前 CameraHead 构造移除；正常使用 train K 的 evaluator 补丁待应用 |
| K 类型检查 | 用户不需要；最近决定不加 |
| `mg[:,0]=0` | 用户当前贴出的旧文件仍有；最新建议撤回，待确认 |
| `last_t0_norm` 不重置 | 最新用户 CameraHead 已补重置 |
| 重复 build_dataset | 最后用户文件仍有，最新建议只保留原版 |
| scheduler 缺失 | 曾经缺失；最后用户文件已恢复，不再报缺失 |
| patch_embed optimizer group 缺失 | 曾经误删；最后用户文件已恢复 |
| optimizer 提前引用计数变量 | 最后用户文件仍有；替换尾部待确认 |
| build_dataset 返回合同冲突 | 用户 train_utils 已单返回，旧训练仍解包三元组/传 require_noisy；最新完整训练解决，待确认 |
| `require_noisy` 递归 wrapper helper | 最近不再用复杂 build_dataset；必要 noisy 文件验证建议放 dataset |
| RoPE guard 改错位置 | 最后用户 aggregator 仍存在；定点补丁待确认 |
| selector 重复 RNG 行 | 最后用户 aggregator 仍存在；删重复待确认 |
| loss None-safe 仅修 point 调用 | 仍应在 regression_loss 入口处理 |
| GLB 旧 prepare_frame | 独立 exporter 未确认修复 |
| validator `n_pairs` 旧 key | 未确认修复 |
| stress 函数丢参数 | 未确认修复 |
| table idx 静默覆盖 | 最新 patch 提供，未确认应用 |
| window errors 提前 round | 最新 patch 提供，未确认应用 |
| 预测失败被排除 | 最新 patch 提供，未确认应用 |
| 尾组累积归一化 | 最新手动脚本提供修复，尚无 toy/GPU验证 |
| all-rank save_state | 新脚本已有/最近继续保留，但无恢复验收 |
| metadata 重写丢字段 | 最近完整脚本采用保留字典更新，待应用 |
| 精确多 worker resume | 未证明 |
| camera-up heuristic 当重力 | 解释已纠正，文件多处旧注释仍可能残留 |
| “当前 noise 校准于最新积分器” | 未重新实测 |
| TEST arrays 为空 | 用户最后贴出仍为空，不能运行正式 make_splits |
| archive 通配符移动新版 smoke | 已指出，不应直接重跑旧 archive |

---

# 25. 历史数值：仅供动机，不是当前结果

以下数值出现在历史讨论/论文草稿中，但缺少本轮原始日志，且涉及旧：

- 窗口采样；
- 噪声轴；
- 积分器；
- gauge 公式；
- 评测实现。

**必须重测后才能作为当前论文数字。**

## 25.1 历史 V2 主窗约 10×3

| 条件 | prior RTA@2 | prior RTA@5 | Omni RTA@2 | Omni RTA@5 | 零训练 PRC RTA@2 | 零训练 PRC RTA@5 |
|---|---:|---:|---:|---:|---:|---:|
| GT | 100 | 100 | 67.7 | 92.5 | 78.0 | 95.3 |
| measurement IMU | 40.4 | 78.7 | 34.4 | 73.3 | 31.1 | 72.6 |
| noisy level1 | 48.7 | 88.3 | 41.2 | 80.7 | 40.7 | 82.7 |

更精确旧数：

```text
Omni GT final:
RTA@5 = 92.46
RTA@2 = 67.74

PRC GT zero-training:
RTA@5 ≈ 95.25
```

旧 none：

```text
Omni V2 none RTA@5 ≈ 54.4
```

旧 IT0 under GT：

```text
RTA@5 = 83.97
RTA@2 = 46.57
```

## 25.2 其他历史观察

- 域内 none RTA@5 79.9；
- noisy level1 prior 61.2；
- conditioning 输出 68.1；
- 用于说明坏 prior 可能拖累视觉估计。

旧重噪声 refinement：

```text
IT0 76.5 → final 63.1
```

旧 dense 探针：

```text
V2 GT 74.4 vs baseline 92.5
```

这是受限探针结果，不证明整个 dense 方案失败。

## 25.3 OldTownNight 等数字存在不同旧协议

一处讨论：

```text
OldTownNight-Hard:
none RRA@5 = 52.6
GT-conditioned = 60.0
```

旧论文表另一处：

| Hard domain | none RRA5 | GT RRA5 | none RTA5 | GT RTA5 |
|---|---:|---:|---:|---:|
| AbandonedFactory2 | 39.6 | 96.7 | 41.5 | 87.0 |
| EndofTheWorld | 15.1 | 81.3 | 13.8 | 48.9 |
| Ocean | 10.3 | 75.6 | 7.5 | 49.7 |
| OldTownNight | 15.6 | 51.1 | 4.4 | 45.9 |
| Sewerage | 5.1 | 56.0 | 4.7 | 51.5 |

**这些不能互相拼接成一张统一主表。**

RRA 的重要 Insight 是：

> rotation 不总是饱和；在视觉困难层同样可能有 prior gap。

不能只讲 translation dilution、忽略所有 rotation 退化。

## 25.4 从上游论文抄录的动机表

草稿曾使用 OmniVGGT/Sintel：

```text
none:
RRA5 96.15
RTA5 54.01
AUC30 70.83

full camera prior:
RRA5 99.97
RTA5 75.83
AUC30 85.35
closure ≈47.4%

One-Layer Adapter/full aux:
RTA5 60.89
AUC30 81.66
own none baseline44.92
closure≈29%

GeoAdapter/full aux:
RTA5 76.33
AUC30 85.99
closure≈48.5%
```

Pow3R/Habitat 的 modality-averaged density 表：

```text
Embed:      RTA2 73.8, Avg77.4
Inject1:    RTA2 74.6, Avg77.7
Inject4:    RTA2 75.4, Avg78.3
```

注意：

- 不同模型 family；
- 不同任务读出；
- Pow3R 可能由 pointmap 经 PnP/Pro 得 pose；
- modality-averaged 不能直接当 full-prior copy ceiling 实验；
- 使用前应核对原表、输入条件和版本。

旧论文跨模态数字与解释，也不能仅凭一个小差异就说“within noise”，除非有不确定性分析。

---

# 26. V2、holdout、pretraining exposure

## 26.1 V2 当前应称 development benchmark

历史已经利用 V2：

- 设计 PRC；
- 看 GT/IMU/noisy 分数；
- 选择 guardrail；
- 讨论噪声校准；
- 看 per-env failures。

因此：

```text
V2 没用于梯度训练
```

不等于：

```text
V2 完全未参与开发
```

当前应公开称：

> development / diagnostic benchmark

最终测试需有未参与选择的数据。

## 26.2 清空旧目录不能重置统计历史

可以工程上归档旧探针，但不能：

- 删除旧日志后称测试集没见过；
- 因为重新开始代码就称研究重新预注册；
- 忽略曾经基于结果做的选择。

## 26.3 数据域重叠

历史提出：

```text
v1 ocean / endofworld / oldtown
v2 Ocean / EndofTheWorld / OldTownNight
```

语义/场景资产是否重叠需如实说明，不可自动当完全 novel environment。

## 26.4 继承 checkpoint 的预训练暴露

用户贴出的 OmniVGGT train config 已包含：

- TartanAir；
- VKITTI；
- 多个其他几何数据集。

所以：

> 本轮 fine-tuning 的 holdout

不自动等于：

> released backbone 从未见过。

最终论文要区分：

- 本轮训练未见；
- 上游预训练可能见过；
- 新轨迹；
- 新纹理；
- 新平台；
- 新传感器误差规律。

---

# 27. Scale 的历史设计与失败点：Stage 2 必须记住，但现在不实现

## 27.1 曾提出的 ScaleHead

旧方案：

```text
last aggregator camera+register tokens
→ mean over frames/tokens
→ LayerNorm
→ MLP 2048→512→1
→ log alpha
```

输入 detach，最后线性层零初始化。

更早只读 register，后来加入 camera。

当前：

- Stage 1 不启用；
- 用户偏好 dedicated scale token；
- pooling 可作为未来低成本基线，但不强行推进。

## 27.2 当前网络没有显式保留 prior 的绝对尺度因子

Omni prior normalization 会除掉：

- pose translation 的平均基线；
- depth 的有效均值。

如果不另行编码该因子，任意全局缩放基本被归一化消掉。

因此：

> 换一个 token 池化方式，不能恢复没有被提供的任意度量因子。

但不能反过来说 token 完全没有尺度相关信息；语义/场景/几何线索仍可能预测典型尺寸。

## 27.3 MapAnything 的 relevant insight

历史阅读用户贴的代码得到：

- 几何量归一化；
- 被除掉的尺度因子取 log；
- 单独 scale encoders；
- metric flag 控制是否给尺度信息；
- scale token 参与 attention；
- head 输出 scalar；
- 统一缩放几何。

它既支持有尺度输入，也支持没有尺度输入。

没有尺度输入时预测依赖经验先验，不是突破单目尺度歧义。

## 27.4 闭式读出并不精确到传感器误差

旧说法：

```text
有pose/depth先验，闭式alpha就是ML精确解
误差等于传感器自身尺度误差
GT输入精确到数值精度
```

均需收窄。

估计还依赖：

- 模型预测形状；
- baseline；
- 锚定布局；
- 相关噪声；
- outliers；
- pose/depth一致性。

深度总和比：

\[
\sum d_{\rm prior}/\sum \hat d
\]

不是一般的 least-squares 解。

等方差 additive residual 下的 fixed-pred LS：

\[
\alpha_{\rm LS}
=\frac{\sum \hat d\,d_{\rm prior}}{\sum\hat d^2}.
\]

## 27.5 全 GT/full coverage 的尺度误差循环

旧代码：

```python
alpha_star = fit_scale(pred_positions, gt_positions)
alpha_pose = fit_scale(pred_positions[anchors], prior_positions[anchors])
```

全 GT+全 anchors：

```text
两个 fit_scale 输入完全相同
```

故：

```text
scale_err_pose = 0
```

由定义成立，与轨迹形状是否正确无关。

这不是说“允许 GT prior 输入”本身泄漏，而是：

> 这个零误差不能证明度量重建准确。

Stage2 应：

- 估计函数不接触GT；
- scoring函数才使用GT；
- 几何精度用 ATE_m / metric depth / reconstruction；
- fullGT相同拟合项只作一致性自检。

## 27.6 训练尺度目标与评测参照曾不一致

旧 head 学：

```text
GT normalization removed scale
```

旧 evaluator 参照：

```text
actual prediction → GT optimal fit scale
```

二者不同，后者吸收预测误差。

Stage2 必须明确目标。

## 27.7 “两帧就有尺度”也需限定

需要有效、非零的 metric baseline。

- 两帧纯旋转不提供平移尺度；
- 多帧静止也不提供；
- 两个位置可以约束尺度，但不唯一确定所有 Sim(3)旋转自由度；
- 退化情况下不能简单返回1再声称有测量。

## 27.8 不应沿用固定 sigma 的未经校准 fuse

旧：

```python
SCALE_SIGMA = {
    "depth": .02,
    "pose": .05,
    "learned": .25,
}
```

然后 log inverse-variance fuse。

问题：

- sigma未校准；
- source误差相关；
- learned也被混入，与“有测量不学”描述冲突；
- source priority曾从pose>depth改成depth>pose，未由实验决定。

这些均退出Stage1。

---

# 28. 外部资料：保留线索，不盲目继承旧 AI 的确定断言

本 Memory 没有重新联网核查外部项目最新状态。

## 28.1 主要相关项目

- VGGT；
- OmniVGGT；
- Pow3R；
- MapAnything；
- CUT3R；
- VGGT‑Omega；
- RAFT / DROID / VGGSfM；
- TartanIMU；
- OpenVINS / Kalibr；
- W&B。

RAFT/DROID 等的 recurrent/shared refinement 可作为类比，但不能把血统推断或加法形式直接当成EKF等价关系。

## 28.2 MapAnything 历史纠正

会话中曾核查/声称：

- MapAnything开源；
- scale head不是不可见的黑盒；
- UniCeption包含ScaleAdaptor；
- ScaleAdaptor支持不止exp一种变换；
- UniCeption许可不是先前说的Apache，而是BSD-3-Clause；
- MapAnything某表有metric input仍有约0.05/0.06相对scale误差。

**使用具体表号、版本、数字或许可前应重新核对primary source。**

不要继续说“有metric input就近乎数值精确”。

## 28.3 VGGT‑Omega

历史答复称：

- 采用single-pass camera prediction；
- 论文也提到iterative refinement可能进一步提高精度；
- 权重可能需审批；
- 某些相关benchmark成绩存在官方复查公告。

特别是历史提到：

> 2026-08-18 对 released 1B 祖先checkpoint可能存在benchmark contamination的公告，影响某些表中1B行的解释。

这是重要检索线索，但**本 Memory 未重新核查当前公告状态**。

正确研究边界：

- 没有Omega不妨碍Omni/C1/C2的内部机制比较；
- 不能据此宣称超过未评测SOTA；
- 不能把当前依赖IT0/迭代的PRC原样迁移single-pass head当成已验证；
- 不能把某一模型的公告泛化到VGGT、OmniVGGT全部权重。

## 28.4 其他模糊文章

用户提过：

- Nano Banana Pro / 图像生成器用于重建；
- walker-bench一类文章。

没有稳定确认全部名称。

后续不应把找不到的文章强行替换成CameraBench或随意引文。与当前Stage1无直接关系，可以先不展开。

---

# 29. Figure 1：已提供附件与设计讨论

用户上传：

```text
VPGGT_overview Medium.jpeg
```

## 29.1 当前构图

左侧：

- 致敬达芬奇维特鲁威人的半机器人半人体；
- 旁边行走人体侧视；
- 下方6类平台：
  - UAV；
  - Autonomous Driving；
  - Handheld；
  - Robot Dogs；
  - Endoscopy；
  - Underwater。

中间：

- vision；
- raw depth prior；
- noisy pose prior；
- 输入连线。

右侧：

- 大型蓝色重建可视化；
- point maps/depth maps；
- pose；
- scale占位；
- 下方VGGT/OmniVGGT/MapAnything/VPGGT对比小图；
- 右下大圆形定量图占位。

附件分辨率低，小字不能完全辨认；只能审视主要布局。

## 29.2 已给出的设计建议

- 目前愿景元素占注意力过多；
- 人体精细程度不是首要瓶颈；
- 删除/缩小重复人体主角；
- 建议三部分：
  1. Embodied inputs；
  2. VPGGT；
  3. Evidence。
- 约25%/20%/55%可以作为布局思路，不是硬标准；
- 右侧定量/定性证据应更清楚；
- 小蓝色缩略图需同视角、同window、同裁剪，否则不易比较；
- Stage1未完成时，不要让Scale占位主导当前图。

## 29.3 实测平台与潜在平台

六类图标不能等价于六类已经验证的部署。

四足、水下等没有对应实验时：

- 标potential applications；
- 用虚线/浅色；
- caption区分。

## 29.4 人体是否必须去性别/肤色/种族

不是硬性论文要求。

若表达抽象embodied sensing：

- 中性轮廓；
- 少身份特征；
- 不需生殖或精细肌肉细节；
- 不要把图做成生物力学论文；
- 用传感信息通道替代密集人体注释。

## 29.5 商业机器人/汽车截图

遮logo不等于获得图片版权。

更稳妥：

- 原创通用矢量图；
- 有明确授权的素材；
- 按官方媒体素材条款使用；
- 委托插画师并明确论文/预印本/网站/演讲/修改授权。

用户考虑花约2000元找人画。

建议：

- 先布局草图；
- 实验确定后精绘；
- 需要SVG/PDF/AI可编辑源文件；
- 不直接仅为肌肉细节付费；
- 无法仅凭缩略图评估报价合理性。

## 29.6 Caption和任务名

统一：

> **Embodied Scene Reconstruction and Tracking**

不要混：

```text
Sense / Sensing / Scene
Checking / Tracking
```

tracking当前定义：

> window-level camera motion estimation

不是已实现point tracking或streaming SLAM。

可以提出研究设定，不应无证据说：

- 首次把SLAM搬进前馈模型；
- next-generation foundation model；
- 一定成为具身潮流；
- 全平台已部署。

---

# 30. 论文当前状态

论文 `main.tex` 是多轮AI修改拼合的草稿，仍有很多旧语句。

用户已经明确：

> 先实验，实验做完后从头整理文字；当前不把润色论文作为主要任务。

## 30.1 必须清理的旧主张

- “所有prior-conditioned模型都只接受exact prior”；
- “有prior时C1/C2 step0逐位等于released模型”；
- “PRC保证最终保真”；
- “token没有usable视觉结构因此必然丢prior”；
- “density无法解决剩余gap”；
- “single-pass heads可以原样迁移”；
- “noisy regime所有部署系统都工作在light区”；
- “坏prior已通过motion-aware gate丢弃”——实际尚未实现；
- “vision可drop并优雅退化为odometry”——尚未训练验证；
- “真实IMU prior”未加模拟/oracle限定；
- 旧A3/A4表格；
- probe→resume→fulltrain旧流程；
- 旧noise constants；
- 旧grade范围；
- `\citep{...}`、`\cite{xxx}`；
- 未实现Scale写成已经完成。

## 30.2 正确的论文归因结构

可采用：

1. 问题与测量；
2. noisy-prior formulation；
3. PRC；
4. Stage1受控对照；
5. Stage2尺度研究；
6. 完整系统评测；
7. 限制与未来工作。

这不是“非主流写法”，本质是分阶段控制变量。

## 30.3 Few-shot adaptation

当前不是已完成实验。

若要写实际结论，需要：

- support/validation/query分开；
- shot单位明确是图像/窗口/序列；
- 同一基础checkpoint分别适配；
- unadapted baseline；
- 不在相同视频片段上报泛化；
- 可能1/2/4序列；
- 可考虑head-only；
- 放在C0/C1/C2以及必要Stage2之后。

没有实验就写potential/future work。

---

# 31. 归档与安全操作

用户希望：

> 活动项目当作删除，但磁盘保留旧版本供备用。

保留位置讨论过：

```text
eval/_legacy_round0-3/
eval/_legacy/<timestamp>/
```

当前原则：

- 只移动，不删除；
- 不覆盖旧归档；
- 加gitignore；
- 从活动评测扫描排除；
- 从W&B代码上传排除；
- 保存未提交工作树；
- 不用force tag覆盖历史；
- 不用`|| true`隐藏提交失败；
- 不重复运行会移动新smoke配置的通配符归档。

旧脚本问题：

- 仍有rm -rf；
- dry-run还改.gitignore/建目录；
- double vpggt路径；
- 将新smoke_C1/C2也移动；
- 时间戳冲突/覆盖没有充分处理。

**当前不需要为了继续实验再重跑一次archive。现有legacy保持不动，先明确文件列表。**

---

# 32. 下一步执行顺序

## Gate A：确认当前文件版本

第一步不是再生成一套“最终代码”。

先确认用户是否已采用最近建议：

- 原始gauge CameraHead；
- 单返回build_dataset；
- optimizer尾部修复；
- 原版结构手动累积训练脚本；
- GLB/finalcheckpoint恢复；
- 新launcher；
- eval和table补丁。

将实际源代码视为准绳。

## Gate B：静态检查

项目根目录：

```bash
mkdir -p outputs/checks

python -m compileall -q \
  train_utils.py train_vpggt.py \
  vpggt/models vpggt/heads vpggt/datasets \
  eval configs

bash -n vpggt/scripts/run_abl.sh
bash -n vpggt/scripts/eval_suite.sh
```

确认：

- training helpers能import；
- scheduler只有一份；
- build_dataset只有一份；
- 参数组完整；
- actualdependencyversions记录；
- 不把compileall当作运行正确性证明。

## Gate C：数据盘点、切分、cache、noise

```bash
bash vpggt/scripts/inventory.sh > outputs/checks/inventory.txt
```

TEST数组为空时不运行make_splits。

确定切分后：

```text
split → cache build → offline noisy generation → validator
```

不要在需要的train目录和cache还没准备好时先跑smoke。

## Gate D：轻量测试

- IMU解析测试；
- 真实IMU时间戳合同；
- PRC off/on empty/full/partial；
- 上游官方实现对照；
- K=2输出长度；
- 同K前缀一致性如需要；
- 一次forward/loss/backward/update；
- 一个GLB能打开。

测试必须记录实际输出，不写“预计30秒必过”。

## Gate E：GPU smoke

单卡：

```bash
CUDA_VISIBLE_DEVICES=0 \
NG=1 SMOKE=1 \
bash vpggt/scripts/run_abl.sh C2
```

双卡：

```bash
CUDA_VISIBLE_DEVICES=0,1 \
NG=2 SMOKE=1 \
bash vpggt/scripts/run_abl.sh C2
```

30updates只检查：

- finite loss；
- 正确K；
- 参数组；
- 显存/吞吐；
- backward不重复；
- checkpoint/恢复如开启；
- 本地GLB。

不据30steps的loss变化判PRC成功失败。

## Gate F：开发baseline和正式训练

先单卡baseline：

```bash
CUDA_VISIBLE_DEVICES=0 \
WANDB_EVAL=1 SAVE_GLB=1 RUN_TEST=0 \
bash vpggt/scripts/eval_problem.sh
```

然后同配置C1/C2，C0按归因需要：

```bash
CUDA_VISIBLE_DEVICES=0,1 \
NG=2 EVAL_EPOCHS=all WANDB_EVAL=1 SAVE_GLB=1 RUN_TEST=0 \
bash vpggt/scripts/run_abl.sh C1
```

C2/C0类似。

不与双卡训练共享GPU并发评测。

## Gate G：分析后才扩展

看：

- C2−C1；
- C1−C0；
- none退化；
- GT保真；
- noisy改善；
- partial coverage；
- per-iteration行为；
- 深度是否恶化；
- 形状和pose是否一致；
- 失败场景；
- 统计不确定性。

然后决定：

- 是否扩大数据；
- 是否需要K2；
- 是否尝试其他head信息；
- 是否进入Stage2。

不因一次低数字立刻恢复所有gate/dense/C4。

## Gate H：最终测试

模型、配方、K、选择规则冻结后再使用独立test。

不要默认每个候选都消费最终test然后继续改模型。

---

# 33. 应向用户索取的下一批材料

## 第一批：不用等全部实验完成

1. 最新实际文件版本/commit；
2. `torch`、`accelerate`、`wandb`版本；
3. helper import输出；
4. actual sampler类名；
5. 本地：
   ```text
   easy_dataset.py
   batched_sampler.py
   merge_dicts
   ```
6. inventory；
7. IMU解析测试输出；
8. PRC/upstream不变量输出；
9. smoke完整日志；
10. 一个本地GLB或完整导出错误栈。

## 第二批：正式训练后

- 每个候选的 `vpggt_meta.json`；
- checkpoint旁 `train_state.json`；
- checkpoint hash；
- W&B training/eval run标识；
- loss/学习率曲线；
- `.jsonl`；
- `.windows.jsonl`；
- 同窗口的none/GT/noisy/IMU图；
- final selectedcheckpoint表；
- 失败窗口信息。

**不要只索取grep20行就宣称审计结束。**

---

# 34. 新窗口应避免重复的错误

1. 不要再把旧AI的“其余通过”当验收。
2. 不要把最新补丁当用户已执行。
3. 不要再次删训练GLB或本地日志。
4. 不要再把K从forward搬到constructor又搬回来。
5. 不要声称K是state_dict里的权重张量。
6. 不要重新加入未决定的gauge变体。
7. 不要把diagnostics写成架构贡献。
8. 不要仅凭world_size参数判断双重分片。
9. 不要再把24images等同24连续帧item。
10. 不要把noisyprior行叫理论ceiling。
11. 不要把κ解释成严格信息传输率。
12. 不要把residual identity当最终accuracy保证。
13. 不要把camera-up heuristic当重力可观测性。
14. 不要把roll/pitch增量白噪声当姿态误差有界。
15. 不要把gravity-free oracle-initialized simulation叫真实unaidedINS。
16. 不要说有metric prior闭式读出就只剩sensor误差。
17. 不要在Stage1继续实现Scale。
18. 不要把finaltest自动加入每次开发suite。
19. 不要删除旧结果来“重置未见测试”。
20. 不要无证据指责baseline作者cherry-pick。
21. 不要把当前项目愿景写成已经完成的foundation-level泛化。
22. 不要再给没有上下文、带省略号的合并补丁。
23. 不要以新增很多代码来证明审计认真。
24. **下一轮最有价值的进展是运行证据，不是再改一个版本号。**

---

# 如何在新窗口使用这份 Memory

## 方法一：推荐——Memory 与代码一起上传

建议准备：

```text
VPGGT_SESSION_MEMORY.md
vpggt_current_code.zip
```

代码包包含当前相关源码和配置，至少：

```text
train_utils.py
train_vpggt.py

vpggt/models/
vpggt/heads/camera_head.py
vpggt/loss.py

vpggt/datasets/__init__.py
vpggt/datasets/embodied.py
vpggt/datasets/base/easy_dataset.py
vpggt/datasets/base/batched_sampler.py
vpggt/datasets/utils/misc.py
vpggt/datasets/utils/sensor_noise.py
vpggt/datasets/utils/imu_dr.py

configs/
eval/
vpggt/scripts/

README.md
DESIGN.md
```

如涉及可视化，再附：

```text
visual_util.py
vpggt/utils/geometry.py
vpggt/utils/misc.py
vpggt/utils/pose_enc.py
vpggt/utils/normalization.py
```

**不要上传：**

- `.netrc`；
- W&B API key；
- HF token；
- 整个数据集；
- 所有大checkpoint；
- 无关legacy输出。

有运行结果时，再单独附相关日志和metadata。

---

## 新窗口开场提示词：可直接复制

```text
你将接手我的 VPGGT / Deep Prior Learning 研究项目。

我上传的 VPGGT_SESSION_MEMORY.md 是上一窗口的交接记录。
请先完整阅读，并将它作为项目背景，而不是已经验证的事实集合。

必须遵守：

1. 最新实际代码和运行日志优先于 Memory 中的旧方案。
2. 严格区分：
   - 用户已经贴出的实际实现；
   - 助手建议但尚未应用的补丁；
   - 已有运行证据；
   - 历史未验证数字。
3. 当前只做 Stage 1：C0/C1/C2。
   Scale 是 Stage 2，不要现在实现。
   dense、C4、gate、K sweep 不要自动恢复。
4. 必须基于我提供的 OmniVGGT/VPGGT 原文件修改。
   不修改的部分尽量保留原来的代码、注释、空行、缩进。
   不要重写训练框架，不要压缩掉本地日志、GLB可视化和checkpoint。
5. 修改少时给精确定位和完整上下文替换块；
   修改多时给完整可复制文件，并标记修改处。
   不要在实际替换代码中用省略号。
6. 不要宣称没有执行的测试已经通过。
7. 不要先长篇重述 Memory，也不要立即生成一大套新代码。

你的第一次回复只需要：
A. 用不超过10条确认你理解的当前有效决定；
B. 列出你需要核对的实际文件或日志；
C. 给出下一步最小的3个行动；
D. 明确哪些工作现在不做。

随后我会提供最新代码或运行结果，再逐项推进。
```

---

## 当你已经有代码、希望它继续审计时

```text
以下文件是当前磁盘上的实际版本，请以它们覆盖 Memory 中对应的旧状态。

这轮只检查：
1. 是否仍有阻断运行或静默跑错的确定问题；
2. 最近建议的补丁是否合并正确；
3. 是否无意改变了 OmniVGGT 原有模型、loss、数据或训练配方；
4. 是否完整保留本地日志、GLB和checkpoint。

不要新增架构，不要重新设计基础设施。

先给“确定错误 / 条件性风险 / 可以不动”三类清单。
每项注明代码位置、影响、最小修复和验收方式。
只有我确认后，再给相应代码。
```

---

## 当你开始回贴训练和评测结果时

```text
请基于 VPGGT_SESSION_MEMORY.md 和下面的真实运行结果分析。

请先核对：
- checkpoint和代码版本；
- train_K / eval_K；
- 数据切分与窗口；
- noisy realization和prior coverage；
- 日志与表格是否可直接比较。

然后回答：
1. 这些结果实际支持什么？
2. 不支持什么？
3. C2相对C1、C1相对C0的差异是什么？
4. none / GT / noisy / partial coverage之间有什么权衡？
5. 下一步最有信息量、成本最小的一个实验是什么？

不要因为单个结果不好就恢复所有旧候选。
不要用预期叙事代替数据，也不要重新修改已经冻结的协议。
```

---

## 为了真正接近“等效迁移”，还应保留的四件东西

仅有自然语言Memory，无法保证代码级无损迁移。最可靠的交接组合是：

1. **本 Memory**：保留决策、原因、边界。
2. **最新代码快照**：保留确切实现、注释和空行。
3. **Git commit / diff**：保留改动来源。
4. **运行日志与实验metadata**：保留事实依据。

不需要把上一窗口所有重复粘贴和 `Thinking...` 文本搬过去。真正需要迁移的是：

> **我们研究什么、已经决定什么、实际实现了什么、还没验证什么，以及下一步用什么实验来判断。**