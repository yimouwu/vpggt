# VPGGT 机制研究内部文档（v2 语义定稿）
状态法则：一切结论以 eval 为准。Last updated: 2026-08-21.

######
问题：具身场景下纯视觉不够，系统自带 pose-prior（IMU/轮速/EM tracker，各有误差定律）。现有注入范式（OmniVGGT 的逐层 token 条件化）存在 prior dilution——我们用零训练协议测得：GT 先验进 head 时 IT0 只剩 46.6@2/84.0@5，与先验保真度几乎无关（信道容量上限）；真实 IMU 先验下 final 73.3 低于先验 78.7；域内迭代把 79.9 的视觉解主动拖向 61.2 的噪声先验（继承噪声）。

机制主张（PRC v2）：IT0 逐位照跑（只供尺度计 s）→ 闭式换底为 gauge 对齐的先验（锚，detach，零参数）→ IT1-3 按预训练合同精化。不变量：无先验时逐位=OmniVGGT；γ=0 时逐位=prior 行（自检）。

已定事实链：E0（dilution 解剖）→ E3（γ-sweep：A1 零训练在 GT 行胜 A0 95.25 vs 92.46；静态 γ 在 imu 行全输给复制锚点）→ 补测（2×2 补全、插值定律：冻结 δ 把任何起点往 token 信念插值，γ 是插值系数，静态信任结构性无解）→ 本轮四探针（§2）。

纪律：探针即闸门，进全训的机制必须打赢免费的 A1；all eval on held-out V2；V2-none 迁移列 54.4±1 是红线。
######

## 0. 一句话
**Prior Residual Connection (v2)**: "Iteration 0 runs bitwise as the base model and
supplies one scalar — the translation gauge; the anchor replaces its output in
closed form; refinement proceeds under its pretraining contract."
Head-agnostic 配方：one gauge-reading pass -> closed-form base swap -> remaining
passes refine（四迭代头=1+3；单趟头=2-pass 变体）。

## 1. 哲学 -> 结构映射（四层）
| 层 | 原理 | 文献裁决 | 我们的构件 |
|---|---|---|---|
| L1 恒等透传 | y=x+f(x)：f≈0 时无损透传；grad 含恒等直路 | ResNet | anchor 系数=1 写死：pred=anchor+Σδ |
| L2 恒等系数不可学 | y=αx+f(x)，深度复合 Πα 指数放大 | DeepSeek mHC（大规模失稳） | 锚永不加门 |
| L3 常数门联训无增益 | γ 可被 δ 输出层吸收（W→γW），函数族不变 | Kimi AttnRes 消融（固定权重不涨点） | 常数 γ 只在 θ 冻结时有意义=测量仪器（E3 γ-sweep） |
| L4 输入依赖门有增益 | γ(z) 逐样本，不可吸收，函数族变大；物理=Kalman 增益 | Hyper-Connections/DHC、AttnRes（zero-init） | A3+ gate_mlp，zero-init，identity at init |

## 2. v2 语义规范（相对 OmniVGGT 的全部改动 = 3 处）
1. it0 逐字不改（empty-token 条件，输出=纯 δ），含先验时亦然。
2. it0 记录后（anchored 帧）：pred <- gauge_align(prior)；s=mean||t_it0||/mean||t_prior||
   （只取范数不取方向）；anchor=pred.detach()。
3. it1-3 δ 累加处：anchored 帧可套 identity-init 门；锚项永不被门。
不变量：use_prior_init=False => 全 forward 逐位=OmniVGGT；门=1 => A1 逐位；
γ=0 => 输出=anchor（自检行）；it0 永不门控（它是尺度计）；每轮 detach =>
γ_k 只从 stage-k loss 收梯度（干净的逐轮测量）。

## 3. 消融矩阵 <-> config <-> eval
| 行 | 机制 | 新参数 | config | eval flags |
|---|---|---|---|---|
| A0 | conditioning（=OmniVGGT） | 0 | —（纯权重） | 默认 |
| A1 | +残差锚 v2（主线） | 0 | —（零训练） | --use_prior_init |
| A3 | 静态门（测量） | 27 | probe_gate.py | --use_prior_init（门自动拷入） |
| A3+ | 输入依赖门 | ~900 | probe_gate_innov.py | --use_prior_init --use_innov_gate |
| A2 | innovation 条件化 | ~18k | 暂缓（A3+ 赢了再建） | --use_innov_cond |
| A4/(b) | 密集注入 | ~24M | probe_dense_adaptive_injection.py | --use_global_inject |
| Full | A1+A4 全训 | ~24M | train_full_v2.py（三门槛） | --use_prior_init --use_global_inject |

## 4. Eval 协议与预注册解读
E0 解剖：IT0->IT3 单调性；IT0 RTA 水平；gauge-s med/p10/p90 收紧 => 换底地基牢；
某环境 gauge-s 发散 => 论文脚注 + median 化备选。
E3 γ-sweep：γ=0≡prior（自检）；γ=1=A1 裸成绩；IT1-3 相对 prior 线的下滑
= 冻结 δ 对锚的腐蚀量；IMU 行若某 γ 的 RTA@5 > conditioning 最好行 =>
零训练融合成立，主线叙事升级。
诊断量表：gauge-s=it0 尺度计体检；iter-mag=每轮 |t|；iter-del：D2/D3=纯 δ 范数，
D1 含换底跳变（读作"锚与视觉读出的距离"）；κ=(with-none)/(100-none)；
crossover level*=模型输出首次优于先验的噪声档（baseline 的 regime map）。
probe-γ 解读：门值系统性<1（尤其平移通道）=> 冻结算子在锚点附近过度自信的量化证据。

## 5. 数据台账
训练域（4）：TartanAir-v1(inertial_consumer,10fps)、VKITTI2(odometric_wheel,10)、
TUM(inertial_handheld,30；待最后一修 vel_bias_std=0.0045/pos_white_std=0.0009
-> regen -> diagnose>=60 封版)、C3VD(em_tracker,30)。噪声 v1-4 训练、v5 封存。
Eval 域：TartanAir-V2（eval-only；--prior imu 为测量级先验；环境多样性
= per-env κ 主图的地基）。
全训门槛：>=1 通用域（ScanNet++ / Hypersim / BlendedMVS，CUT3R 管线）。
4 窄域全训必漂 V2-none（probe-c 定律）。

## 6. 纪律（launch order）
sanity -> E0 -> E3 -> depth_sweep_fixed -> TUM regen 封版 -> smoke_gate ->
probe-γ / probe-(b) / probe-A3+（并行：通用域加工）-> 全训（三门槛齐才开）。
探针即闸门：进全训的机制必须在 V2 上打赢 A1 零训练行（A1 免费）。

## 7. ADR 台账（增量）
ADR-51 v2 语义终稿；cond0/base0/raw/rot_fov/prior_cond0 删除；旧 probe-c 权重归档弃用。
ADR-52 门=27 参数（it1-3 x 9）；it0 永不门控。
ADR-53 train_utils camera_head_freeze 修复；修复前 probe-(b) 数字作废。
ADR-54 eval 增 gauge-s 诊断 + trained-gate 显式拷贝；E 系列纯 OmniVGGT 零训练。
ADR-55 config 清理：删 e0c_probe/smoke_probe/probe_prior_residual_connection/test/
train_full_v1；train.py 保留为目标数据配比参考。
ADR-56 全训三门槛：E0/E3 已读 + TUM 封版 + >=1 通用域。
ADR-57 gate 探针 weight_decay=0（decay 拉向 0 而门的中性点=1，会偏置测量）。
ADR-58 探针全部单卡执行（Blackwell NCCL P2P 缺陷绕开）；吞吐实测 gate 1.1h / anchor-v2 2.4h。
ADR-59 探针判决：A4 淘汰（OOD gt 92.46->74.44）；A3=测量入表不入配方（门值=噪声谱镜像，
       t 放大 1.2-1.5、rp/FoV 锁 0、qy 存活=IMU 不可观测 yaw）；A3+ 判定"未学到输入依赖"
       （与 P1 逐位同行为），根因=innovation 在 IT1 恒零、vision-anchor 分歧被换底丢弃。
ADR-60 A3++：disparity = m*(vision_it0 - anchor) 作为门的常驻输入（gate_mlp 27->32->9），
       zero-init 不变量保持；判据=GT 行与 imu 行首次同时站住。
ADR-61 anchor-v2 = 全训配方骨架（head-only）；IT1 截断 = 部署旋钮（imu 行 +3.0 免费）；
       IT0 容量重分配（~68, condition-insensitive）+ gauge-s 稳定（0.386）记录在案。
ADR-62 train_full v3：use_global_inject=False；训练先验加 GT 混合档（比例待 dataset 确认）；
       4 域封版、V2 严格 held-out（SEALED 维持）。