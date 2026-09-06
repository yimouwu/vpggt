1 问题：Noisy Prior Formulation + Prior Dilution；主指标 RTA/RRA@{2,5}、AUC@{15,30}；κ 与 no-regret 为描述量。
2 机制：PRC（零参数）。保证仅三条：无先验/关闭时计算=OmniVGGT；有先验时 IT0=OmniVGGT；先验有直达输出的路径。保真是实测量。
3 Stage 1 判决：C0（同配方 clean 先验）/ C1（noisy formulation）/ C2（+PRC）。V2=开发集（预注册阈值在其上）；四平台 test splits=最终检验。
4 搁置（"未测试"，不写"已排除"）：C4（VGGT+PRC）、dense injection、C2-K2（K 改变 camera loss 阶段权重和 0.544→0.8）。
5 Stage 2（胜者定后）：scale token（minimum-bias：一输出一 token 一 head）+ 度量输入通道（先验归一化因子的 log，有度量先验时提供、训练时随机抹掉，噪声先验的尺度误差进入同一 formulation）；闭式 sim(3) 读出=无学习基线行；估计不接触 GT，打分才接触 GT。camera+register 池化读出已废弃。
6 数据：文件系统 split；噪声 v1-5 重生成；缺噪声文件即报错（不静默回退）。
7 评测：协议 v3.4；窗口种子 (seed, crc32(realpath))；逐窗口逐对记录；RTA/AUC 排除零基线对；copy-on-anchors 行；表格按 checkpoint pin，重复身份报告。
8 训练：accelerate.accumulate；全 rank save_state + train_state.json；先验 dropout RNG=f(seed,rank,epoch,microbatch)；权重加载 fail-closed；实际先验混合比例入 meta。
9 论文：两阶段结构（机制→尺度）；主表=机制表；κ 报 @5 与 @AUC30；tracking=窗口内相机运动估计。
10 纪律：所有入文数字来自 outputs/bench JSONL（同一 protocol、同一 pin）；改动处带标注；无数据不下结论。