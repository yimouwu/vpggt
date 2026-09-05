1 问题：Noisy Prior Formulation + Prior Dilution；主指标 RTA/RRA@{2,5}、AUC@{15,30}；κ 与 no-regret 仅作描述。
2 机制：PRC（IT0 逐位照跑→只取范数换底→IT1..K-1 精化）；零参数；无先验逐位=OmniVGGT。
3 本轮判决：C1（OmniVGGT+formulation，全训）vs C2（+PRC，全训）；V2 held-out；胜者须 GT>=92.5 且 imu>=78.7；V2-none 54.4±1 护栏。
4 可选：C4（位姿 token 注入关）、C3（dense）、C2-K2；A2（新息条件化）仅在 C2 GT 行回退时上。
5 已删：A3/A3+/A3++ 门与 tether（P1/P2 数字进附录，代码 tag legacy-round3）。
6 Scale：闭式读出（pose>=2 帧 / depth>=1 帧）+ Stage S 学习式 readout（register tokens，detach，事后训练）；不进机制消融。
7 数据：文件系统级 split；噪声航向轴修正后重生成 v1-5；v1 与 V2 同名环境的处理写明或排除。
8 评测：单一协议（eval_suite.sh），窗口轴 + 覆盖轴 + per-env + 预注册分层（median split）+ 溯源。
9 论文：主表=机制表；regime 图横轴=先验质量；RRA 主张限 vision-hard 层；措辞 "towards an embodied foundation model"。
10 纪律：所有入文数字来自 outputs/bench 的 JSONL；改动处带标注；无数据不下结论。