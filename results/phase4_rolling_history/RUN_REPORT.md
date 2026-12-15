# Phase4 滚动外推与真实梯度修正（实验）

从 iteration79 的完整参数开始，完成 16/30 次有效更新，终点 iteration95。停止原因 `no_candidate_passed_rolling_and_gradient_search`。
主预算联合 Loss 0.5698445348 → 0.4366393304，下降 23.376%。
500000 点复核使用已验收的 iteration78 对照。iteration79 只有主预算结果。高预算 Loss 0.5757510096 → 0.4348547298，改善及逐项保护判据通过=True，拒绝原因 []。
最终 C2=1.405480979997654，sigma0=82.95676414035287，冻结 DIS 模型拟合 Loss=2.29989，NC=2.24216948067，charm=2.99998404092。

每步只更新已接受记录。历史提案使用最近五次网络和两标量对数增量的均值，缩步或梯度修正后从短窗口重新积累。sigma0 在原有界优化中复核。真实 BK 梯度只针对当前网络和固定 C2。全部实际决策使用原逐项验收与拟合保护。
该实验不改变历史严格梯度验收状态。尚有违规时只计部分恢复。

|搜索方式与倍率|提案|真实 forward|接受|接受/提案|接受/forward|
|---|---:|---:|---:|---:|---:|
|history_2x|4|3|2|50.0%|66.7%|
|history_3x|1|1|1|100.0%|100.0%|
|history_4x|2|2|1|50.0%|50.0%|
|history_1x|10|10|2|20.0%|20.0%|
|gradient|17|17|4|23.5%|23.5%|
|history_0.5x|10|10|6|60.0%|60.0%|
|fit_recovery|3|3|0|0.0%|0.0%|

候选 forward 46 次，额外梯度 forward 0 次，合并 backward 5 次，最终高预算 forward 1 次。
训练耗时 5754.47 秒，平均每次有效更新 359.65 秒，含拒绝和回退。每分钟降低 0.001388888。计入高预算后总耗时 6003.37 秒，每分钟降低 0.001331304。

|MC|Y|最小谱值|负谱|floor|回升|平段|严格递减违规|
|---:|---:|---|---|---|---|---|---|
|100000|0|1.15395e-09→1.10863e-09|0→0|0→0|0→0|0→0|0→0|
|100000|2|1.40678e-09→1.35257e-09|0→0|0→0|0→0|0→0|0→0|
|100000|4|1.42364e-09→1.37554e-09|0→0|0→0|0→0|0→0|0→0|
|100000|6|8.94257e-10→8.84643e-10|0→0|0→0|0→0|0→0|0→0|
|100000|8|-5.25022e-09→-4.21659e-09|807→786|807→786|635→617|0→0|635→617|
|100000|10|-8.38458e-09→-7.66746e-09|640→637|640→637|453→450|0→0|453→450|
|500000|0|1.15731e-09→1.10863e-09|0→0|0→0|0→0|0→0|0→0|
|500000|2|1.4093e-09→1.35104e-09|0→0|0→0|0→0|0→0|0→0|
|500000|4|1.42789e-09→1.37578e-09|0→0|0→0|0→0|0→0|0→0|
|500000|6|8.97668e-10→8.87005e-10|0→0|0→0|0→0|0→0|0→0|
|500000|8|-5.12224e-09→-4.02098e-09|809→784|809→784|635→612|0→0|635→613|
|500000|10|-8.36299e-09→-7.61872e-09|641→637|641→637|453→449|0→0|453→449|

|MC|排序|违规点|原始分项 Loss|
|---:|---|---|---|
|100000|0_2|1155→1121|0.3704721→0.2281473|
|100000|2_4|0→0|0→0|
|100000|0_4|241→182|0.01679319→0.005214898|
|100000|0_6|0→0|0→0|
|100000|0_8|0→0|0→0|
|100000|0_10|0→0|0→0|
|500000|0_2|1157→1120|0.3695522→0.2191646|
|500000|2_4|0→0|0→0|
|500000|0_4|252→192|0.02052973→0.006652213|
|500000|0_6|0→0|0→0|
|500000|0_8|0→0|0→0|
|500000|0_10|0→0|0→0|

逐次记录见 [accepted.csv](accepted.csv)，投影、拒绝及失败见 trials.json。

![Loss](loss_convergence.png)

![主预算](full_spectra_100000.png)

![高预算](full_spectra_500000.png)

## 最后一个搜索点的拒绝条件
- history × 1，no_meaningful_combined_restoration, Y8_per_positivity_increased, Y8_per_monotonicity_increased, Y10_per_positivity_increased, Y10_per_monotonicity_increased
- history × 0.5，Y8_per_positivity_increased, Y8_per_monotonicity_increased, Y10_per_positivity_increased, Y10_per_monotonicity_increased
- gradient × 1，no_meaningful_combined_restoration, Y8_per_positivity_increased, Y8_per_monotonicity_increased, Y10_per_positivity_increased, Y10_per_monotonicity_increased
- gradient × 0.5，0_2_loss_increased, 0_2_focused_loss_increased, 0_2_maximum_violation_increased
- gradient × 0，0_2_loss_increased, 0_2_focused_loss_increased, 0_2_maximum_violation_increased
- gradient × 0.25，0_2_loss_increased, 0_2_focused_loss_increased, 0_2_maximum_violation_increased
- gradient × -0.5，0_2_loss_increased, 0_2_focused_loss_increased, 0_2_maximum_violation_increased, 0_4_loss_increased, 0_4_focused_loss_increased, 0_4_maximum_violation_increased
- gradient × 0.5，no_meaningful_combined_restoration, Y8_per_positivity_increased, Y8_per_monotonicity_increased, Y10_per_positivity_increased, Y10_per_monotonicity_increased
- fit_recovery × 1，no_meaningful_combined_restoration, Y8_per_positivity_increased, Y8_per_monotonicity_increased, Y10_per_positivity_increased, Y10_per_monotonicity_increased
- fit_recovery × 1，no_meaningful_combined_restoration, Y8_per_positivity_increased, Y8_per_monotonicity_increased, Y10_per_positivity_increased, Y10_per_monotonicity_increased, 0_2_loss_increased, 0_2_focused_loss_increased, 0_2_maximum_violation_increased, 0_4_loss_increased, 0_4_focused_loss_increased, 0_4_maximum_violation_increased
- fit_recovery × 1，no_meaningful_combined_restoration, Y8_per_positivity_increased, Y8_per_monotonicity_increased, Y10_per_positivity_increased, Y10_per_monotonicity_increased, 0_2_loss_increased, 0_2_focused_loss_increased, 0_2_maximum_violation_increased, 0_4_loss_increased, 0_4_focused_loss_increased, 0_4_maximum_violation_increased
