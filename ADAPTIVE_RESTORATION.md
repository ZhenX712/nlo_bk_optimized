# 自适应信赖域与真实 NLO BK 负谱恢复（experimental）

从历史第 3 步继续，新增正式接受 **10 步**，累计至第 13 步。主预算 Loss 从 0.0264485532 变为 0.007225196252，下降 **72.6821%**。负谱点 298 → 139。运行记录状态为 `requested_updates_completed`。

第 13 步主预算最小谱值 -0.0001175882498，位于 Y=2、k=2.2464668。原 Y=2 窗口中有 139 个低于 floor 的点。附加全 Y≤2、全 k 低于 floor 的点数为 139，严格递减违规 1331。完整物理验收未通过。

## 起点及约束

固定 C²=0.77971565338098747，Ymax=2，571 个径向点、8002 个 k 点，原 566 个 logits 全部参与。四个饱和节点与下端边界保持原值。复用第 3 步 after_gradients.pt，核对完整振幅、链式梯度、Loss、轨迹、采样配置和接受步。各候选要求确切初态通过 Filon、五次样条 γ、逐点及全分段 γ′ 极值、边界和独立 Gauss24/40 审计。γ′≤1e−12，γ cap 0.98，small-r 探针与原值一致。正式正性 floor 1e−12，Y=0 严格递减 margin 1e−4，检查全部 8001 对相邻动量。原指标及附加指标分列于 cross_validation/slices.csv。

## 信赖域扫描

历史三步占用半径的 99.96% 以上，L2 乘子均为零。原负梯度提议本身按半径归一化。投影后略短，扩大半径的效果由重新求解和真实演化确认。表中实际下降为同一历史起点的主预算结果。只有标为接受的候选进入正式链。

| 倍率 | 步长 / 半径 | 保留预测 | 活跃行 | 预测下降 | 实际下降 | ρ | 状态 |
|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.9993844 | 0.9990335 | 305 | 0.0002872281 | 0.0002862421 | 0.9965672 | 未选入正式链 |
| 2 | 0.9989484 | 0.998345 | 310 | 0.0005740603 | 0.0005701085 | 0.9931161 | 未选入正式链 |
| 4 | 0.9982407 | 0.9972634 | 311 | 0.001146877 | 0.001131119 | 0.9862605 | 未选入正式链 |
| 8 | 0.9952971 | 0.993313 | 320 | 0.002284667 | 0.002222288 | 0.9726965 | 接受 |
| 16 | 0.988356 | 0.9836125 | 335 | 0.004524711 | — | — | 初态拒绝 |

本轮首次接受步与原半径的同起点下降量比值为 7.764。16 倍提议在 r≈1.056e−5 处存在点间 γ′ 极大值 1.038e−10，未送入 BK。ρ>0.9 且步长占半径至少 95% 时半径翻倍，0.5≤ρ≤0.9 时保持。受保护条件失败、交叉验证失败或明显失配均拒绝并折半重新求解。单步最多 9 次尝试。

工作集 QP 最小化到原提议的欧氏距离。缩放变量 u=d/R，约束行除以行范数，右端同时除以 R。kkt.json 提供有效行位置、缩放乘子及原变量乘子 λp=Rλu/‖A行‖。乘子仅适用于该投影问题。KKT 残差针对最终分离工作集，全网格另按原非线性约束检查。线性缓冲目标与正式物理边界分开记录。counterfactual.json 仅在最后工作集中移除约束族，供局部诊断，未用于正式更新。

## 正式链与独立预算

| 步 | 半径 | 占用率 | 预测 / 实际下降 | ρ | 负谱点 | 最小谱 | γ′ 极大值 | 5%–95% 半径 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.0008 | 99.530% | 0.00228467 / 0.00222229 | 0.9727 | 290 | -0.0001992744 | 1.09e-13 | 1.199–3.57 |
| 5 | 0.0008 | 99.147% | 0.00214644 / 0.00208488 | 0.97132 | 281 | -0.0001923861 | 1.09e-13 | 1.199–3.57 |
| 6 | 0.0004 | 99.155% | 0.00101179 / 0.000996388 | 0.98478 | 277 | -0.0001889457 | 1.09e-13 | 1.199–3.57 |
| 7 | 0.0008 | 97.514% | 0.00191441 / 0.00185568 | 0.96932 | 267 | -0.0001822434 | 1.09e-13 | 1.244–3.57 |
| 8 | 0.0016 | 93.110% | 0.00333658 / 0.00313325 | 0.93906 | 250 | -0.0001698223 | 1.09e-13 | 1.338–3.57 |
| 9 | 0.0016 | 90.246% | 0.00277594 / 0.00259289 | 0.93406 | 231 | -0.000158093 | 1.09e-13 | 1.387–3.442 |
| 10 | 0.0016 | 87.459% | 0.00227458 / 0.00211115 | 0.92815 | 209 | -0.0001470388 | 1.09e-13 | 1.387–3.442 |
| 11 | 0.0016 | 84.781% | 0.001836 / 0.00169132 | 0.9212 | 181 | -0.0001366424 | 1.09e-13 | 1.387–3.442 |
| 12 | 0.0016 | 82.536% | 0.00146531 / 0.00136205 | 0.92953 | 143 | -0.0001268177 | 1.09e-13 | 1.338–3.442 |
| 13 | 0.0016 | 79.847% | 0.00121747 / 0.00117346 | 0.96385 | 139 | -0.0001175882 | 1.09e-13 | 1.29–3.442 |

| MC | seed | Loss 第 3 步 → 末步 | 负谱点 | 最小谱值 | 递减违规 |
|---:|---:|---:|---:|---:|---:|
| 100000 | 7 | 0.026448553 → 0.0072251963 | 298 → 139 | -0.0001175882 | 1331 |
| 100000 | 59 | 0.031147482 → 0.0089104127 | 316 → 148 | -0.0001286429 | 1384 |
| 500000 | 7 | 0.026151545 → 0.007047452 | 298 → 138 | -0.0001155358 | 1325 |
| 500000 | 59 | 0.025782091 → 0.0068642136 | 297 → 138 | -0.0001137335 | 1333 |

四组配置都需要 Filon 和独立 Gauss40 的 focused 目标、最大违规和最小谱值改善，积分违规及负谱点不得增加。仅深度改善且计数持平的步/MC/seed 为 无。

以下列出 Filon 逐快度的局部恶化。

- 第 9 步 Y=0.2 的回升、递减违规增加，涉及全部四组。
- 第 10 步 Y=0.2 的回升、递减违规增加，涉及全部四组。
- 第 11 步 Y=0.2 的回升、递减违规增加，涉及全部四组。
- 第 12 步 Y=0.2 的回升、递减违规增加，涉及全部四组。
- 第 13 步 Y=0.2 的回升、递减违规增加，涉及全部四组。

![预算与种子](results/adaptive_trust_region_restoration/cross_validation/trend.png)


## 主预算逐快度审计

表中比较第 3 步和第 13 步的 Filon 谱，宽度和点数覆盖全 k。完整区间端点与两组独立积分另存分切片表。

| Y | 最小谱 | 最小值 k | 负谱点 | 负区宽度 | 回升 | 平段 | 附加严格递减违规 |
|---:|---|---|---|---|---|---|---|
| 0 | 2.36882e-09 → 2.36971e-09 | 100 → 100 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| 0.2 | 2.44262e-09 → 2.44314e-09 | 100 → 100 | 0 → 0 | 0 → 0 | 0 → 63 | 0 → 0 | 0 → 63 |
| 0.4 | 2.51722e-09 → 2.51755e-09 | 100 → 100 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| 0.6 | 2.59263e-09 → 2.59287e-09 | 100 → 100 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 | 0 → 0 |
| 0.8 | 2.6688e-09 → 2.66898e-09 | 100 → 100 | 0 → 0 | 0 → 0 | 25 → 0 | 0 → 0 | 25 → 0 |
| 1 | 2.74561e-09 → 2.74576e-09 | 100 → 100 | 0 → 0 | 0 → 0 | 135 → 17 | 0 → 0 | 135 → 17 |
| 1.2 | 2.82306e-09 → 2.82319e-09 | 100 → 100 | 0 → 0 | 0 → 0 | 205 → 115 | 0 → 0 | 205 → 115 |
| 1.4 | 2.90089e-09 → 2.901e-09 | 100 → 100 | 0 → 0 | 0 → 0 | 264 → 187 | 0 → 0 | 264 → 187 |
| 1.6 | 2.97893e-09 → 2.97902e-09 | 100 → 100 | 0 → 0 | 0 → 0 | 313 → 262 | 0 → 0 | 313 → 262 |
| 1.8 | -9.8554e-05 → 3.05702e-09 | 2.18273 → 100 | 119 → 0 | 0.299848 → 0 | 348 → 325 | 0 → 0 | 348 → 325 |
| 2 | -0.000206202 → -0.000117588 | 2.23615 → 2.24647 | 179 → 139 | 0.47029 → 0.363096 | 370 → 362 | 0 → 0 | 370 → 362 |

![逐快度的深度、宽度和违规点变化](results/adaptive_trust_region_restoration/cross_validation/rapidity.png)

末步独立 Gauss40 审计将 Y=2 原窗口和附加全网格指标分开。

| MC / seed | Y=0 正性 / 递减违规 | Y=1.8 最小谱 / 负点 | Y=2 最小谱 / 负点 | Y=2 原窗口违规 | 全部低于 floor | 全部严格递减违规 |
|---|---:|---:|---:|---:|---:|---:|
| 100000 / 7 | 0 / 0 | 3.057014e-09 / 0 | -0.0001175882 / 139 | 139 | 139 | 1331 |
| 100000 / 59 | 0 / 0 | 3.057261e-09 / 0 | -0.0001286429 / 148 | 148 | 148 | 1384 |
| 500000 / 7 | 0 / 0 | 3.056176e-09 / 0 | -0.0001155358 / 138 | 138 | 138 | 1325 |
| 500000 / 59 | 0 / 0 | 3.057329e-09 / 0 | -0.0001137335 / 138 | 138 | 138 | 1333 |

第 12 步的 Y=1.8 切片在主预算和两组 MC=500000 上均无负点，但 MC=100000、seed=59 还有 38 个。接近符号转变时仍应保留多预算和独立种子。

以下逐切片统计计入每步、四组预算种子的所有快度。正数表示该指标恶化的切片次数，同一切片可能占多列。

| 方法 | 深度 | 点数 | 宽度 | 新分离负区间 | 回升 | 平段 | 严格递减 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Filon | 0 | 0 | 0 | 0 | 20 | 0 | 20 |
| Gauss24 | 0 | 0 | 0 | 0 | 20 | 0 | 20 |
| Gauss40 | 0 | 0 | 0 | 0 | 20 | 0 | 20 |

[每个切片的差值](results/adaptive_trust_region_restoration/cross_validation/changes_by_slice.csv)和[全部负区间及绝对指标](results/adaptive_trust_region_restoration/cross_validation/slices.csv)保留各组明细。宽度为各负区间首尾网格节点间距之和。

### 早期快度的局部回升

主预算独立 Gauss40 首次在第 9 步观测到 Y=0.2 回升，共 13 对相邻点。首段 k=2.011407–2.041738，累计上升 6.86567e-08。第 13 步四组按上表顺序的回升计数为 63、73、63、67。这违反附加全快度谱形条件。Y=0 初态约束仍独立检查，不能用全局负谱目标的改善替代该检查。

![早期快度的局部恶化](results/adaptive_trust_region_restoration/cross_validation/early_shape.png)

[各组的回升范围、幅度与积分方法对照](results/adaptive_trust_region_restoration/cross_validation/early_shape.csv)列出逐步结果。

## 限制下降的因素

共有 4 个主线提议被拒绝，按主要原因计为 {'gamma_extremum': 4}。其中 4 个在初态阶段终止。第 6 步写入完整检查点后主动中断并恢复。第 7 步起，针对之前出现的点间超限，在 r=1e−5 至 1.25e−5 增加 1601 个 log-r 探针，并在此前超限峰附近各加 101 点用于求解。原始网格、全段极值和正式阈值继续独立验收。

| 步 | 有效递减行 / γ′ 行 | 原提议上界 | 有约束预测 | 移除初态谱递减 | 移除 γ′ | 活跃行条件数 |
|---:|---:|---:|---:|---:|---:|---:|
| 4 | 10 / 310 | 0.002300048 | 0.002284667 | 0.002299333 | 0.002285382 | 36880.62 |
| 5 | 12 / 314 | 0.002174461 | 0.002146445 | 0.002172746 | 0.002148158 | 33335.55 |
| 6 | 11 / 314 | 0.001024878 | 0.001011789 | 0.00102406 | 0.001012606 | 33340.54 |
| 7 | 26 / 322 | 0.001987422 | 0.001914409 | 0.001956108 | 0.001945925 | 52460.71 |
| 8 | 37 / 326 | 0.003731464 | 0.003336577 | 0.003458028 | 0.003611799 | 51281.4 |
| 9 | 53 / 327 | 0.003278459 | 0.002775944 | 0.002915874 | 0.003137281 | 52973.65 |
| 10 | 58 / 328 | 0.002848842 | 0.002274577 | 0.002432396 | 0.002697999 | 56037.49 |
| 11 | 62 / 329 | 0.002444102 | 0.001836002 | 0.002010359 | 0.00228605 | 57020.76 |
| 12 | 65 / 329 | 0.002063792 | 0.001465308 | 0.001648231 | 0.001910203 | 55156.06 |
| 13 | 68 / 330 | 0.001826282 | 0.00121747 | 0.001410438 | 0.001669196 | 56907.99 |

归一化工作集的 stationarity、primal、dual、complementarity 无穷范数最大值分别为 1.51e-07、2.98e-16、0、2.78e-14。条件数使用归一化正乘子行矩阵的最大与最小奇异值之比。完整分族对照见 accepted_updates/bottlenecks.csv。固定边界始终消元。

第 4 步移除初态谱递减约束的局部预测增益超过移除 γ′ 的增益。γ′ 尽管有大量活跃行，对有限步的限制还体现在点间极值导致的拒绝和重解。工作集行数、乘子和非线性可行性反映不同信息。单族对照未审计或演化，不能作为可行更新。

正乘子行的最大条件数为 5.702e+04。用 FP64 SVD 在相同活跃等式平面上独立检查舍入误差。保持原 L2 乘子，以归一化变量计，平面投影与保存方向的最大 L2 偏差为 3.59e-07，相对预测下降的最大差异为 1.22e-07。这只检查给定工作集的数值敏感性，未检验改变活跃集后的全局最优性。

全行初态 JVP 复核覆盖 10 步。最大全行正式线性残差为 2.411e-38（initial_N_nondecreasing）。保留内侧余量的辅助目标最大超量为 1.88324（第 12 步，Y0_strict_decrease）。原算法在完整非线性审计通过后允许结束工作集分离，并不保证每一行都留足辅助缓冲。饱和尾部线性 N 单调性残差有极小正值，对应 r≈721–804、N 已接近 1 的相邻等值点，方向差远低于该处的 FP64 间距。实际振幅逐点非减。分族数据见 accepted_updates/linearized_rows.csv。

第 13 步单独移除初态严格递减、γ′ 的预测增益分别为 +15.850%、+37.104%。第 8 步起方向已明显位于信赖域内部，即使 ρ 仍高也未继续盲目扩大。应同时观察两类约束的耦合和投影保留率。

## 径向贡献与成本

各步 r 在 1–4 GeV⁻¹ 内的 |G·δN| 占比为 94.639%–97.008%。峰值从 2.97635 移至 2.87008。同一范围的未投影 logits 预测份额从 94.270% 变为 95.014%。每步分位点按当步贡献重新计算。

从第 3 步起，逐步 G·δN 预测下降之和为 0.02026233779，第 3 步梯度对累计变化预测为 0.02943508777，实际动态下降为 0.01922335695。含前三步的三个量分别为 0.02113638543、0.03092256434、0.02009444195。全程直接求离散内积，不再乘径向测度。固定原始与当步初态两套分区的有利、抵消贡献见每步 regions.csv。

用同一 before 梯度做局部度量对照。自由振幅的欧氏负梯度提议在各点的预测份额正比于 G²，独立 logits 下则正比于 (G·dN/du)²。第 4 步在 1–4 区间的份额从 3.307% 变为 94.270%，实际受约束更新为 94.639%。振幅和 logits 灵敏度峰的 Jacobian 分别为 9.21832e-07 和 0.082949。固定节点只占该步原始 G² 总和的 0.060%。初期的集中主要由真实梯度和 logits 度量共同决定，物理约束进一步筛选形状及幅度。振幅欧氏方向只作代数比较，未当作可行更新。

贡献窗口左端从 1.1994 到 1.2898，右端从 3.5697 到 3.4422 GeV⁻¹。本次未见主要贡献转移到极小半径或深饱和尾部。分位点来自离散节点，窗口收窄不等于对应动力学只作用于该区间。

![度量对照](results/adaptive_trust_region_restoration/radial_attribution/metric.png)

![贡献迁移](results/adaptive_trust_region_restoration/radial_attribution/migration.png)

[第 4 步的径向场与活跃乘子](results/adaptive_trust_region_restoration/radial_attribution/step_04/fields.png) · [分区贡献](results/adaptive_trust_region_restoration/radial_attribution/step_04/regions.png)
[第 5 步的径向场与活跃乘子](results/adaptive_trust_region_restoration/radial_attribution/step_05/fields.png) · [分区贡献](results/adaptive_trust_region_restoration/radial_attribution/step_05/regions.png)
[第 6 步的径向场与活跃乘子](results/adaptive_trust_region_restoration/radial_attribution/step_06/fields.png) · [分区贡献](results/adaptive_trust_region_restoration/radial_attribution/step_06/regions.png)
[第 7 步的径向场与活跃乘子](results/adaptive_trust_region_restoration/radial_attribution/step_07/fields.png) · [分区贡献](results/adaptive_trust_region_restoration/radial_attribution/step_07/regions.png)
[第 8 步的径向场与活跃乘子](results/adaptive_trust_region_restoration/radial_attribution/step_08/fields.png) · [分区贡献](results/adaptive_trust_region_restoration/radial_attribution/step_08/regions.png)
[第 9 步的径向场与活跃乘子](results/adaptive_trust_region_restoration/radial_attribution/step_09/fields.png) · [分区贡献](results/adaptive_trust_region_restoration/radial_attribution/step_09/regions.png)
[第 10 步的径向场与活跃乘子](results/adaptive_trust_region_restoration/radial_attribution/step_10/fields.png) · [分区贡献](results/adaptive_trust_region_restoration/radial_attribution/step_10/regions.png)
[第 11 步的径向场与活跃乘子](results/adaptive_trust_region_restoration/radial_attribution/step_11/fields.png) · [分区贡献](results/adaptive_trust_region_restoration/radial_attribution/step_11/regions.png)
[第 12 步的径向场与活跃乘子](results/adaptive_trust_region_restoration/radial_attribution/step_12/fields.png) · [分区贡献](results/adaptive_trust_region_restoration/radial_attribution/step_12/regions.png)
[第 13 步的径向场与活跃乘子](results/adaptive_trust_region_restoration/radial_attribution/step_13/fields.png) · [分区贡献](results/adaptive_trust_region_restoration/radial_attribution/step_13/regions.png)

从首次成功恢复到主循环退出的实测时间为 5381.992 秒，按当前观测时段的单位 wall time 降幅为 3.57179e-06/s。单进程峰值分配 4699.3 MiB。各环节见 performance/components.csv 和 events.jsonl。并行诊断与正式计算共享显卡，组件计时有重叠。不能将下降量倍数当作运行速度倍数。

| 明细（秒） | QP | 初态审计 | 初态独立复核 | 主预算正向 | 主预算独立复核 | 其余三组正向 | 其余三组复核 | 重放 | 反向 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 主线含扫描 | 305.31 | 1.71 | 625.09 | 761.13 | 238.90 | 2732.73 | 519.06 | 27.55 | 891.12 |
| 限制组增量 | 333.38 | 4.26 | 157.54 | 600.87 | 148.95 | 379.50 | 46.30 | 0.00 | 0.00 |

计时仅累计已记录的组件，初态独立积分含缓存命中。限制组 A 复用同一条扫描轨迹。另列物理诊断的墙钟时间如下。

- results/adaptive_trust_region_restoration/long_rapidity_validation/original 的 long_formal 用时 81.38 秒
- step_03 的 response 用时 21.86 秒
- step_04 的 response 用时 22.70 秒
- radial_ablation 的 radial_ablation 用时 318.39 秒
- chain 的 response 用时 377.09 秒
- radial_ablation 的 radial_ablation 用时 1220.23 秒
- ablation 的 response 用时 43.57 秒
- results/adaptive_trust_region_restoration/long_rapidity_validation/step_03 的 long_formal 用时 50.25 秒
- step_03 的 long_run 用时 434.61 秒
- results/adaptive_trust_region_restoration/long_rapidity_validation/step_04 的 long_formal 用时 56.85 秒
- step_04 的 long_run 用时 408.34 秒
- results/adaptive_trust_region_restoration/long_rapidity_validation/step_13 的 long_formal 用时 49.99 秒
- step_13 的 long_run 用时 246.47 秒

long_run 包括对应的 long_formal。限制组本地检查、动态演化与上述组件亦有重叠。分项不能相加作为总耗时。

历史前三步的实测下降速率为 0.000871085/2204.81 = 3.951e−7/s。本次计入扫描、拒绝和恢复的主线下降速率约为历史的 9.04 倍。起点、诊断并发和运行流程有差异，因果对照限于同一起点的半径扫描。到本报告统计时实验总时长约为 5666.7 秒。

## 复现与限制

[完整回归](results/adaptive_trust_region_restoration/performance/tests_full_final.log) `65 passed in 110.33s (0:01:50)`。
[独立磁盘核对](results/adaptive_trust_region_restoration/performance/verification.json)覆盖 10 次新增接受、58 份完整重放和 4 条长轨迹。回归测试通过不代表物理或动态梯度验收通过。

使用原工作区的 FP64 CUDA 环境、原始 .pt 文件、Filon plan 与 replay。命令会跳过已完成的演化，主链与对照独立保存。大体积 .pt 仅保存在本地。报告的数组、梯度、离散采样网格和步长已纳入版本管理。独立调用瓶颈分析时曾缺少第 11 步的分族对照，现会先补齐缺失对照。新增脚本及测试文件通过 Ruff。原约束脚本既有长行警告见 lint_review.log。

```bash
export PYTHONPATH=src:.testdeps:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 TORCH_CUDA_ARCH_LIST=12.0
python scripts/adaptive_restoration.py --updates 10
python scripts/radial_ablation.py
python -c 'from radial_ablation import Run, small_control; small_control(Run())'
python scripts/restoration_response.py step_03 step_04 chain ablation
python scripts/restoration_long.py original step_03 step_04 step_13
python scripts/verify_adaptive_restoration.py --scan-linear
python scripts/verify_adaptive_restoration.py
python scripts/report_adaptive_restoration.py
python -m pytest -q
```

各闭合轨迹另存 importance_edges.npz，步长与采样指纹见 record.json，历史第 3 步在 trust_region_scan/history_3 下。独立 CPU 验证首先调用 torch.set_default_dtype(torch.float64)，再创建 SobolEngine。初次复核只在 draw 指定 FP64，发现首点的 6 个分量有差异，已定位到引擎构造所用默认类型。原演化从构造前即为 FP64。逐个 epoch 复核的样本、prepared geometry 与本地文件哈希见 performance/verification.json。

历史真实初态的 85 个 RK stage 固定重放方向检查已通过。生产动态分支 571 点、MC=100000 的 Y=2、4、10 严格方向验收仍有失败，MC=500000 对应大规模基准仅计时，详见 [验收记录](VALIDATION.md)。acceptance_gate 保持原状态。VJP 仅对固定 accepted steps、采样、importance grid 与局部分支求导。没有长快度反传、神经网络训练、HERA 拟合或 C² 优化。扫描首次接受步为恢复反向图进行一次必要的固定 replay，轨迹逐点相同。原始长快度脚本缺少 Path 导入、B 组最初冲突日志的 NumPy 整数序列化错误均已修复。早期单测的合成 33 点网格未覆盖尾部 taper，改为 160 点后复测。原始报错、中断和不完整计时保留在 performance/。

[径向对照](RADIAL_ABLATION.md) · [响应机制](BK_RESPONSE_MECHANISM.md) · [长快度检查](LONG_RAPIDITY_VALIDATION.md)
