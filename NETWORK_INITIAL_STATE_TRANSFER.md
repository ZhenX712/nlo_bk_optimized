# 真实网络初态迁移（experimental）

用户要求修正后真实总 HERA χ² 不允许增加。各网络保持原固定 C²、σ₀ 和全部权重，优化对象为完整径向初态。网络输入取自原真实输出归档并核对 checkpoint 和 export SHA256。以前训练导出的 χ² 与本轮真实 BK+DIS 的 χ² 分别保存。

筛查 29 个不同 checkpoint，8 个通过当前初态及连续 gamma 审计，优先选取三个通过者。初轮未入选及数值失败结果保留在 network_selection_v1。

|候选|固定 C²|网络与 checkpoint|实际状态|接受数|
|---|---:|---|---|---:|
|1|0.9088159192344945|/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase3/last.pt|no_confirmed_target|0|
|2|0.6793682990014769|/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase2_restart_y0_logconcave/phase3/last.pt|no_confirmed_target|0|
|3|0.6819548915424267|/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase2_restart_y0_logconcave/provenance/phase3_before_smooth_rescue_0309/last.pt|no_confirmed_target|0|
|4|0.6524856432133814|/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase3_y0_feasible_then_chi2/verified_margin/last.pt|no_confirmed_target|0|
|5|0.5987107598643884|/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase3_logconcave_y0_only_strict3/last.pt|no_confirmed_target|0|
|6|0.654439784557069|/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase3_y0_feasible_then_chi2/alternate_initialization/last.pt|运行中 / 未完成|0|

DirectHERA 复用冻结的生产 DIS、相关 HERA 协方差与407点选择，真实 FP64 BK 演化至Y=10，固定C²与σ₀、不更新网络。相关系统误差仍按原χ²定义解析消元。独立HERA审计保留原生产DIS精度分派，包括float32表与cuda_accurate内部计算；它不属于本轮全FP64 BK/Filon梯度链的验收。每个候选需通过 χ²_after≤χ²_before 才接受。积分未收敛计数单列，点估计下降不等价于已取得独立积分收敛证书。未完成实际 χ² 的候选不宣称保留拟合质量。

首批三个输出来自真实 checkpoint，其中两个属于同一训练轨迹的不同阶段，不能视作三个独立网络族。其余初态审计通过者另做真实BK目标筛查。没有可靠恢复目标时保留原初态，零Loss不作为有效更新。

[来源与全部筛查](results/spectral_refiner/network/screen_all.json) · [真实迁移结果](results/spectral_refiner/network)
