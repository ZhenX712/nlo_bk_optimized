# 真实网络初态迁移（experimental）

修正记录：新增包装层曾漏传method，导致部分fresh诊断、网格收敛及HERA预计算误用fixed模式。受影响结果已撤回并单独封存，当前统计排除这些数据；六次接受更新及历史replay/冻结诊断显式使用adaptive，不受影响。[完整撤回记录](results/spectral_refiner/protocol_invalid_fixed_default_1933/INVALIDATION.json)。另发现Sobol首点缓存受默认dtype影响，FP64 draw本身不足以保证首点FP64；接口现使用FP64采样作用域并恢复调用者默认dtype，原有效接受链及历史测试全程默认FP64。[实测证据](results/spectral_refiner/performance/Sobol_default_dtype_diagnostic.json)。

用户要求修正后真实总 HERA χ² 不允许增加。各网络保持原固定 C²、σ₀ 和全部权重，优化对象为完整径向初态。网络输入取自原真实输出归档并核对 checkpoint 和 export SHA256。以前训练导出的 χ² 与本轮真实 BK+DIS 的 χ² 分别保存。

筛查 29 个不同 checkpoint，8 个通过当前初态及连续 gamma 审计，优先选取三个通过者。初轮未入选及数值失败结果保留在 network_selection_v1。

|候选|固定 C²|网络与 checkpoint|实际状态|接受数|
|---|---:|---|---|---:|
|1|0.9088159192344945|/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase3/last.pt|no_confirmed_target|0|
|2|0.6793682990014769|/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase2_restart_y0_logconcave/phase3/last.pt|no_confirmed_target|0|
|3|0.6819548915424267|/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase2_restart_y0_logconcave/provenance/phase3_before_smooth_rescue_0309/last.pt|no_confirmed_target|0|
|4|0.6524856432133814|/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase3_y0_feasible_then_chi2/verified_margin/last.pt|no_positivity_or_strict_target_in_primary_screen|0|
|5|0.5987107598643884|/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase3_logconcave_y0_only_strict3/last.pt|no_confirmed_target|0|
|6|0.654439784557069|/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase3_y0_feasible_then_chi2/alternate_initialization/last.pt|no_positivity_or_strict_target_in_primary_screen|0|
|7|0.5985116904222239|/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase3_y0_feasible_then_chi2/last.pt|no_positivity_or_strict_target_in_primary_screen|0|
|8|0.8844104334484844|/home/a/xie/nlobk_formal/3phase_gamma_monotone/results/monotone_gamma_seed_22_uv_fixed/phase3/last.pt|no_positivity_or_strict_target_in_primary_screen|0|

DirectHERA 复用冻结的生产 DIS、相关 HERA 协方差与407点选择，真实 FP64 BK 演化至Y=10，固定C²与σ₀、不更新网络。相关系统误差仍按原χ²定义解析消元。独立HERA审计保留原生产DIS精度分派，包括float32表与cuda_accurate内部计算；它不属于本轮全FP64 BK/Filon梯度链的验收。每个候选需通过 χ²_after≤χ²_before 才接受。积分未收敛计数单列，点估计下降不等价于已取得独立积分收敛证书。未完成实际 χ² 的候选不宣称保留拟合质量。

首批三个输出来自真实 checkpoint，其中两个属于同一训练轨迹的不同阶段，不能视作三个独立网络族。其余初态审计通过者另做真实BK目标筛查。没有可靠恢复目标时保留原初态，零Loss不作为有效更新。

network_5 的共同违规点为 84，其中本轮重点多精度检查 64 个区间，离散证据批准 0 个。待复核不等于原物理验收通过。

500000点追加复核批准 0/64 个区间；径向和快度细化的最大归一化差分别为 0.000589117、0.0116054。

固定原importance和采样点的replay对照仍有效，列表仅报告该控制实验；fresh网格结论以修复后的adaptive重跑为准。

|Y|共享采样径向差|共享采样半步差|
|---:|---:|---:|
|2.8|1.55967e-05|0.011731|
|3.0|2.58346e-05|0.0117888|

该固定配置对照不替换原生产forward或恢复目标的收敛要求。[初始共享几何RHS](results/spectral_refiner/network/network_5/strict_review/rhs_grid_diagnostic.json) · [已撤回的旧fresh比较](results/spectral_refiner/protocol_invalid_fixed_default_1933/INVALIDATION.json)

|网络|已完成HERA唯一理论点|总χ²是否完成|
|---|---:|---|
|1|48|False|
|2|0|False|
|3|0|False|

尚无接受的网络初态修正，不能以未改变的初态或已算出的基准χ²宣称HERA质量保持已通过修正实验。其余基准及前后比较未完成项保留原始缓存和恢复命令。

独立HERA基线预计算已暂缓：首批三个网络没有经过确认的修复目标，当前没有修正后状态可做χ²接受比较。保留真实adaptive长轨迹、部分DIS积分及恢复命令；这项预计算不计为完整HERA验收。

[来源与全部筛查](results/spectral_refiner/network/screen_all.json) · [真实迁移结果](results/spectral_refiner/network)
