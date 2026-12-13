# 局部谱平滑性目标验证（experimental）

修正记录：新增包装层曾漏传method，导致部分fresh诊断、网格收敛及HERA预计算误用fixed模式。受影响结果已撤回并单独封存，当前统计排除这些数据；六次接受更新及历史replay/冻结诊断显式使用adaptive，不受影响。[完整撤回记录](results/spectral_refiner/protocol_invalid_fixed_default_1933/INVALIDATION.json)。另发现Sobol首点缓存受默认dtype影响，FP64 draw本身不足以保证首点FP64；接口现使用FP64采样作用域并恢复调用者默认dtype，原有效接受链及历史测试全程默认FP64。[实测证据](results/spectral_refiner/performance/Sobol_default_dtype_diagnostic.json)。

正性 residual 为 (floor−S)/scale，严格递减 residual 为 ΔS/(Δln k·slope_scale)+margin，完全沿用原定义。每片使用最大正部平方与 Top-32 正部平方均值，联合目标保留各片和及最坏片。平段会产生严格 margin 违规，正但回升的谱优先恢复严格递减。

平滑诊断只在连续五个谱值都为正时取 log。先求有效斜率 −Δln S/Δln k，再对其取三阶非均匀 log-k 差商并以局部宽度三次方无量纲化。二次有效斜率的正常变化被保留。至少三个相邻交替变化才进入高频异常候选，不指定固定幂律或零物理曲率。

证据来自四预算/seed配置、Gauss24/40、571与1141径向节点，以及0.2与0.1快度输出步长的真实 forward。信号须超过观测误差四倍，另传播 FP64 对数、Bessel 参数与求和相消误差。证据门槛只控制目标支持，正式物理阈值不变。非正谱不取 log，高动量数值未解析区域不产生平滑训练梯度。

实际检查得到 3537 个满足基本收敛证据的点，其中 0 个符合重复交替标准。详细位置和误差见 [证据](results/spectral_refiner/smoothness/evidence.npz)。

真实网络输出另做相同证据检查，零合格目标不计为修复成功。

|网络|完成|合格重复交替点|
|---|---|---:|
|1|是|0|
|2|是|0|
|3|是|0|

公共目标的正性、严格递减与平滑性 VJP、非正谱处理以及神经网络参数回传均有独立回归测试。合成函数测试只验证定义和导数，不替代实际初态的物理验收。
