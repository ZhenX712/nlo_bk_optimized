# 严格梯度验收状态

历史 gate 的容差保持 atol=2×10⁻⁶、rtol=5×10⁻⁴。在新的独立目录重跑，原始结果不覆盖。完整方向为三个随机方向和小r、过渡区、大r各一个局部方向，中心差分 eps=2×10⁻⁵。旧0.8倍MV初态仅作为历史测试输入，不用于修正器或网络迁移的物理起点。

|MC|Y|状态|已完成方向|失败方向|
|---:|---:|---|---:|---|
|100000|2|failed|6|random_0|
|100000|4|passed|6||
|100000|10|passed|6||
|500000|2|failed|6|random_0|
|500000|4|failed|6|random_0|
|500000|10|passed|6||

上述 gate 固定 Sobol/importance 和RK接受步长，但保留动态UV与其他核分支。历史目标对轨迹线性，不涉及Top-K或正部Loss集合切换。冻结诊断逐stage记录原cut_diagnostics，分别冻结UV和其他分支，并报告解析VJP残差。Y=10会选择实际最差方向，不沿用已经通过的方向。

冻结诊断 y2，方向 未记录，状态 running。

fresh动态方向检查另外重新适应importance和RK步长，不将这些决策视作可微。实际fresh下降、固定分支一致和严格历史gate分别报告。未完成的方向不能计通过，修正器下降和小规模网络回传测试均不替代此验收。

[原始新 gate](results/spectral_refiner/gradient_acceptance) · [逐方向失败](results/spectral_refiner/analysis/gradient_gates.json)
