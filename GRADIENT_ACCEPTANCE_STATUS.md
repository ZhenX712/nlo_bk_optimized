# 严格梯度验收状态

修正记录：新增包装层曾漏传method，导致部分fresh诊断、网格收敛及HERA预计算误用fixed模式。受影响结果已撤回并单独封存，当前统计排除这些数据；六次接受更新及历史replay/冻结诊断显式使用adaptive，不受影响。[完整撤回记录](results/spectral_refiner/protocol_invalid_fixed_default_1933/INVALIDATION.json)。另发现Sobol首点缓存受默认dtype影响，FP64 draw本身不足以保证首点FP64；接口现使用FP64采样作用域并恢复调用者默认dtype，原有效接受链及历史测试全程默认FP64。[实测证据](results/spectral_refiner/performance/Sobol_default_dtype_diagnostic.json)。

历史 gate 的容差保持 atol=2×10⁻⁶、rtol=5×10⁻⁴。在新的独立目录重跑，原始结果不覆盖。完整方向为三个随机方向和小r、过渡区、大r各一个局部方向，中心差分 eps=2×10⁻⁵。旧0.8倍MV初态仅作为历史测试输入，不用于修正器或网络迁移的物理起点。

|MC|Y|状态|已完成方向|失败方向|
|---:|---:|---|---:|---|
|100000|2|failed|6|random_0|
|100000|4|passed|6||
|100000|10|passed|6||
|500000|2|failed|6|random_0|
|500000|4|failed|6|random_0|
|500000|10|passed|6||

上述 gate 固定 Sobol/importance 和RK接受步长，但保留动态UV与其他核分支。历史目标对轨迹线性，不涉及Top-K或正部Loss集合切换。冻结诊断逐stage记录原cut_diagnostics，分别冻结UV和其他分支，并报告解析VJP残差。五种stage角色全部归档；error-only midpoint影响自适应接受选择，在固定已接受步长的离散伴随中权重为零。当前100000点Y4/Y10六方向均通过，保留完整证据；额外冻结对照集中于仍失败的100000点Y2和500000点Y2/Y4，不更改gate或阈值。

冻结诊断 y2，方向 random_0，状态 complete。 eps=2e-05，UV项 -0.00133912，其他分支项 0，固定分支残差 1.08562e-06。 eps=1e-05，UV项 -0.0029223，其他分支项 0，固定分支残差 3.57515e-06。

冻结诊断 y4，方向 random_0，状态 complete。 eps=2e-05，UV项 -0.00378249，其他分支项 0，固定分支残差 1.84465e-07。 eps=1e-05，UV项 -0.00320481，其他分支项 0，固定分支残差 2.98007e-06。

500000点Y2诊断复用逐位相同的Y4前缀，状态 complete，解析方向导数 -2.05864109576。

eps=2e-05，UV项 -0.00234667，其他分支项 0，固定分支残差 -1.12333e-06。

eps=1e-05，UV项 -0.00288574，其他分支项 0，固定分支残差 8.65306e-07。

fresh动态方向检查另外重新适应importance和RK步长，不将这些决策视作可微。实际fresh下降、固定分支一致和严格历史gate分别报告。未完成的方向不能计通过，修正器下降和小规模网络回传测试均不替代此验收。

|MC|Y|解析导数|fresh中心差分|实际负梯度下降量|原容差一致|步长变化|采样适应变化|
|---:|---:|---:|---:|---:|---|---|---|
|100000|10|-240.50102|-240.58952|0.0048107907|True|[False, True, True]|[False, True, True]|
|100000|2|-142.95244|-142.93307|0.002859149|True|[False, True, True]|[False, True, True]|
|100000|4|-148.72684|-148.13358|0.0029757772|False|[False, True, True]|[False, True, True]|
|500000|2|-143.07398|-143.61029|0.0028628923|False|[False, True, True]|[False, True, True]|
|500000|4|-148.89265|-149.25764|0.0029833716|False|[False, True, True]|[False, True, True]|

该表使用真实可行负梯度方向，独立于历史六方向门槛。它不将采样适应或接受步长变化归入解析VJP。修正器Top-K及正部活跃集合的全面切换验收仍未完成。

[原始新 gate](results/spectral_refiner/gradient_acceptance) · [逐方向失败](results/spectral_refiner/analysis/gradient_gates.json)
