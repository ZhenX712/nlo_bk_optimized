# Differentiable BK Spectral Refiner（experimental）

修正记录：新增包装层曾漏传method，导致部分fresh诊断、网格收敛及HERA预计算误用fixed模式。受影响结果已撤回并单独封存，当前统计排除这些数据；六次接受更新及历史replay/冻结诊断显式使用adaptive，不受影响。[完整撤回记录](results/spectral_refiner/protocol_invalid_fixed_default_1933/INVALIDATION.json)。另发现Sobol首点缓存受默认dtype影响，FP64 draw本身不足以保证首点FP64；接口现使用FP64采样作用域并恢复调用者默认dtype，原有效接受链及历史测试全程默认FP64。[实测证据](results/spectral_refiner/performance/Sobol_default_dtype_diagnostic.json)。

公共接口位于 [spectral_refiner](src/nlo_torch/spectral_refiner)。输入为完整 FP64 N0 Tensor 或 CSV、NPZ、可信本地检查点，显式提供 r、k、固定 C² 对应的 BKConfig 和原正式物理配置。evaluate 保留输入计算图，直接执行真实 BK 与原 Filon。refine 冻结初态生产者，以完整自由网格执行已有物理振幅 B、QP、信赖域与向内保护。参数化保持精确饱和与最小半径边界。

优化后输出 N0、NrY、谱、初态审计、全部配置逐切片审计、梯度、径向贡献以及接受和失败记录。独立四配置 MC=100000/500000、seed=7/59 与独立 Gauss24/40 为最终接受的必要条件。原正式 floor、margin、gamma 和 gamma 非增定义保持原样。没有对 Y>0 加 gamma 约束。

第 41 步完整封存于 [regression41](results/spectral_refiner/regression41/manifest.json)。公共接口重新计算的初态、轨迹和谱逐位相同，完整 VJP 相对差 9.813e-15，Loss 为 0.0126939397063。

修复后另做不带replay的真实adaptive接口回归：轨迹最大差0，谱最大差0，全初态VJP相对差1.234e-14。

|分支|完成状态|接受数|目标值变化|负谱点变化|
|---|---|---:|---|---|
|positivity|improved|2|0.0126939397 → 0.0124009959|352 → 348|
|positivity continuation|improved|1|0.0124009959 → 0.0116612419|348 → 333|
|strict|improved|3|2.72691929 → 2.57325638|352 → 301|
|smoothness|未启动：无确认目标|0|尚无接受|尚无接受|

严格递减分支重新计算 Ymax=3.4 的轨迹与伴随。使用 Y=1.2、1.4、3.2、3.4 的独立 focused 目标与代表性签名残差 VJP，额外保护全输出正性、已通过的低快度谱形和全部初态正式条件。全输出正性与Y≤1.4已通过的递减区间逐点保护；更高快度保护已整体通过的递减切片，不能用全网格平均抵消恶化。

这里的 accepted 表示受保护的真实下降更新通过本轮接受条件，不表示全快度、全动量物理验收已经通过。正性与谱形分支独立从41步开始，不能将两条分支的更新次数相加后视作同一条物理轨迹。

|Y|focused 谱形目标 before → after|回升区间 before → after|最大残差 before → after|
|---:|---|---|---|
|1.2|0.05435641 → 0.03979812|90 → 83|0.1683408 → 0.144527|
|1.4|0.3505597 → 0.3148947|153 → 149|0.4218296 → 0.3999479|
|3.2|1.054874 → 1.012461|236 → 234|0.7285549 → 0.7138051|
|3.4|0.2122561 → 0.193641|155 → 151|0.3281234 → 0.3135081|

上表为100000点、seed7的原Filon；全部四配置、三积分方法的逐快度变化见[接受态指标](results/spectral_refiner/analysis/accepted_metrics.csv)。仍有违规时只报告部分改善。

选择恢复目标前，对独立配置和积分方法执行 restore、protect、uncertain 分类。严格递减只使用基准中一致违规的支持，已通过的正性条件、指定低快度递减区间及整体通过的递减切片由非线性验收保护。平滑性必须有独立离散与积分证据。零 Loss 或零有效梯度不计为下降成功。

新优化接口仍是实验适配层，需要源代码工作区及原 Filon/正式审计资源。当前优化与局部多精度验收在原571/8002网格上核验，不能据此声称任意网格上的优化已通过验收。evaluate 可使用与输入网格一致的独立 Filon plan。精确 N=0 可进入 BK evaluate，但当前正式 log-N gamma 样条在该处无定义，refine 会明确失败，不替换为 epsilon。多精度局部接口保留原 log-N 上截断，对截断根分段；80/128/256 bit 的积分与符号单独检查，不能把根位置末位不稳定当作已收敛。原严格梯度 gate 仍需独立判断。

positivity continuation 从本轮最近接受状态继续，没有重新从41步开始。前两次接受记录中的 seconds 仅含当时记录的后更新梯度开销；完整 forward、QP、独立积分和墙钟事件保存在各自 record.json、proposal.json 与 events.jsonl，不能将该字段误作全部实验成本。

物理振幅 B 保留原0.001度量阻尼，正式约束不变。Tensor evaluate 保留生产网络计算图；refine 冻结生产者，QP、候选选择、采样适应与接受步长选择不参与求导。完整自由度由每个输入的固定节点确定，第41步为566维，所选网络因精确饱和节点不同而具有506、526、524维。

输出目录与完整初态、网格和物理配置绑定，输入改变时拒绝复用缓存。数值复核后的目标支持单独保存，resume不重新启用已排除区间。失败记录按次归档。大型Torch replay及Filon plan按原仓库约定保存在本机；Git中的NPZ、指标与SHA256不能替代这些大型运行依赖。

接口会暂时进入FP64默认dtype作用域以初始化采样，并在返回或异常时恢复调用者dtype；同一进程并行修改PyTorch默认dtype的使用方式尚未认证。

```python
from pathlib import Path
from nlo_torch.spectral_refiner import RefinerConfig, SpectralRefiner

cfg = RefinerConfig(output=Path('results/my_refinement'),
                    physics=formal_physics, bk=bk_config,
                    maxy=3.4, objective='auto')
api = SpectralRefiner(r, k, cfg, plan=formal_filon_plan)
flow, spectrum = api.evaluate(N0)  # 完整FP64 Tensor计算图
result = api.refine(N0)           # 冻结生产者的独立约束修正
```

长快度终态按实际完成情况列出。原正式窗口与全输出验收分别判断。

|分支|seed|正式窗口|全快度正性|全快度严格递减|负谱点|严格违规|
|---|---:|---|---|---|---:|---:|
|positivity|7|True|False|False|337|3064|
|positivity|59|True|False|False|337|3061|
|positivity continuation|7|True|False|False|314|3056|
|positivity continuation|59|True|False|False|314|3056|
|strict|7|True|False|False|300|3032|
|strict|59|True|False|False|297|3027|

[径向五联图](results/spectral_refiner/analysis/figures/spectral_refiner_strict_update_03_try_01.png) · [谱形残差局部对照](results/spectral_refiner/analysis/figures/strict_residuals.png) · [完整谱对照](results/spectral_refiner/analysis/figures/spectral_refiner_strict_spectra.png)

[全部提议](results/spectral_refiner/analysis/trials.csv) · [逐谱指标](results/spectral_refiner/analysis/spectra.csv) · [运行命令](results/spectral_refiner/REPRODUCE.md) · [梯度验收](GRADIENT_ACCEPTANCE_STATUS.md)

当前结论：真实正性及指定正谱切片的递减违规可以沿受约束方向继续下降，尚未完全修复；本轮没有完成真实平段的独立修复例。没有经离散证据确认并实际消除的斜率振荡案例。真实网络输出尚无接受更新，HERA质量保持与不同网络间修正能力尚未验证。历史动态UV严格梯度仍失败，暂不具备正式端到端网络训练的验收条件。
