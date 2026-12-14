# Phase4 联合标量精调：被最小梯度验证阻塞

**没有启动联合参数更新：0 次 optimizer.step，0 次动态候选，0 次接受。**

当前正式接续点仍为 b14a280 的 phase4_y0_ordering/final.pt、iteration16。源 checkpoint 未覆盖。代码已打通可训练 log(C2) 并实现联合约束搜索，但本次真实预算的 C2 方向检查没有通过，不能报告谱形改善。

|量|原始/当前（未更新）|
|---|---:|
|网络自由参数|15914|
|C2|0.6793682990014769|
|sigma0|80.0000004|
|原训练 Loss|2.2614702887377316|
|原训练 Loss 硬上限|2.2999|
|初态原硬约束|通过|
|五快度正性+严格递减 Loss|12.4909098960152|
|含三组排序的联合谱 Loss|23.4255262651383|

## 已验证的链路

- 上层公开接口直接透传 FP64 log_c2 Tensor；旧固定 C2 接口保留。
- fresh adaptive 使用当前实际 C2 建立新 state / importance 资源；实际评估 C2、采样适应 C2、nominal config 与 replay 使用情况独立记录。
- 网络谱梯度范数 7038.837188975917；dL谱/dlog(C2)=-231.8287543834635。
- dL原始/dlog(C2)=-0.006977748326714748；dL原始/dlog(sigma0)=3.5075025423517183；均为有限 FP64。
- sigma0 与 BK Loss 无直接连接。原训练 Loss 仍来自原冻结 DIS 路径，不是重算的真实 HERA chi2。
- 同一 replay 的 forward 最大差 0；完整参数谱梯度相对差 1.115823e-10；最大绝对差 3.392815e-07；log(C2) 梯度相对差 1.528301e-10。

## 未通过的代表性 C2 方向检查

保持同一采样、importance grid、接受步长及基准实际 Loss cotangent。容差始终为 2e-6 + 5e-4*abs(解析值)，没有放宽。

|分支设置|h|中心差分|绝对误差|相对误差|结果|
|---|---:|---:|---:|---:|---|
|动态 UV，固定 replay|1e-5|-232.006526918|0.17777253|0.076683%|失败|
|动态 UV，固定 replay|3e-06|-216.730186411|15.098568|6.512811%|失败|
|动态 UV，固定 replay|1e-06|-237.318310692|5.4895563|2.367936%|失败|
|冻结 UV，其余原分支动态|1e-05|-231.169565839|0.65918854|0.284343%|失败|

仅冻结 UV 时，基准 trajectory、spectrum 与原 replay **逐位相同**。冻结 UV 后仍有偏差，因此不能将全部误差归于 UV cut。

## 具体分支证据与尚未分离的残差

完全冻结已有插值分支的 +h 重放完成；-h 重放失败：基准 S=1-N>0 的节点进入 S<=0，使固定的正对数分支超出定义域。没有以裁剪、nan_to_num 或更改核的方式掩盖。

仅冻结 UV 的 -h 记录 9 个 RK stage 发生 16 次输入分支标志变化；+h 没有此类标志变化。首次见 step34/first。

实际输出中的首个相同类型跨界位于 Y≈6.8，r=775.3069627190339，baseline N=0.9999999999999628、S=3.7192471324942744e-14，-h trial N=1、S=0。另见 Y≈7.2、7.4。详见 validation/branch_summary.json。

**尚未定量分离其余分支切换、FP64 相消与解析 backward 残差。**当前证据不能认定 CUDA VJP 错误，也不能认定偏差全部来自分支。遵守本轮不重开发 solver、不扩大历史验收的范围，停止训练。

## 标量条件数与初始化

原 dlog(C2)/draw≈0.553225845，未明显饱和；dlog(sigma0)/draw≈5e-9，接近下界且强烈饱和。物理 log 坐标绕开 raw sigmoid 饱和，保持原物理区间，不放宽边界。sigma0 仍受 80 下界限制。

廉价全区间 sigma0 检查的最优位置在下界内侧，原 Loss 仅改善 1.75375101e-8。检查后已恢复原值；没有把这一诊断作为训练更新。

joint_initialization_unoptimized.pt 保存原始 legacy 网络、精确 joint_state、原始 optimizer_state 和转换坐标后的 optimizer_state；明确标记 unoptimized。不是接受候选，不存在本轮 final.pt。

## 五个目标快度与排序基准

以下全部为未改变的 iteration16、100000/seed7 实际结果。

|Y|负谱|floor违规|回升|严格递减违规|平段|最小谱|
|---:|---:|---:|---:|---:|---:|---:|
|2|0|0|0|0|0|1.64064975605e-09|
|4|0|0|0|0|0|1.87810759762e-09|
|6|0|0|0|0|0|1.49974100161e-09|
|8|0|0|0|0|0|2.69581760858e-11|
|10|505|505|316|316|0|-5.01435255937e-09|

|实验性排序|Loss|违规点|最大归一化违规|
|---|---:|---:|---:|
|0_2|8.45178772339|645|1.99728297164|
|2_4|0.0793729627152|1041|0.185634115014|
|0_4|0.795456193743|746|0.607399627655|
|0_6|0|0|0|
|0_8|0|0|0|
|0_10|0|0|0|

排序仅在 k=[2,11]、margin=0，max+Top32+全窗口平方项；没有启动 1% 分支。

## 实际耗时与限制

缓存 fresh forward 102.363s，缓存 combined backward 152.233s；checkpoint backward 232.426s。训练缓存路径反向 RHS 重算次数为 0；两种模式各执行 200 次 K1 和 200 次 K2/Kf VJP。

缓存峰值分配显存 4.093 GiB。含验证失败与定位的总墙钟约 69.42 分钟；并非优化迭代耗时。

没有最终接受候选，因此未新增 500000 点演化；没有 HERA 重拟合、径向分析、核分解、中间快度优化或历史全量梯度验收。生产物理核、UV cut、积分定义、正式阈值和 acceptance_gate 均未改动。

## 运行记录

```bash
python -u scripts/phase4_joint_scalars.py --updates 5
python -u scripts/phase4_joint_scalars.py --continue-validation --updates 5
python -u scripts/phase4_coupling_branch_check.py --output <experiment>
python -u scripts/phase4_coupling_branch_check.py --output <experiment> --uv-only
```

全部命令使用 FP64 CUDA 环境、PYTHONPATH=src:.testdeps:scripts，MC=100000、seed7、Ymax10；mask 诊断仅验证同一 C2 方向。
