# Phase4 iteration34 连续优化（experimental）

起点：67389c0；`/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase2_restart_y0_logconcave/phase4_from_phase2_continued/final.pt`，SHA256 `fdc75e77f933dc82fe70274458aa2ae5b13904036355fe2208b222abffd9dce5`。
完整恢复15914个网络参数、标量、静态Loss尺度及reduced-QP控制状态。当前优化器是无动量的stateless reduced-QP；原L-BFGS状态原样归档，未冒充当前状态。
C2=1.104335652482592→1.104335652482592；sigma0在原[80,120]范围有界优化：80→80。

实际有效更新 **4/20**，最终iteration38；停止原因：`four_consecutive_candidates_without_existing_componentwise_feasible_descent`。
原训练Loss **2.03458872073→2.29955698309**；真实BK联合谱Loss **2.11894738296→1.23641006809**（下降41.650%）。

## 保持的定义与条件

FP64、571径向节点、8002动量节点、MC100000/seed7、Ymax10、stage_cache及exact-zero skipping不变。原floor=1e-12、严格递减margin=1e-4、归一化、max+Top32、静态校准及排序窗口[2,11]的0→2/2→4/0→4零margin均不变。Y0正性与严格递减仍保护；其他已满足排序受保护。
原训练Loss上限2.2999、源NC/charm质量、gamma上界/非增、small-r、初态单调及输入域继续审计。未重新加入Phase3额外谱对数曲率，未添加平滑Loss。
两Loss方向有冲突但仍通过已有拟合保护的有效步骤数：4。
本轮拟合硬上限：NC≤2.3、charm≤3.0、总Loss≤2.2999。三个上限显式加入QP：True。仅本轮按授权调整NC；历史验收结果保持原样，不追溯改为通过。

## 每次有效更新

|iteration|原训练Loss|BK联合Loss|正性Loss|严格递减Loss|三个排序合计|参数步长|梯度范数|预测下降|实际下降|C2|sigma0|NC|charm|
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|35|2.173854546|1.566787385|0.66213776|0.22865545|0.67599418|0.002|302.1159|0.6042319|0.55216|1.10433565248|80|2.114555911|2.893089607|
|36|2.237585574|1.384769065|0.59325782|0.17374143|0.61776982|0.00075|251.8331|0.1888748|0.1820183|1.10433565248|80|2.181478299|2.918112521|
|37|2.289447397|1.259352091|0.5444664|0.13877984|0.57610586|0.0005625|233.6557|0.1314313|0.125417|1.10433565248|80|2.235819432|2.939902716|
|38|2.299556983|1.236410068|0.5354153|0.13269709|0.56829768|0.0001054687|220.1159|0.02321535|0.02294202|1.10433565248|80|2.246402061|2.944274743|

逐次三个排序项、各快度完整指标、gamma/初态审计、QP活跃行数与实际耗时见`history.json`；全部失败与拒绝见`trials.json`，未删历史记录。

## 最终真实谱指标

|MC|Y|负谱前→后|floor前→后|回升前→后|严格递减违规前→后|平段前→后|
|---:|---:|---|---|---|---|---|
|100000|0|0→0|0→0|0→0|0→0|0→0|
|100000|2|0→0|0→0|290→163|290→163|0→0|
|100000|4|0→0|0→0|42→0|42→0|0→0|
|100000|6|0→0|0→0|89→0|89→0|0→0|
|100000|8|1040→885|1040→885|862→708|862→708|0→0|
|100000|10|771→673|771→673|580→486|580→486|0→0|
|500000|0|0→0|0→0|0→0|0→0|0→0|
|500000|2|0→0|0→0|286→154|286→154|0→0|
|500000|4|0→0|0→0|69→0|69→0|0→0|
|500000|6|0→0|0→0|94→0|94→0|0→0|
|500000|8|1045→889|1045→889|869→712|869→712|0→0|
|500000|10|775→675|775→675|584→487|584→487|0→0|

|MC|排序|Loss前→后|违规点前→后|log-k宽度前→后|
|---:|---|---|---|---|
|100000|0_2|1.7386158→1.2565775|1263→1242|1.4535068→1.4293297|
|100000|2_4|0.03264903→0.010695578|425→302|0.48929933→0.34769035|
|100000|0_4|0.20520092→0.11754581|486→400|0.55952818→0.46051702|
|100000|0_6|0→0|0→0|0→0|
|100000|0_8|0→0|0→0|0→0|
|100000|0_10|0→0|0→0|0→0|
|500000|0_2|1.7061595→1.23136|1262→1242|1.4523555→1.4293297|
|500000|2_4|0.036079296→0.012579455|431→311|0.49620709→0.35805198|
|500000|0_4|0.21489126→0.12494327|489→404|0.56298206→0.46512219|
|500000|0_6|0→0|0→0|0→0|
|500000|0_8|0→0|0→0|0→0|
|500000|0_10|0→0|0→0|0→0|

## 计算、拒绝及恢复

- update1/attempt1：original_loss_cap, source_NC_or_charm_quality, NC_fit_cap, charm_fit_cap, total_fit_cap。
- update1/attempt2：original_loss_cap, source_NC_or_charm_quality, NC_fit_cap, total_fit_cap。
- update2/attempt1：original_loss_cap, source_NC_or_charm_quality, NC_fit_cap, charm_fit_cap, total_fit_cap。
- update2/attempt2：original_loss_cap, total_fit_cap。
- update3/attempt1：original_loss_cap, total_fit_cap。
- update4/attempt1：original_loss_cap, total_fit_cap。
- update4/attempt2：original_loss_cap, total_fit_cap。
- update4/attempt3：original_loss_cap, total_fit_cap。
- update5/attempt1：original_loss_cap, total_fit_cap。
- update5/attempt2：original_loss_cap, total_fit_cap。
- update5/attempt3：original_loss_cap, total_fit_cap。
- update5/attempt4：original_loss_cap, total_fit_cap。

|更新/候选|半径|原训练Loss|NC（≤2.3）|charm（≤3）|初态gamma/谱/域|运行BK|
|---|---:|---:|---:|---:|---|---|
|1/1|0.008|2.853620562|2.82348835994|3.21909501277|True|False|
|1/2|0.004|2.35752299713|2.30702482381|2.9700169703|True|False|
|2/1|0.003|2.46566382195|2.41991302551|3.02057670783|True|False|
|2/2|0.0015|2.30750313933|2.25471788458|2.94773719697|True|False|
|3/1|0.001125|2.3025794219|2.24956462493|2.94559760448|True|False|
|4/1|0.00084375|2.2999654795|2.24682839008|2.94446695128|True|False|
|4/2|0.000421875|2.29996558453|2.2468291995|2.94445851256|True|False|
|4/3|0.0002109375|2.2999656389|2.24682960617|2.94445429397|True|False|
|5/1|0.00015820313|2.29990006803|2.24676088917|2.94442688264|True|False|
|5/2|7.9101563e-05|2.2999000685|2.24676102088|2.94442529117|True|False|
|5/3|3.9550781e-05|2.2999000687|2.24676108671|2.94442449542|True|False|
|5/4|1.9775391e-05|2.29990006885|2.24676111967|2.94442409757|True|False|

具体拒绝原因以上表和完整decision为准；局部候选失败不证明全局不存在可行方向。没有为完成次数而放宽其余阈值或重设优化器。

## 最后一个局部搜索块的拟合余量

|候选|QP活跃行|总Loss线性预测|总Loss实际值|实际超上限|谱目标预测下降|
|---:|---:|---:|---:|---:|---:|
|1|3|2.29989999981393|2.29990006803169|6.80316932e-08|0.000885898682|
|2|3|2.2999|2.29990006849635|6.84963521e-08|0.000828376708|
|3|3|2.29989999996553|2.29990006869696|6.86969552e-08|0.000799615436|
|4|3|2.29989999997311|2.29990006884608|6.88460835e-08|0.000785234855|

以上只复用已执行的廉价预检和QP记录。线性方向有预测下降，实际拟合仍可超限；没有把这种局部非线性阻塞解释为全局物理不可行，也没有放宽总Loss或gamma条件。

|C2增量Δlog(C2)|实际C2|原训练Loss|NC|charm|真实BK forward|结果|
|---:|---:|---:|---:|---:|---|---|
|0.001|1.105440540487|2.30061527535524|2.24751471662|2.94467366513|False|rejected: original_loss_cap, total_fit_cap|
|0.003|1.10765363392372|2.30274396519261|2.24975293719|2.94547385322|False|rejected: original_loss_cap, total_fit_cap|
|0.0005|1.1048879583738|2.30008562451623|2.24695785073|2.94447410651|False|rejected: original_loss_cap, total_fit_cap|

C2仅执行已有三候选局部增大搜索，没有解析C2梯度或大范围扫描；本轮结果不证明C2已达到局部最优。

主预算真实forward：当前起点0次＋网络候选4次＋C2候选0次；合并native backward 4次（每个梯度点一次）；最终500000复核1次。
native backward总计488.921s；总耗时1176.586s；记录的最大峰值显存4.357GiB。
每次接受计算图复用于下一梯度点；没有为归档再执行backward。最终点已有匹配梯度：True；仅打包相同iteration已计算的梯度，不把前一点梯度标为最终点梯度。完整梯度/运行时间见`gradient_records.json`与对应NPZ。
最终500000改善/保护判据：True，原因：[]。before复用iteration34完全相同预算和seed的轨迹；没有额外高预算扫描。
按每5次有效更新保存完整checkpoint，`last.pt`每次更新；`final.pt`仅在最终高预算保护通过时产生。checkpoint保留原优化器归档、reduced-QP控制状态、完整轨迹/谱及replay路径。
本批未达到首个5次保存节点：True。CPU归档复核见`checkpoint_verification.json`；仅打包已有匹配梯度与恢复元数据，原checkpoint留备份，实际控制和数值结果均未改变。
初始梯度直接复用：True；核验网络、N0、C2、网格、静态校准和谱Loss定义，不因拟合上限改变重算BK梯度。
停滞后C2搜索块数：1；若执行则见`C2_after_stall/records.json`。未用C2解析梯度更新。

```bash
PYTHONPATH=src:.testdeps:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
TORCH_CUDA_ARCH_LIST=12.0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
/home/a/xie/nlo-bk/nlo_bk_cluster_clean/.venv/bin/python -u \
  scripts/continue_phase2_spectral_training.py --updates 20 \
  --checkpoint /home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase2_restart_y0_logconcave/phase4_from_phase2_continued/final.pt --output /home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase2_restart_y0_logconcave/phase4_from_phase2_nc23 \
  --source-commit 67389c0 --nc-limit 2.3 \
  --explicit-fit-qp --reuse-checkpoint-gradient --c2-on-stall
```

## 限制

仍存在的负谱、回升及排序违规如上表，未宣称全谱通过。原训练Loss来自原冻结DIS模型，不是新计算真实HERA chi2。本轮无HERA重拟合、径向分析、核分解、历史梯度全量验收或新平滑项。生产物理核、UV cut、积分、正式阈值和历史acceptance_gate均未更改，历史严格梯度验收仍未通过。
