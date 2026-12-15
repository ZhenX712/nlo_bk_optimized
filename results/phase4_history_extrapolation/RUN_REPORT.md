# Phase4 历史联合方向外推（experimental）

从1956889、iteration58恢复，完成20/20次有效更新，最终iteration78。
停止原因 `twenty_effective_updates_completed`。若完成预算，不据此宣称收敛。

历史方向使用48→53和53→58的完整网络及log(C2)增量，各除以2.5个两步循环后取平均，即(58−48)/5。基方向在本批固定。先尝试2倍，成功后升为3倍、4倍；失败依次减半，随后使用当前点真实BK梯度和原QP/廉价拟合恢复。sigma0使用原有[80,120]范围的廉价有界优化。

QP在新C2下投影完整网络提案，检查NC、charm、总拟合Loss和全部原初态约束，必要时最多四次廉价重线性化。搜索内部总Loss余量1e-5，实际验收仍为2.2999。每个候选均由实际动态BK和既有逐项谱保护判据接受。

FP64、15914网络参数、571径向节点、8002动量节点、MC100000/seed7、Ymax10、stage_cache和严格零伴随跳过。原Loss权重、静态校准、五快度正性/严格递减、[2,11]三组零margin排序、gamma及全部初态条件保持原定义。

BK联合Loss 1.04893872179→0.578560299421，下降44.843%。
原训练Loss 2.29794769162→2.29989；NC=2.24452479707，charm=2.97141633236。
C2 1.137967680107202→1.305379671781625；sigma0=80.02783121733532。

|iteration|方式|倍数|C2|原训练Loss|NC|charm|BK联合|正性|严格递减|排序合计|实际下降|QP修正范数|
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|59|historical_joint_extrapolation|2|1.14481601063|2.298415212|2.24532354|2.94236583|1.014715008|0.47848246|0.10034518|0.43588737|0.034223714|1.5604e-14|
|60|historical_joint_extrapolation|3|1.15516585919|2.299535637|2.24650719|2.94271934|0.9651101846|0.46504649|0.09409371|0.40596998|0.049604823|1.5604e-14|
|61|historical_joint_extrapolation|4|1.16911135513|2.29989|2.24687032|2.94296742|0.9061879349|0.44950072|0.087239138|0.36944808|0.05892225|2.1997e-05|
|62|historical_joint_extrapolation|4|1.18322520512|2.29989|2.24683498|2.94339607|0.8529279441|0.43564374|0.081360975|0.33592323|0.053259991|3.7792e-05|
|63|historical_joint_extrapolation|4|1.19750944159|2.29989|2.2467686|2.94420121|0.8043932855|0.42318121|0.076355656|0.30485642|0.048534659|5.0703e-05|
|64|historical_joint_extrapolation|4|1.21196612149|2.29989|2.24666529|2.94545428|0.760770756|0.41212102|0.072139199|0.27651054|0.043622529|6.4912e-05|
|65|historical_joint_extrapolation|4|1.22659732661|2.29989|2.24651801|2.94724063|0.7215911249|0.40234522|0.068593893|0.25065201|0.039179631|8.0711e-05|
|66|historical_joint_extrapolation|4|1.24140516386|2.29989|2.24631819|2.94966419|0.6868374481|0.39404171|0.065819036|0.2269767|0.034753677|9.8489e-05|
|67|historical_joint_extrapolation|4|1.25639176559|2.29989|2.24605519|2.95285421|0.6563796632|0.38729892|0.063803945|0.2052768|0.030457785|0.00011878|
|68|historical_joint_extrapolation|4|1.27155928992|2.29989|2.24571538|2.95697573|0.6310531266|0.38235147|0.06271557|0.18598609|0.025326537|0.00014233|
|69|historical_joint_extrapolation|2|1.27921157957|2.29989|2.2455113|2.95945105|0.6197323438|0.38033583|0.062388763|0.17700775|0.011320783|8.1305e-05|
|70|gradient_corrected_history_QP|1|1.28209304606|2.29989|2.2454265|2.96047959|0.6156226248|0.37960127|0.062282722|0.17373864|0.0041097189|3.2568e-05|
|71|gradient_corrected_history_QP|1|1.28498100314|2.29989|2.24533694|2.96156581|0.6114194497|0.37874908|0.062136235|0.17053414|0.0042031752|3.37e-05|
|72|gradient_corrected_history_QP|1|1.28787546545|2.29989|2.24524198|2.96271755|0.6074860123|0.37798222|0.062044866|0.16745892|0.0039334374|3.4886e-05|
|73|gradient_corrected_history_QP|1|1.29077644763|2.29989|2.24514072|2.96394583|0.6032674942|0.37687511|0.061827302|0.16456508|0.004218518|3.6133e-05|
|74|gradient_corrected_history_QP|1|1.29368396436|2.29989|2.24503183|2.96526649|0.598989601|0.37565749|0.061566625|0.16176548|0.0042778932|3.7455e-05|
|75|gradient_corrected_history_QP|1|1.29659803038|2.29989|2.24491343|2.96670257|0.5943176793|0.37413515|0.061172865|0.15900966|0.0046719217|3.8871e-05|
|76|gradient_corrected_history_QP|1|1.29951866042|2.29989|2.24478267|2.96828855|0.5890142454|0.37203438|0.060564926|0.15641493|0.0053034339|4.0409e-05|
|77|gradient_corrected_history_QP|1|1.30244586929|2.29989|2.24464477|2.96996118|0.5836343062|0.36985206|0.059921893|0.15386035|0.0053799392|4.2027e-05|
|78|gradient_corrected_history_QP|1|1.30537967178|2.29989|2.2445248|2.97141633|0.5785602994|0.36782401|0.059372026|0.15136426|0.0050740068|4.3631e-05|

|MC|Y|负谱前→后|floor前→后|回升前→后|平段前→后|严格递减违规前→后|
|---:|---:|---|---|---|---|---|
|100000|0|0→0|0→0|0→0|0→0|0→0|
|100000|2|0→0|0→0|73→0|0→0|73→0|
|100000|4|0→0|0→0|0→0|0→0|0→0|
|100000|6|0→0|0→0|0→0|0→0|0→0|
|100000|8|862→808|862→808|684→636|0→0|684→636|
|100000|10|662→640|662→640|475→453|0→0|475→453|
|500000|0|0→0|0→0|0→0|0→0|0→0|
|500000|2|0→0|0→0|50→0|0→0|50→0|
|500000|4|0→0|0→0|0→0|0→0|0→0|
|500000|6|0→0|0→0|0→0|0→0|0→0|
|500000|8|866→809|866→809|688→635|0→0|688→635|
|500000|10|664→641|664→641|475→453|0→0|475→453|

|MC|排序|Loss前→后|点数前→后|宽度前→后|
|---:|---|---|---|---|
|100000|0_2|1.0356496→0.38144014|1226→1158|1.410909→1.3326211|
|100000|2_4|0.0049996043→0|247→0|0.28436926→0|
|100000|0_4|0.088808621→0.017783062|370→245|0.42597824→0.28206667|
|100000|0_6|0→0|0→0|0→0|
|100000|0_8|0→0|0→0|0→0|
|100000|0_10|0→0|0→0|0→0|
|500000|0_2|1.0134757→0.36955218|1226→1157|1.410909→1.3314698|
|500000|2_4|0.0063038231→0|260→0|0.29933606→0|
|500000|0_4|0.095197678→0.020529726|375→252|0.4317347→0.29012572|
|500000|0_6|0→0|0→0|0→0|
|500000|0_8|0→0|0→0|0→0|
|500000|0_10|0→0|0→0|0→0|

真实候选forward 33次，回退梯度forward 2次，native backward 10次，最终500000复核1次。
总耗时5495.274s，候选/梯度记录的峰值显存4.376GiB。
最终高预算改善和保护判据通过=True，原因=[]。
前一批每分钟BK下降0.001962998，本批每分钟下降0.005135814；不同起点和搜索路径，仅作实际耗时对照。

拒绝与失败均保留在trials.json、update_*/extrapolate_*/cheap.json。
- update11/candidate1，historical_joint_extrapolation，BK=False，QP_correction_exceeds_twice_proposal_search_bound
- update11/candidate2，historical_joint_extrapolation，BK=False，QP_correction_exceeds_twice_proposal_search_bound
- update11/candidate3，historical_joint_extrapolation，BK=False，QP_correction_exceeds_twice_proposal_search_bound
- update11/candidate4，joint_fit_restoration，BK=True，no_meaningful_combined_restoration, Y8_per_positivity_increased, Y8_per_monotonicity_increased, Y10_per_positivity_increased, Y10_per_monotonicity_increased, 0_2_loss_increased, 0_2_focused_loss_increased, 0_2_maximum_violation_increased, 0_4_loss_increased, 0_4_focused_loss_increased, 0_4_maximum_violation_increased
- update11/candidate5，joint_fit_restoration，BK=True，Y8_per_positivity_increased, Y8_per_monotonicity_increased
- update11/candidate1，historical_joint_extrapolation，BK=True，Y8_per_positivity_increased
- update12/candidate1，historical_joint_extrapolation，BK=True，Y8_per_positivity_increased, Y8_per_monotonicity_increased
- update12/candidate2，historical_joint_extrapolation，BK=True，Y8_per_positivity_increased
- update12/candidate3，historical_joint_extrapolation，BK=True，Y8_per_positivity_increased
- update12/candidate4，joint_fit_restoration，BK=True，no_meaningful_combined_restoration, Y8_per_positivity_increased, Y8_per_monotonicity_increased, Y10_per_positivity_increased, Y10_per_monotonicity_increased, 0_2_loss_increased, 0_2_focused_loss_increased, 0_2_maximum_violation_increased, 0_4_loss_increased, 0_4_focused_loss_increased, 0_4_maximum_violation_increased
- update12/candidate5，joint_fit_restoration，BK=True，Y8_per_positivity_increased, Y8_per_monotonicity_increased, Y10_per_monotonicity_increased
- update12/candidate6，joint_fit_restoration，BK=True，no_meaningful_combined_restoration, Y8_per_positivity_increased, Y8_per_monotonicity_increased, Y10_per_positivity_increased, Y10_per_monotonicity_increased, 0_2_loss_increased, 0_2_focused_loss_increased, 0_2_maximum_violation_increased, 0_4_loss_increased, 0_4_focused_loss_increased, 0_4_maximum_violation_increased
- update12/candidate7，joint_fit_restoration，BK=True，no_meaningful_combined_restoration, Y8_per_positivity_increased, Y8_per_monotonicity_increased, Y10_per_positivity_increased, Y10_per_monotonicity_increased, 0_2_loss_increased, 0_2_focused_loss_increased, 0_2_maximum_violation_increased, 0_4_loss_increased, 0_4_focused_loss_increased, 0_4_maximum_violation_increased
- update12/candidate8，spectral_QP，BK=True，0_2_loss_increased, 0_2_focused_loss_increased, 0_2_maximum_violation_increased
- update11/candidate6，joint_fit_restoration，BK=True，no_meaningful_combined_restoration, Y8_per_positivity_increased, Y8_per_monotonicity_increased, Y10_per_positivity_increased, Y10_per_monotonicity_increased, 0_2_loss_increased, 0_2_focused_loss_increased, 0_2_maximum_violation_increased, 0_4_loss_increased, 0_4_focused_loss_increased, 0_4_maximum_violation_increased
- update12/candidate9，spectral_QP，BK=True，0_2_loss_increased, 0_2_focused_loss_increased, 0_2_maximum_violation_increased

启动时曾因张量字典直接比较触发Python错误，已修复比较函数，原始失败保留于startup_failure_01；该失败无BK调用。
第11步曾将QP修正限制为原提案的两倍，三个廉价方向因此被拒绝。该搜索控制比既有自适应信赖域更紧。三个动态回退候选未通过后，在完整候选写出时暂停，改为使用既有自适应信赖域与两倍提案尺度的较大值，未修改正式约束。管理性暂停、恢复、原始中断栈和两段执行代码完整保留于operator_pause_01.json、operator_interruption_01.txt、resume01.json及executed_*.py。若中断发生于单候选决策和聚合日志写出之间，归档时从完整决策文件补齐计数，详见aggregate_log_reconciliation.json。

纯外推失败后的回退重建当前点图；组合模式在廉价参数修改前复用接受图。最终点无匹配梯度时明确保留为空，历史点梯度不重命名。
iteration69处观察到互补响应，随后使用现有网络梯度QP方向加上0.75个历史循环方向，在新C2下再做相同QP和非线性审计。历史部分权重按1、0.5、0.25、0.1、2尝试。原Loss权重和实际逐项保护不变，组合模式每个新点只执行一次合并backward。第二次暂停在完整候选后进行，已有iteration69梯度继续复用，记录见operator_pause_02.json、operator_interruption_02.txt、resume02.json及executed_resume02_*.py。

完整checkpoint里程碑4份。CPU归档检查见checkpoint_verification.json；原网络、优化器档案、控制状态、N0、轨迹、谱、replay和数值定义完整保存。

仍存在谱违规时仅记为部分恢复。历史严格梯度acceptance_gate仍未通过；所有更新标记experimental。原训练Loss来自冻结DIS模型，本轮未计算真实HERA chi2。

恢复命令使用同一模型配置及checkpoint，新的实验输出需为空目录。

```bash
PYTHONPATH=src:.testdeps:scripts OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=2 \
TORCH_CUDA_ARCH_LIST=12.0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
/home/a/xie/nlo-bk/nlo_bk_cluster_clean/.venv/bin/python -u \
 scripts/phase4_history_extrapolation.py \
 --checkpoint /home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase2_restart_y0_logconcave/phase4_from_phase2_safety_margin/final.pt \
 --history48 /home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase2_restart_y0_logconcave/phase4_from_phase2_safety_margin/checkpoints/iteration_048.pt \
 --history53 /home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase2_restart_y0_logconcave/phase4_from_phase2_safety_margin/checkpoints/iteration_053.pt \
 --output /home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase2_restart_y0_logconcave/phase4_history_extrapolation --updates 20
```

本批实际分三段执行，首次使用executed_phase4_history_extrapolation.py快照。第一次恢复为相同命令加--resume，对应executed_resume01_*.py及iteration68。第二次恢复为相同命令加--resume --gradient-correction，对应executed_resume02_*.py及iteration69。恢复命令依赖当时的完整last.pt及梯度记录，不能直接在已完成目录重复执行。当前源码含搜索余量修正和恢复支持，完整执行历史以三个快照及两个暂停记录为准。
