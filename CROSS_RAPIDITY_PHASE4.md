# Experimental Y2/Y4 cross-rapidity continuation

Base: `cb6bf1a` and the actual `phase4/final.pt` network, not phase3 or a random
initialization. Original C2=0.6793682990014769 and sigma0=80.0000004 are fixed.
All 15,914 amplitude parameters remain trainable. The original SGD momentum,
initial hard guards, stage caching, exact-zero skipping, five-target positive
and strict-decrease losses and original chi2/407 ceiling **2.2999** are reused.
No BK solver, physical kernel, UV cut, integration definition or historical
acceptance gate is changed. No Y>0 gamma constraint is added.

## Array evidence and selected window

The following values come from actual stored FP64 real-BK spectra on the
8002-node grid, transformed with the same existing formal Filon plan. No BK
evolution or additional numerical quadrature is used for this preflight.

| Initial state / MC | Low crossing | Intermediate crossing | Upper crossing | Cross loss in [2,11] |
|---|---:|---:|---:|---:|
| phase3 / 100000 | 0.288435 | 3.072252 | 10.855009 | 0.12903914 |
| phase3 / 500000 archive | 0.288986 | 3.085434 | 10.848168 | 0.12014379 |
| phase4 / 100000 | 0.288489 | 3.076236 | 10.826904 | 0.12559355 |
| phase4 / 500000 | 0.289037 | 3.089482 | 10.820150 | 0.11687280 |

Crossing estimates use interpolation of **array differences** in log k; exact
adjacent-node brackets are retained in `window_selection.json`. The phase3
500k archive uses an older production solver revision. The two phase4 budgets
use the same solver version. These checks establish a stable inversion in
approximately k=3.09–10.82, not full numerical/physical convergence.

For phase4/100k, S4/S2 has local minima near 3.631 and 8.091 GeV. The minimum
ratio over the window is 0.7742034; phase4/500k gives 0.7761885. A diagnostic
10% relative-contact band identifies [3.003,3.181], [4.710,6.317] and
[9.840,10.990] GeV. This 10% criterion is only a reporting aid, not a physical
threshold or a training margin.

The individual spectra are already strictly decreasing at Y2 and Y4. Local
maxima of d ln S/d ln k locate their shoulders near Y2: **2.828 GeV** and
Y4: **3.936 GeV**, with a second Y4 feature near **9.988 GeV**. The original
phase3 arrays have corresponding features near 2.825, 3.931 and 9.977 GeV.
These are empirical spectral shape diagnostics, not a proof that every
curvature feature is unphysical.

The experimental loss uses **[2,11] GeV**: the requested lower edge covers the
shoulder region and ceil(10.855)=11 covers the entire intermediate inversion.
The normal low-k crossing near 0.289 is excluded. No ordering constraint is
imposed above 11 GeV. There are 1480 checked nodes in the selected window.

## New objective and single-evolution interface

With the unchanged formal scale
`scale(k)=max(0.01/(1+(k/2)^2)^2,1e-9)`, define

```
delta(k) = [S(k,4) - S(k,2)] / scale(k)
residual(k) = 0 - delta(k),  2 <= k <= 11
cross_loss = max(relu(residual))^2 + mean(top32(relu(residual))^2)
```

The normalized margin is exactly **zero**. Equality is allowed; no positive-gap
experiment is needed for this run. Outside the declared window the new loss's
spectral gradient is exactly zero. No logarithm or division by a spectrum is
used in the training objective.

```python
out = bk_layer(N0)   # existing DifferentiableBKSpectralLoss, stage_cache
cross = ordering(out.spectra, out.rapidities)
loss = original_loss + primary_weight * (out.total_loss + cross_weight*cross.loss)
loss.backward()      # ONE combined BK backward
```

`CrossRapiditySpectralLoss` evaluates already computed spectra only. The
experiment's wrapper calls the existing five-target layer exactly once.
Accepted forward graphs are reused for the next update's backward. Primary
weight initially remains **0.004889322845464023**. Cross weight **40.55359516994764** is
fixed from the saved source spectra so that the initial cross contribution is
25% of the primary spectral loss. It is an optimization weight, not a physical
tolerance. No calibration BK evolution or component-wise BK backward is run.

## Acceptance and retained failures

Every accepted candidate must decrease the original primary BK loss and its
per-Y penalties/counts, decrease cross loss without increasing its maximum or
count, decrease the **new** joint score, and pass all unchanged original
initial guards and the original data-loss cap. C2 and sigma0 stay bitwise fixed.
Rejected proposals restore both network parameters and SGD momentum.

The first driver also retained the old two-term `original + weight*primary`
score as an additional check. This redundant score can rise even when the new
joint score and both spectral objectives decrease. It caused three recorded
dynamic rejections at update 2. The old score check was removed; the physical
guards, data-loss cap and primary protections were not relaxed.

`update_02/try_00` also fails the new joint score and remains rejected.
`try_01` passes the new score but was not selected. The more conservative
`try_02` was reclassified under the new score: its initial conditions, saved
N0, primary and cross improvements had already been fully computed. Its exact
parent network, saved gradient and projected displacement reconstruct both
the candidate network and SGD momentum; reconstructed N0 matches the stored
array bitwise. No BK rerun was used for this adoption. Original rejection
records are untouched; `adopted_update_02/decision.json` records the new decision.
One in-flight `try_03` was stopped and is explicitly retained as interrupted.

All continued results live in the independent sibling
`phase4_cross_rapidity/`; the source phase3 and phase4 archives are untouched.
Portable data and logs are mirrored to `results/phase4_cross_rapidity/`.

## Tests and scope

Six lightweight tests cover ordering sign/support, equality with zero margin,
FP64 directional differentiation of the **new spectral objective**, one
wrapper forward/backward, model/optimizer rollback, five-target protection and
the corrected joint-score rule. This does not replace the historical failed
BK gradient acceptance. No HERA refit, radial attribution, kernel decomposition,
large checkpoint screening, Gauss/multiprecision campaign or intermediate-Y
optimization is performed.

## Actual three-update results (100000 / seed7)

| New update | Original loss | Primary BK loss | Cross loss | Ordering violations |
|---|---:|---:|---:|---:|
| Source phase4/final.pt | 2.1774921906 | 20.3730791610 | 0.1255935453 | 1093 |
| 1 | 2.1797379096 | 19.8012355892 | 0.1238462426 | 1091 |
| 2 (stored trial adopted) | 2.1833354598 | 19.1771211567 | 0.1198737051 | 1088 |
| 3 | 2.1919119254 | 17.9830018047 | 0.1111946652 | 1081 |

Primary loss decreases **11.7315%**, cross loss **11.4647%**. Maximum normalized
ordering violation decreases 0.2508486793 -> 0.2360438461. Integral violation
and raw differences are saved for every trial. This remains a **partial**
ordering restoration: 1081 grid points still violate S4>=S2.

Y2/Y4/Y6 remain positive and strictly decreasing. Y8/Y10 rising and strict
violations change **228/391 -> 152/373**; negative/floor points change
**395/584 -> 317/565**. All five exact-flat counts remain zero. There is no
demonstration of repairing pre-existing flat intervals in this input.

The intermediate roots move **3.076236 -> 3.096777** and
**10.826904 -> 10.752046** GeV. The normal low-k crossing remains near
0.289 GeV. Minimum S4/S2 over the window increases **0.774203 -> 0.791804**.
The two troughs and individual spectral shoulders persist. The diagnostic
10%-contact regions grow as the negative gap shrinks; a zero-margin ordering
penalty cannot by itself certify removal of close contact or shoulder features.

### Gradient-scale correction and rejected update 3

The inherited total spectral coefficient became slightly too small at the new
update-3 parent: original gradient norm 41.126629, joint spectral gradient norm
8049.881922. With the old coefficient the data term dominated. Two candidates
lowered the data loss but worsened both primary and cross objectives, so they
were rejected. A third in-flight trial was interrupted. These records are kept.

Using the **same saved actual VJP** at the bitwise-identical parent, the new
coefficient is fixed for the step at **0.005619870265953276**, so its spectral
gradient norm is 1.1 times the data-gradient norm. The original coefficient of
the data loss remains one, and its hard cap is unchanged. The saved gradients
obey `g_combined = g_original + old_weight*g_spectral` to maximum absolute
error **3.55e-15**. Thus reweighting uses the exact linear combination
`g_used = g_original + new_weight*g_spectral`; no finite difference, clipping,
extra BK forward or extra BK backward is needed for this correction. The
weight is an optimizer control constant, not differentiated through.

The reweighted candidate passes all primary/cross protections and the new
joint-score decrease. Joint scores with **different** spectral coefficients
must not be compared globally; each candidate is tested against its parent
using the same coefficient. Raw primary and cross losses are comparable
throughout the table above.

The original data loss rises about 0.66% while staying below 2.2999. This is not
a claim of preserving true HERA chi2; only the unchanged original training
loss cap is checked. No true HERA calculation is performed.

## Retained work and computation counts

All three updates are actual neural parameter changes, including the exact
reconstruction of update 2's evaluated state and optimizer momentum. Repeating
its trajectory as the normal update-3 parent after checkpoint recovery gives
maximum trajectory difference **0.0** against the saved candidate.

There are **three actual combined BK backward calls**. The cached VJP is
reused for the final reweighting, rather than differentiated again. Cross loss
adds about **0.0007 s** to each existing five-spectrum forward. The ordinary
100k BK forward/backward times remain approximately 98/113 s.

Backtracking and the two recorded recoveries cost extra candidate work: there
are four unaccepted completed candidates, one of which would meet the revised
score but was not selected; one old rejection is separately reclassified as
accepted. Two in-flight candidates are explicitly interrupted. No additional
trajectory is introduced per rapidity or per loss component. Exact started and
completed forward counts, including rejected/recovery work, are retained in
the final status and execution summary. They are not hidden as training speed.

## Single final 500000 / seed7 validation

The saved phase4 before trajectory and this run's one fresh final trajectory
have identical recorded BK configurations, seed, adaptive method, rapidity
range and integration orders. No second 500k evolution is run for the before
state. Final forward time is **223.376 s**, cross evaluation **0.00049 s**.

| 500000 / seed7 | Phase4 before | Experimental final |
|---|---:|---:|
| Primary BK loss | 20.2295225590 | 17.8105054166 |
| Cross loss | 0.1168728008 | 0.1035971446 |
| Cross violations in [2,11] | 1089 | 1077 |
| Maximum normalized cross violation | 0.2419818784 | 0.2278365116 |
| Minimum S4/S2 in window | 0.776188471 | 0.787632326 |
| Y8 negative / floor points | 380 | 299 |
| Y10 negative / floor points | 588 | 568 |
| Y8 rising / strict violations | 206 | 128 |
| Y10 rising / strict violations | 395 | 375 |

The primary and cross losses decrease **11.9579% / 11.3591%** at high budget.
Y2/Y4/Y6 remain positive and strictly decreasing. Exact flat counts remain
zero. The intermediate roots move **3.089482 -> 3.109846** and
**10.820150 -> 10.746389** GeV. Ordering and Y8/Y10 spectral feasibility still
fail; contact/shoulder features remain. This is partial experimental progress.

The final original 12001-point neural structure/gamma check passes. All
15,914 amplitude parameter components change from the phase4 source; C2,
sigma0 and their bound tensors are bitwise unchanged. The original phase4
72-artifact SHA256 manifest remains unchanged.

Actual cost: **12 started forward calls, 10 completed and 2 interrupted**,
including four unaccepted completed candidates and checkpoint recovery work.
There are **3 actual combined BK backward calls**, not a backward per loss or
per target rapidity. The excess forwards came from rejected candidates and
the recorded recoveries; they must not be presented as an ideal three-step
training benchmark. Adding the cross term itself requires no extra evolution.

## Plots, code and checkpoints

- [Local spectrum zoom](results/phase4_cross_rapidity/spectral_zoom.png)
- [Positive-only ratio, with both MC budgets](results/phase4_cross_rapidity/spectral_ratio.png)
- [Execution summary](results/phase4_cross_rapidity/execution_summary.json)
- [New loss module](src/nlo_torch/spectral_refiner/cross_rapidity.py)
- [Experimental driver](scripts/cross_rapidity_network_finetuning.py)
- [Array-only plotting script](scripts/plot_cross_rapidity_results.py)

Ratio plots include only points where both budgets' spectra are finite and
exceed `1e-12 + 3*abs(S_100k-S_500k)`. This is an empirical positive-spectrum
filter, not a rigorous quadrature error certification. No log/division is
performed on nonpositive spectra. Ratio arrays and this policy are saved.

Canonical final checkpoint:
`/home/a/xie/nlobk_formal/3phase_gamma_flexible/results/gamma1_scalar01_seed_22/phase2_restart_y0_logconcave/phase4_cross_rapidity/final.pt`
(phase4 network iteration **6**, three new accepted updates). Full network and
optimizer states, all candidate N0/trajectories/spectra, source gradients,
replay, old/revised decisions and both interruptions remain local. Portable
arrays, results and logs are mirrored in `results/phase4_cross_rapidity/`;
large .pt files remain local with hashes. Gradients are those actually used at
update parents; no additional final-state backward is run just for logging.

The original data loss rises **2.1774921906 -> 2.1919119254**, within the
unchanged 2.2999 cap. No true HERA chi2 preservation is asserted. Historical
production gradient acceptance remains **unpassed and unchanged**. The new
ordering criterion is experimental, separate from formal physical acceptance.

Commands used (with the same FP64/CUDA environment as phase4):

```bash
python scripts/cross_rapidity_network_finetuning.py --updates 3
# Recorded recovery after stopping the obsolete-score run:
python scripts/cross_rapidity_network_finetuning.py --updates 3 \
  --resume-candidate /.../phase4_cross_rapidity/update_02/try_02
# Recorded same-VJP reweighting after stopping the data-dominated proposals:
python scripts/cross_rapidity_network_finetuning.py --updates 3 \
  --resume-saved-gradient /.../phase4_cross_rapidity/update_03
python scripts/plot_cross_rapidity_results.py
```

Absolute paths and exact executed driver snapshots accompany the results.
Existing runs refuse overwrite; use a separate output directory for a new
experiment. The two historical interruptions and all failed decisions are
retained rather than erased from the run history.
