# Evaluation: Optimizer-Controlled Implicit Bias and Functional Complexity

**Question.**
- At matched training loss, do SGD, Adam, and Muon select different function complexity, curvature, or robustness?
- After an optimizer swap at a matched-loss checkpoint, does the model move toward the new optimizer's characteristic solutions?
- Does any of this change robustness or decisions?

**Deliverables requested by the prompt, and where they are:**
- Matched-loss model bank: §Runs.
- Two independent function metrics: §1.
- One swap intervention: §4.

## Runs

All runs below ran on an A100 and pass `verify-output`. Each has 20 seeds × 3 optimizers: 60 base runs, 180 checkpoints (all within 5 % of target loss), and 540 swap branches (all reached their target loss).

| Output | Task | Learning rates (shared validation search) | Matched losses |
|---|---|---|---|
| `outputs/orcd-relu-hard/` (`configs/relu_hard.yaml`), **primary** | Hard task, ReLU width 128 (see below) | SGD 0.1, Adam 0.006 (both top of grid); Muon 0.02 (interior) | 0.20 / 0.12 / 0.05 |
| `outputs/orcd-relu-fixedloss-v2/` (`configs/relu_fixedloss.yaml`) | Simple task, ReLU: one linear robust feature, one spurious feature (reversed under shift), 18 noise features. d = 20, n = 4096. | SGD 0.1, Adam 0.006, Muon 0.02 | 0.20 / 0.12 / 0.04 |
| `outputs/orcd-linear-separable-v2/` (`configs/linear_separable_tuned.yaml`) | Simple task, linear network, d = 512, n = 256. The data are separable, so many predictors attain any loss. | SGD 0.004, Adam 0.0001, Muon 0.008 (all grid edges) | 0.20 / 0.12 / 0.04 |

**The hard task:**
- **Robust signal:** y = s₁·s₂ (XOR) on two features. Only a nonlinear function can use it.
- **Shortcut:** three independent linear spurious features, each agreeing with y on 90 % of training points.
- **Noise:** 15 features.
- **Rotation:** all inputs are rotated by a fixed random orthogonal matrix, so no feature lies along an input axis. This removes Adam's coordinate-wise advantage.
- **Shift:** on the shifted split the spurious features are uninformative (50 % agreement). Shifted accuracy therefore measures use of the robust signal, and is not forced below chance.
- **Checkpoints:**
  - early 0.20: shortcut-dominated, reached after 34–84 steps;
  - middle 0.12: transition;
  - late 0.05: before overfitting (validation loss is lowest near training loss 0.037).

**Swap design, pre-specified:**
- Each checkpoint is continued with SGD, Adam, and Muon. Every branch, including the same-optimizer control, starts with fresh optimizer state and sees the same minibatches.
- Each branch trains until its training loss first reaches f × the checkpoint loss. Primary f = 0.90; secondary f = 0.95.
- Branches are compared with each other and with the optimizer banks at that common loss.
- Bank members that share the source seed are excluded from every bank.

**Statistics:**
- Swap tests: one-sided t-tests over 20 seeds, Holm-corrected over 18 cells per f.
- Endpoint tests: paired t-tests (paired by seed), Holm-corrected.
- Clusters: permutation within seed blocks, using different-seed pairs only.
- Metrics that are constant by construction are not tested, for example effective rank 1 and nonlinearity 0 in a linear network.
- Code: `src/optimizer_bias/followup.py`. Tables: `followup_*.csv` in each output folder.

---

## 1. The two function metrics, and their independence

1. **Function-space position: which function is selected.**
   - Normalized-logit output distance between models.
   - Its decision-level form, prediction disagreement: the fraction of inputs on which two models predict different labels.
2. **Feature-agnostic functional complexity.**
   - Effective rank of the matrix of input gradients across inputs. It is 1 for a linear function and grows when the function uses different input directions in different regions.
   - Gradient nonlinearity, 1 − ‖E∇f‖² / E‖∇f‖². It is 0 for a linear function.
   - Both are invariant to output scale and input rotation.

**Outcome:** shifted accuracy.

**Secondary diagnostics:**
- Feature-group sensitivities (robust, spurious, noise), computed in feature coordinates even when the inputs are rotated.
- Per-neuron-balanced Hessian λmax. Balancing removes the ReLU rescaling symmetry, so curvature is not an artifact of how weight is split across layers.

**Independence.** When the optimizer moves several metrics at once, they correlate across the pooled 60 models even if they measure different things. The informative test is the correlation across seeds within each optimizer (`followup_metric_correlations.csv` gives the pooled values). Within-optimizer |Spearman ρ|:

| Pair | Simple ReLU (early / mid / late) | Hard ReLU (early / mid / late) |
|---|---|---|
| Effective rank vs spurious sensitivity | 0.34 / 0.26 / 0.11 | 0.01 / 0.47 / 0.63 |
| Nonlinearity vs spurious sensitivity | 0.30 / 0.22 / 0.09 | 0.55 / 0.70 / 0.95 |
| Effective rank vs shifted accuracy | 0.34 / 0.29 / 0.15 | 0.05 / 0.24 / 0.58 |
| Spurious sensitivity vs shifted accuracy | 0.98 / 0.77 / 0.73 | 0.54 / 0.64 / 0.62 |

* **Simple task:** complexity is nearly independent of shortcut use within an optimizer (|ρ| ≤ 0.34). Pooled, the correlation reaches 0.89 at middle only because Muon raises both. The two metrics measure different things, and both depend on the optimizer.
* **Hard task:** nonlinearity and spurious use are linked within an optimizer (0.55–0.95). The task causes this: using the robust XOR signal requires a nonlinear function. It is a real coupling, not a measurement artifact.
* **Shifted accuracy tracks spurious sensitivity**, so it is treated as the outcome, not as a third function metric.
* **Linear network:** the complexity metrics are constant (effective rank 1, nonlinearity 0), so only function-space position, sensitivities, and curvature apply there.

## 2. Do optimizers select different functions at matched loss?

Between-optimizer (different-seed) / within-optimizer ratio; every entry has Holm p ≤ 0.032 (`followup_cluster_tests.csv`).

| Run | Measure | Early | Middle | Late |
|---|---|---:|---:|---:|
| Hard ReLU | output distance (test / shifted) | 1.08 / 1.12 | 1.08 / 1.12 | 1.20 / 1.24 |
| Hard ReLU | disagreement (test / shifted) | 1.12 / 1.14 | 1.09 / 1.14 | 1.14 / 1.30 |
| Simple ReLU | output distance (test / shifted) | 1.04 / 1.07 | 1.15 / 1.27 | 1.01 / 1.01 |
| Simple ReLU | disagreement (test / shifted) | 1.05 / 1.07 | 1.20 / 1.33 | 1.01 / 1.01 |
| Linear separable | output distance (test / shifted) | 1.04 / 1.02 | 1.07 / 1.03 | 1.16 / 1.06 |
| Linear separable | disagreement (test / shifted) | 1.05 / 1.02 | 1.09 / 1.03 | 1.20 / 1.07 |

- **Yes, the optimizer selects measurably different functions, but seed variation remains the larger source.** Optimizer identity adds 1–33 % to the between-model distance or disagreement.
- **In absolute terms the decision differences are small.**
  - Hard task, late: two models from different optimizers disagree on 0.82 % of test inputs, versus 0.72 % for two seeds of the same optimizer. On the shifted split it is 4.3 % versus 3.3 %.
  - Simple task, middle: 1.07 % versus 0.89 % on test, and 10.4 % versus 7.8 % shifted.

## 3. Complexity, robustness, and curvature at matched loss

**Hard task** (means over 20 seeds; paired Holm tests in `followup_endpoint_tests.csv`):

| | Shifted acc. (early / mid / late) | Robust sens. | Spurious sens. | Effective rank | Nonlinearity | Balanced λmax |
|---|---|---|---|---|---|---|
| SGD | 0.566 / 0.684 / 0.861 | 0.043 / 0.219 / 0.634 | 0.452 / 0.288 / 0.117 | 8.92 / 9.10 / 7.29 | 0.141 / 0.465 / 0.849 | 0.79 / 0.75 / 0.58 |
| Adam | 0.563 / 0.684 / 0.860 | 0.042 / 0.222 / 0.627 | 0.453 / 0.285 / 0.116 | 8.81 / 9.16 / 7.30 | 0.135 / 0.471 / 0.850 | 0.77 / 0.75 / 0.57 |
| Muon | **0.595** / **0.657** / **0.833** | 0.083 / 0.158 / 0.555 | 0.403 / 0.320 / 0.150 | **11.25 / 9.75 / 8.64** | 0.265 / 0.382 / 0.801 | 1.00 / 0.70 / 0.57 |

* **Muon follows a different path from shortcut to robust signal.**
  * At loss 0.20, Muon has already picked up more of the XOR signal: shifted accuracy +2.9 points versus SGD, with higher robust sensitivity and nonlinearity (all p < 10⁻⁴).
  * At losses 0.12 and 0.05 the order reverses. Muon relies more on the linear shortcut and less on the XOR signal. Shifted accuracy is −2.8 and −2.9 points versus SGD (p < 10⁻⁴), and nonlinearity is lower.
  * Test accuracy is also slightly lower for Muon at middle and late (−0.6 and −0.4 points, p < 10⁻⁴), even though training loss is matched.
* **Muon's functions use more input directions at every checkpoint**: effective rank 11.3 versus 8.9 early, and 8.6 versus 7.3 late (p < 10⁻⁴). Part of this is higher sensitivity to the noise features.
* **With the input axes no longer aligned with the features, SGD and Adam become nearly indistinguishable** on every metric (largest shifted-accuracy difference 0.3 points). This supports the earlier audit finding: Adam's distinct behaviour on the simple task came from axis-aligned features.
* **Curvature:** balanced λmax is higher for Muon at early (1.00 versus 0.79, p < 10⁻⁴). The differences at middle are small, and there are none at late.

**Simple task, ReLU:**
- Muon's middle-checkpoint shortcut reliance replicates: shifted accuracy 0.236 versus SGD 0.312 (p < 10⁻⁴).
- Muon's complexity is also higher at middle:
  - effective rank 9.60 versus 6.39 for SGD and 7.39 for Adam;
  - nonlinearity 0.097 versus 0.044 and 0.054;
  - all pairwise p < 10⁻⁴.
- Within an optimizer, complexity is only weakly related to spurious use (§1). So Muon independently selects both more complex and more shortcut-reliant functions.
- At loss 0.04 (overfit), the robustness differences vanish.

**Linear, separable:**
- Adam selects a predictor that generalizes markedly worse: test accuracy −11 to −16 points, with most of its weight on the noise coordinates.
- SGD and Muon are nearly identical.
- Adam's higher shifted accuracy reflects predictions closer to chance, not robustness.
- These Adam results come from axis-aligned features (d = 512, no rotation), so the same basis caveat applies.

## 4. Optimizer swaps

Counts are out of 18 cells (`followup_summary.csv`). "Specific" means attraction to the target bank exceeds attraction to the third optimizer's bank, both Holm-significant. "Replicated" means specific at both f.

| Run | f | Positive | Specific (distance) | Specific (disagreement) | Negative |
|---|---|---:|---:|---:|---:|
| Hard ReLU | 0.90 | 9 | 4 | 2 | 4 |
| Hard ReLU | 0.95 | 8 | 3 | 2 | 7 |
| Simple ReLU | 0.90 | 10 | 5 | 3 | 3 |
| Simple ReLU | 0.95 | 9 | 4 | 2 | 4 |
| Linear separable | 0.90 | 8 | 7 | 6 | 3 |
| Linear separable | 0.95 | 9 | 6 | 6 | 2 |

**Replicated specific cells:**

| Run | Distance | Also replicated in disagreement |
|---|---|---|
| Hard ReLU | Adam→Muon middle, Adam→SGD early, Adam→SGD late | Adam→Muon middle, Adam→SGD early |
| Simple ReLU | Adam→Muon early, Muon→Adam early, SGD→Muon early | Muon→Adam early |
| Linear separable | SGD→Adam and Muon→Adam at every checkpoint | all six |

**Size of the specific effects:**
- Attraction is at most 9 % of the within-bank spread in the hard task (Adam→Muon middle), 5 % in the simple ReLU task, and 1 % in the linear network.
- A swapped branch differs from its control on 0.2–1.0 % of test predictions in both ReLU tasks, and 0.03–1.4 % in the linear network. On shifted inputs the figure is 1.3–3.1 % in the hard task.

**Interpretation:**
* The swap intervention shows **optimizer-specific movement that is real but small, and depends on the pair and the stage.**
  * The robust cases are moves into the optimizer that selects the most distinct solutions: Muon in the ReLU tasks, Adam in the axis-aligned linear network.
  * Moves away from such an optimizer show little specific movement.
* **Swaps from SGD into Adam or Muon in the hard task move away from the target bank** (attraction significantly negative in several cells). So "attractor" is too strong a description.
* Under fixed-loss scoring every branch performs the same relative descent. The specific effects therefore cannot be explained by one optimizer doing more of the training.

## 5. Do swaps change robustness?

ReLU, f = 0.90. Spearman ρ between each swapped branch's change in shifted accuracy (relative to its control) and the listed change (`followup_robustness_link.csv`):

| Predictor | Hard ReLU ρ | Simple ReLU ρ |
|---|---:|---:|
| Δ gradient nonlinearity | +0.78 | −0.50 |
| Δ Jacobian effective rank | +0.39 | −0.57 |
| Δ robust sensitivity | +0.79 | +0.92 |
| Δ spurious sensitivity | −0.77 | −0.94 |
| Attraction to target bank | −0.50 | −0.02 (p = 0.70) |

All entries have p < 0.001 unless shown.

- **Swaps change shifted accuracy by at most 1.0 point in the hard task and 2.5 points in the simple task.**
- **Whether added complexity helps depends on the task.**
  - In the hard task, where the robust signal is nonlinear, a swap that makes the function more nonlinear makes it more robust (ρ = +0.78).
  - In the simple task, where the robust signal is linear, the sign reverses (ρ = −0.50): extra nonlinearity goes with less robustness.
- Moving toward the target bank is not associated with better robustness. In the hard task it is associated with slightly worse robustness (ρ = −0.50), because the most distinct bank, Muon's, is the less robust one at middle and late.
- Feature-sensitivity changes and shifted accuracy partly measure the same thing (§1). These correlations describe *how* robustness changes; they are not independent evidence.

## 6. Conclusions

1. **Optimizers select measurably different functions among risk-equivalent predictors**, in function-space position and in decisions. The effect is significant in all three settings but small next to seed-to-seed variation: 1–33 % above it, with decision disagreement under 1 percentage point on test.
2. **The clearest optimizer-controlled property is Muon's.** In both ReLU tasks, at matched loss, it selects functions with higher input-gradient effective rank, and at intermediate loss these rely more on linear shortcuts. In the hard task Muon picks up the nonlinear robust signal earlier but ends up less robust (−2.9 points shifted accuracy at loss 0.05) and slightly less accurate in-distribution.
3. **Adam's distinctive behaviour depends on the basis.** In the rotated hard task, SGD and Adam select nearly the same functions.
4. **Causal swaps** produce small optimizer-specific movement, mainly toward the optimizer with the most distinct solutions. They change robustness by at most 1–2.5 points, and convergence toward an optimizer's bank doesn't explain the change. It runs through feature reliance and complexity, and the direction of the complexity effect depends on whether the robust signal is nonlinear (hard task, ρ = +0.78) or linear (simple task, ρ = −0.50).

## 7. Limitations

- **Scope:** synthetic tasks, one width (128), 20 seeds.
- **Tuning:** grid-edge learning rates for SGD and Adam in the hard task and for all optimizers in the linear network. The search scores validation loss after 300 steps, which favours speed.
- **Checkpoint timing:** the simple-task early checkpoint is dominated by initialization (15–28 steps), and its late checkpoint is overfit. The hard task avoids both.
- **Metric coupling:** in the hard task, nonlinearity and shortcut use are linked by design.
- **Hessian:** values come from 12 power iterations from an unseeded random start, so small curvature differences are unreliable. A CPU/GPU comparison flipped one of them.
- **Linear network:** per-neuron balancing removes only part of the parameter symmetry, and the complexity metrics are trivial.
- **Replication:** an earlier CPU run of the corrected simple ReLU design (`outputs/local-relu-fixedloss/`) and its GPU repeat (`outputs/orcd-relu-fixedloss/`) gave the same swap results in all 36 cells. The v2 reruns add metrics and reproduce those swap results exactly.

**Superseded (do not cite):**
- `orcd-full-a100`, `orcd-linear-a100`, `orcd-*-shifted`, and `orcd-*-20seeds`.
- These used trajectory-based swap scoring, kept same-seed models in banks, used unpaired tests, used a linear control with a unique minimizer, and reported raw, scale-dependent sharpness.
- Withdrawn claims: "+0.09 SGD↔Muon attraction", "Muon 2.4× sharper at loss 0.04", "SGD more robust than Adam at middle (simple task)", and "linear control shows no attraction".

**Reproduce:**
- Cluster: `./scripts/orcd_submit.sh pipeline configs/relu_hard.yaml <name>`, or `run` for the other two configs.
- Local: `optimizer-bias run --config <config> --output outputs/<name>`.
- Re-analysis: `optimizer-bias analyze --config outputs/<name>/resolved_config.yaml --output outputs/<name>`.
