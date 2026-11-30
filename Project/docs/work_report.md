# Work report: optimizer comparison on a two-layer network

This report covers the implementation, the training pipeline, the design choices, and the measurements from the finished runs. The current results are the two shifted runs, `outputs/orcd-relu-shifted/` and `outputs/orcd-linear-shifted/`. An earlier pair of runs used a weaker shift and, for ReLU, a higher late loss. Those runs are cited only where they change the story.

## 1. What was built

The experiment lives in `Project/` as the Python package `optimizer_bias`. It trains a depth-two classifier

\[
f(x) = w_2^\top \sigma(W_1 x)
\]

with a bias on the hidden layer and a bias on the output. The primary run uses ReLU. The control uses a linear activation, for which the code also stores the exact end-to-end weight \(w_2^\top W_1\).

Only \(W_1\) is updated by the optimizer under study: SGD, Adam, or Muon. The hidden bias, the output weights, and the output bias always take the same momentum-SGD step, with learning rate 0.01. That split keeps the readout rule identical across conditions. Muon is a momentum buffer, a Nesterov-style mix with the current gradient, five Newton–Schulz iterations, and a scale by the square root of the matrix aspect ratio. SGD uses momentum 0.9, the same momentum as Muon, so the SGD arm is momentum SGD rather than plain gradient descent. Weight decay is 0. Hidden weights are initialized with Kaiming uniform, output weights with Xavier uniform, and both biases at zero.

The data are one fixed synthetic binary-classification problem, seed 520. There are 4096 training points, 2048 validation, 2048 test, and 2048 shifted, in 20 dimensions. Feature 0 is the robust feature: label sign times strength 1, plus noise of scale 1. Feature 1 is the spurious feature: strength 1.5 and noise 0.5, with a sign that agrees with the label with a chosen probability. The other 18 coordinates are standard normal noise. Inputs are standardized with the training mean and standard deviation. During training the spurious sign agrees with the label 95% of the time. On the shifted set that agreement probability is now 0. In this generator, agreement 0 means the spurious sign is always opposite the label.

Each condition uses seeds 0 through 4. Training is deterministic given the seed. Minibatches are a fixed permutation schedule, batch size 256.

## 2. Pipeline

I built the path from the laptop to a finished study. The cluster does not run a notebook. A command on the laptop verifies the code, copies the project, refreshes the remote environment, and submits one Slurm job that tunes learning rates and then trains. I also built the checks that decide whether the files that come back are a complete run.

### What I added

`src/optimizer_bias/orcd.py` is the cluster client. It reads `config/orcd.yaml` (host, user, remote project path, scratch path, partition, GPU, memory, wall time). It opens an SSH control socket so later commands reuse one Duo login. It rsyncs `Project/` to `/home/sqcheng/9.520StatLearning/Project`, excluding the virtualenv, outputs, and logs. It runs the remote bootstrap, which creates `.venv` and installs this package. It builds the `sbatch` command and appends one JSON line to `logs/orcd-jobs.jsonl` plus `logs/latest_orcd_job.json`.

`scripts/orcd_job.sbatch` is what Slurm executes on the GPU node. `scripts/orcd_submit.sh` is the laptop entry point. `orcd_watch.sh` polls `squeue` and tails the Slurm log. `orcd_download.sh` rsyncs a named scratch directory back to `Project/outputs/`. `orcd_ensure.sh` waits for the job, downloads, and checks the artifacts.

`src/optimizer_bias/tuning.py` is the learning-rate search the job runs before training. `validate_output.py` is the check I added after the first successful run: it refuses a directory that is missing the manifest, the 45 checkpoints, the swap table, or the three figures. The commands `verify-output` and `verify-study` call that check.

Two failures changed the client. Job 26977068 died in about a second because Slurm copies the batch script to `/var/spool/slurmd` and the script looked for `.venv` next to that copy. I stopped deriving the project path from the script and pass `/home/sqcheng/9.520StatLearning/Project` as the fifth argument, with `sbatch --chdir` set to that directory. H200 requests on `mit_normal_gpu` sat pending, so `config/orcd.yaml` was switched to one A100 on `mit_preemptable`. The four finished jobs used that allocation: 4 CPUs, 32 GB, 6 hour limit, Python 3.12, PyTorch built for CUDA 13.

### What one submission does

`./scripts/orcd_submit.sh pipeline configs/default.yaml orcd-relu-shifted` calls `optimizer-bias orcd submit`. Unless `--skip-verify` is set, that first runs the local tests. It then SSHs to the login node, rsyncs the tree, and reinstalls the package into the remote virtualenv so the GPU job imports the code that was just copied. Then it submits:

```text
sbatch --parsable --chdir <remote project> -G a100:1 --partition mit_preemptable
  scripts/orcd_job.sbatch pipeline <config> <scratch output> 300 <remote project>
```

On the compute node the script does five things, in order.

1. It refuses to start if `.venv/bin/python` is missing or if CUDA is not visible.
2. In `pipeline` mode it runs `optimizer-bias tune` for 300 steps. For each optimizer the candidates are half, one times, and twice the YAML learning rate, scored by the mean over the five seeds of the best validation loss. The chosen rates are written to `<output>-tuning/tuned_config.yaml` on scratch. Weight decay, momentum, batch size, the auxiliary learning rate, and the Muon step count are not in that search.
3. It runs `optimizer-bias run` on that tuned file. That trains 15 base models, saves the matched-loss checkpoints, runs 135 continuations, and writes the CSVs and figures into the scratch output directory.
4. The Slurm log goes to scratch, not the home directory: `scratch/logs/pipeline-<timestamp>-<jobid>.out`.
5. Nothing is copied to the laptop until `orcd_download.sh <output-name>`. The verify command then checks the local copy.

`tune` and `run` are separate modes when only one of those stages is needed. The studies that produced the tables used `pipeline`, so the training rates are the tuned ones, not the centers written in the YAML. Those centers are SGD 0.05, Adam 0.003, and Muon 0.02. After the search, ReLU used SGD 0.1, Adam 0.006, and Muon 0.02. Linear used SGD 0.1, Adam 0.006, and Muon 0.04.

Local CPU or MPS runs use the same `tune` and `run` commands without Slurm. They were used to choose the loss targets and to debug. The numbers below come from the A100 jobs.

Finished cluster jobs:

| Job | Output | Config actually used | Wall time | Status |
|---|---|---|---|---|
| 26977810 | `outputs/orcd-full-a100/` | ReLU, 1500 steps, late loss 0.10, shift agreement 0.05 | about 5 min | completed |
| 26985612 | `outputs/orcd-linear-a100/` | Linear, 1500 steps, losses 0.16 / 0.15 / 0.14, shift agreement 0.05 | about 4 min | completed |
| 27374335 | `outputs/orcd-relu-shifted/` | ReLU, 6000 steps, late loss 0.04, shift agreement 0 | 8.5 min | completed |
| 27374359 | `outputs/orcd-linear-shifted/` | Linear, 1500 steps, same losses, shift agreement 0 | 3.6 min | completed |

Selected learning rates after the shared search: ReLU uses SGD 0.1, Adam 0.006, Muon 0.02. Linear uses SGD 0.1, Adam 0.006, Muon 0.04. The YAML centers are still 0.05, 0.003, and 0.02. The factor-of-two grid is what moved SGD to 0.1 in both studies and Muon to 0.04 on the linear study.

Both shifted runs passed an artifact check: 15 base runs, 45 checkpoints, 135 swap branches, the analysis tables, and the three figures. Every checkpoint is inside the 5% training-loss tolerance.

## 3. Design choices

### Matched loss, not matched step

The comparison is at a shared training loss because the optimizers descend at different speeds. SGD at learning rate 0.1 is still near loss 0.08 after 1500 steps. Muon is already near \(7 \times 10^{-4}\). Comparing them at step 1500 would compare different losses. Comparing them at step 100 would compare Muon after it has passed the loss SGD has not reached.

The code trains the full budget, records the loss every step, and keeps the snapshot closest to each named target. A snapshot counts only if the relative error is at most 5%. If any seed misses, the run stops. The swap does not start from the final weights. It starts from that snapshot.

The first targets in the code, 0.55, 0.35, and 0.20, were round cuts below the initial logistic loss of about 0.69. On this data the loss falls through all three in the first few dozen steps, so they were not three stages of training. They were replaced after looking at the training curves.

For ReLU, the targets became 0.20, 0.12, and 0.10. Those are levels all three optimizers pass inside 1500 steps. SGD is the constraint: after 1500 steps its five seeds finish between 0.075 and 0.079, so 0.04 was unreachable and 0.10 was about as low as that budget allowed. A later one-seed pilot at SGD learning rate 0.1 crossed 0.04 at step 3150 and finished step 6000 at 0.012. Adam crossed 0.04 near step 1200 and Muon near step 400. The ReLU budget was therefore raised to 6000 steps and the late target to 0.04. Early and middle stayed 0.20 and 0.12. The shifted ReLU run hits 0.04 for every seed.

For the linear network, training loss flattens near 0.133 for all three optimizers. That is the floor on this non-separable data, so a target of 0.04 is impossible. The three labels sit just above the floor, at 0.16, 0.15, and 0.14. They are close together because there is almost no loss left once the linear model has fit. Extra steps would not create a lower common level.

### What “early”, “middle”, and “late” mean

The names are loss levels, not fractions of the step budget. On the 6000-step ReLU run, loss 0.04 is late for SGD and early for Muon. Muon passes 0.04 by about step 400 and then continues. That mismatch in time is intentional. The alternative, stopping every optimizer at its own final loss, would compare different training losses.

### The swap

Each checkpoint is copied three times and continued with SGD, Adam, and Muon. The continuation that keeps the original optimizer is the control. The new optimizer is constructed from scratch, so SGD momentum and Adam’s moment estimates do not carry over. All three branches see the same minibatch order for 300 steps. The schedule seed depends on the source seed and the checkpoint, not on which optimizer continues.

Along each base run the code also keeps a thinned set of snapshots, at least 1% apart in relative training loss. A continuation is compared with those snapshots at the nearest training loss, not at the same step. Members of the target optimizer’s own run are excluded when the source is that optimizer, so a model is not scored against itself. If no snapshot falls inside the 5% band, the distance is missing and that point is dropped from the score.

The attraction score at a given step is

\[
A = d(\text{control}, \text{target bank}) - d(\text{switched}, \text{target bank}),
\]

with the control row chosen at the nearest training loss. Positive \(A\) means the switched branch is closer to the target bank than the control is. The reported number is the mean over the five seeds at the last eligible step. The interval is a bootstrap of that mean, 2000 resamples, 95%. A pair is counted as positive only when the lower end is above zero.

### Two distances

Output distance is the root-mean-square gap between logit vectors after each vector is divided by its own root-mean-square. Dividing by the root-mean-square removes a pure scale difference. The first runs computed this only on the in-distribution test set. There every optimizer is about 95% accurate, and the within-optimizer distance was as large as the between-optimizer distance.

The second runs keep that test-set distance and add the same distance on the shifted set, where the spurious sign is always reversed. Pairwise tables contain both `output_distance` and `shifted_output_distance`. Swap tables contain `distance_to_*_bank` and `distance_to_*_bank_shifted`. Figures 2 and 3, and `attraction_summary_shifted.csv`, use the shifted bank. The test-set attraction summary is still written.

Input sensitivity stays on the test set. It is \(\mathbb{E}\|\nabla_x f\|^2 / \mathbb{E}|f|^2\), with the numerator also split into feature 0 and feature 1. The denominator removes the effect of larger logits. The top Hessian eigenvalue of the training loss is computed only at the late checkpoint, with 12 power iterations on the first 512 training examples. It is not part of the swap score.

### The shift

Agreement probability 0.05 already makes the spurious feature anti-aligned with the label. A correlation check on that setting is below −0.7. Setting the probability to 0 removes the remaining 5% of shifted points whose spurious sign still matches the label. It does not create a new kind of shift. The first runs used 0.05. The current runs use 0.

## 4. Results from the current runs

Test accuracy is about 0.94–0.95 for every optimizer at every checkpoint. Training loss matches by construction: ReLU at 0.20, 0.12, and 0.04; linear at 0.16, 0.15, and 0.14.

### Function-space clusters

The ratio of between-optimizer distance to within-optimizer distance is about 1 on both evaluation sets.

| Run | Split | Early | Middle | Late |
|---|---|---:|---:|---:|
| ReLU | test | 0.96 | 1.09 | 0.98 |
| ReLU | reversed | 0.98 | 1.19 | 0.97 |
| Linear | test | 0.98 | 0.96 | 1.05 |
| Linear | reversed | 0.98 | 0.97 | 1.05 |

Absolute distances are larger on the reversed set. Early ReLU within-optimizer distance is about 0.61 there and about 0.31 on the test set. The predictions move more when the spurious feature is flipped, but a different optimizer is not farther away than another seed. The middle ReLU checkpoint on the reversed set is the largest ratio, 1.19. The earlier ReLU run, stopped at loss 0.10, had the same overlap. Reaching loss 0.04 did not create separate clusters.

### Shortcut use

At ReLU losses 0.20 and 0.12, Muon puts more input sensitivity on the spurious coordinate and has lower shifted accuracy. At the middle checkpoint, shifted accuracy is about 0.31 for SGD, 0.29 for Adam, and 0.24 for Muon. At loss 0.04 the three accuracies are 0.347, 0.350, and 0.345, and spurious sensitivity is about 0.34 for all three. The linear run shows the same early Muon deficit. Its late shifted accuracies are 0.32 for SGD, 0.29 for Adam, and 0.34 for Muon. Late linear end-to-end weights, from the earlier linear run at the same training losses, put more magnitude on the spurious coordinate than the robust one for every optimizer: Adam about 2.33 versus 2.87, SGD about 3.13 versus 3.62, Muon about 3.60 versus 3.97.

### Swaps

On the reversed-set bank, 11 of 18 ReLU pairs have a bootstrap interval entirely above zero. The early means are the large ones: SGD continued with Muon is +0.087, and Muon continued with SGD is +0.052. Adam continued with Muon is negative at every checkpoint, about −0.018 early and −0.017 late. At loss 0.04, Muon still moves toward both SGD and Adam, while SGD continued with either Adam or Muon moves away from those banks. The early scores remain small next to the within-optimizer distance of about 0.61.

The test-set attraction table has the same signs and smaller magnitudes. The earlier ReLU run, with late loss 0.10 and shift agreement 0.05, had the same early pattern: most early swaps positive, Adam toward Muon negative.

The linear reversed-set table has 3 of 18 pairs positive. All three are moves toward SGD: Muon to SGD early and late, and Adam to SGD late. SGD continued toward Adam or Muon is negative at the middle and late checkpoints. That is the same 3-of-18 pattern as the first linear run.

### Curvature

At ReLU loss 0.04 the top Hessian eigenvalue is 1.22 for SGD, 1.88 for Adam, and 3.02 for Muon. On the linear model at loss 0.14 the order is Adam 0.70, SGD 0.56, Muon 0.46. The linear values match the first linear run, which used the same training budget. The first ReLU run, at loss 0.10, had a much smaller gap: SGD 0.83, Adam 0.90, Muon 1.00. The wider gap appears only at the lower loss. At that same checkpoint the function distances still overlap and the shifted accuracies match.

## 5. What the measurements come to

On this network and this data, matched training loss and matched test accuracy do not come with separate function-space clusters for SGD, Adam, and Muon. That remains true on the reversed spurious set and at ReLU loss 0.04.

Muon is more dependent on the spurious feature partway through ReLU training. That shows up as lower shifted accuracy at losses 0.20 and 0.12. It is gone at loss 0.04.

Early ReLU swaps move a small distance toward the other optimizer’s bank, except Adam continued with Muon, which moves away. The linear network does not show that early pattern. At the lowest ReLU loss, sharpness differs by about a factor of 2.5 between Muon and SGD, while predictions and shifted accuracy do not.

## 6. Corrected design (supersedes sections 4–5 and the earlier follow-up)

An audit found problems with the original analysis:
- Swaps were scored after different amounts of post-swap descent.
- Same-seed models were left in non-source banks, and tests were unpaired.
- The linear control had a unique minimizer.
- Sharpness was not invariant to layer rescaling.

The fixes:

| Change | Where |
|---|---|
| `swap.scoring: fixed_loss`, `swap.loss_fractions: [0.9, 0.95]` (primary 0.9), `swap.max_steps` | `config.py`, `train.continue_to_losses`, `experiment._fixed_loss_swaps` |
| `analysis.exclude_shared_seed` | `experiment._bank_members` and the endpoint bank distances |
| Paired endpoint tests; block-permutation cluster test excluding same-seed pairs | `followup.py` |
| Per-neuron balanced Hessian at every checkpoint (`hessian_top_eigenvalue_balanced`) | `metrics.balanced_copy` |
| Separable linear control: d = 512, n_train = 256 | `configs/linear_separable.yaml` |
| Validator understands fixed-loss runs | `validate_output.py` |

Every change has a test (24 tests pass). The corrected runs are `outputs/local-relu-fixedloss/` and `outputs/local-linear-separable/`, both CPU, both pass `verify-output`. A GPU replication of the ReLU run (Slurm 30101766, `outputs/orcd-relu-fixedloss/`) reproduced every swap and cluster conclusion, and 61 of 63 endpoint tests. Results and limitations are in `docs/EVALUATION.md`, which replaces every earlier results summary, including the numbers in section 4 above.

## 7. Added metrics and harder task

- **Function metric 1, function-space position.** Output distance plus prediction disagreement: pairwise, to each bank, and from each swapped branch to its control.
- **Function metric 2, feature-agnostic complexity.** Input-gradient effective rank and gradient nonlinearity, plus noise-feature sensitivity.
- **Independence.** The analysis reports pooled and within-optimizer metric correlations (`followup_metric_correlations.csv`) and the variance explained by optimizer (`followup_metric_eta2.csv`). Metrics that are constant by construction are skipped.
- **Hard task** (`data.task: hard`, `configs/relu_hard.yaml`): XOR robust signal, three linear spurious features, randomly rotated inputs, and spurious features uninformative under shift.
- **Runs** (all completed, all pass `verify-output`):

| Slurm job | Output |
|---|---|
| 30108330 | `outputs/orcd-relu-hard` |
| 30108281 | `outputs/orcd-relu-fixedloss-v2` |
| 30108298 | `outputs/orcd-linear-separable-v2` |

- 29 tests pass. Results are in `docs/EVALUATION.md`.
