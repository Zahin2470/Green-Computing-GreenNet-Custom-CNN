# Pruning-warning adjudication (2026-12-06, evidence-reviewed)

29 of 180 pruning jobs carry verification_status=WARNING (validation
prediction_disagreement == 0 vs their unpruned parent). Evidence reviewed
per-job from results/warnings_review.json + each result.json compression_audit
+ the parents' latency_diagnostics.json. Decision: ACKNOWLEDGE all 29.

## Group A - Fashion-MNIST unstructured, 4 models x 5 ratios = 20 jobs
Pattern (identical in all 20):
- compressed_effective_sha256 == immediate_effective_sha256 (selected model is
  the epoch-0 initial pruned state; recovery trained honestly - train loss fell
  0.027->0.0096 - but never beat the initial accuracy, so best_epoch stayed 0)
- max_abs_weight_difference vs parent in [1.6e-41, 5.8e-19]: every masked weight
  differed from the parent by at most ~1e-19, i.e. 12+ orders of magnitude below
  float32 accumulation resolution (~1e-7). Zeroing such weights provably cannot
  alter any logit; bit-identical outputs are the correct arithmetic.
- Root cause verified in parent diagnostics (bitwise subnormal counts):
  Fashion MobileNetV2 61.5% subnormal params (1.38M/2.24M), Fashion
  EfficientNet-B0 82.2% (3.30M/4.02M); MNV3/ShuffleV2 no diagnostic record but
  audit evidence identical. 30-epoch recipe + flush_denormal=false drove the
  weight mass into the subnormal range; global-L1 pruning at 10-50% selects
  exactly these numerically-dead weights.
- mask integrity: regrown_masked_weights == 0 everywhere; mask hashes match;
  after.eligible_sparsity == target ratio.

## Group B - MNIST unstructured, 9 jobs (MNV2 r0.1/.3/.4/.5, MNV3 r0.1-.4, EffB0 r0.5)
prediction_disagreement == 0 with NONZERO, ratio-scaled logit differences
(r0.1: max 1.4e-4 ... r0.5: max 0.62). Real weights were pruned and behavior
perturbed microscopically; no argmax flipped across 5,000 validation images.
Straightforward benign robustness (MNIST MNV2 has 0.3% subnormal params, so its
prunes hit real weights).

## CIFAR-10
Zero warnings: every CIFAR prune changed predictions. Consistent with parents
having normal-scale weight distributions.

## Consequence for the paper (disclose, do not hide)
On Fashion-MNIST, unstructured L1 pruning at 10-50% removed ONLY numerically
dead (subnormal/denormal-range) weights: real accuracy, latency and serialized
size are unchanged by construction, so unstructured-pruning compression claims
on Fashion-MNIST must be scoped to "storage-level sparsity of numerically dead
weights" - the behavior/energy/latency axes are identical to the parent. The
MNIST (micro-perturbation) and CIFAR (real degradation/recovery) rows carry the
live compression signal. Acknowledgment via freeze
--acknowledge-pruning-warnings --allow-failed-compression; the consistency
report lists the WARNING rows.
