GreenNet local-GPU experiment - evidence package
=================================================
Generated: 2026-12-06 (UTC timestamp in sha256_manifest.json)

WHAT THIS IS
The complete, binary-free evidence tree of the 350-job GreenNet compression/
energy study run on this workstation (RTX A4000, torch 2.10.0+cu128), frozen
before any official-test evaluation (freeze.json), per package protocol v1.0.

WHERE THE MANUSCRIPT NUMBERS LIVE
  publication/                      tables (JSON+CSV+LaTeX), figures (PNG+PDF),
                                    manuscript_consistency.json  <- REVIEW THIS
  overall_results.json              energy ledger + Green Score inputs
  overall_statistics.json           seed summaries, paired stats, McNemar
  main_table_3..5 (publication/)    per-dataset primary benchmark (19 rows each)
  main_table_13_mcnemar             54-comparison exact family (Holm-adjusted)
  main_table_16_kd_tradeoff         KD vs scratch per dataset

PROVENANCE / AUDIT
  freeze.json                       hash-bound selection manifest (validation-only)
  experiment_registry.json          all 350 jobs: 335 COMPLETED + 15 FAILED
  project.json, environment.lock.txt, experiment_plan.json, preflight.json
  splits/                           partition fingerprints
  jobs/<id>/                        result.json, final_test.json, profiling.json,
                                    memory.json, training_history.json, energy/ events,
                                    checkpoints/ epoch METADATA (no binaries),
                                    latency_diagnostics.json, test_predictions.npz
  warnings_review.json              the 29 reviewed pruning warnings

KNOWN, DOCUMENTED FINDINGS (do not hide in the manuscript)
1. 15 FAILED jobs = pruning_grid * ShuffleNetV2 * structured (all ratios, all
   datasets): torch-pruning 1.6.1 ZeroDivisionError on channel-split groups.
   Documented non-core incompatibility; acknowledged via
   freeze --allow-failed-compression; rows absent from tables.
2. 29 WARNING jobs (acknowledged after evidence review): unstructured prunes
   with identical validation predictions. On Fashion-MNIST the pruned weights
   were numerically dead (parents carried 61.5-82.2% subnormal parameters;
   flush_denormal=false). Unstructured-pruning rows for Fashion-MNIST must be
   scoped as storage-level sparsity only (no behavior/latency/energy change).
   Full adjudication: warnings_adjudication.md (kept beside the zip, ops folder).
3. 4 final-test rows (MNV2 30% unstructured, MNIST+Fashion) show identical
   original/pruned test predictions - same subnormal context; consistency
   report lists them; footnote before submission.
4. Energy: 2.4544 kg CO2e known measured subtotal (5.889 kWh); 256 events are
   UNRESOLVED (shorter than the 5 s sampling interval, or interrupted) and are
   null in the ledger by protocol - never zero-filled.
5. Package bug found at analyze stage (analysis.py:194 duplicate job_id
   keyword in supp_table_15 build). Bypassed with a read-wrapper driver
   (_greennet_ops/run_analyze_fixed.py); package files left byte-identical.

NOT INCLUDED (by design)
  *.pt checkpoints, dataset archives, virtualenv. To RE-RUN anything, copy the
  full results/ tree + package + .venv instead. sha256_manifest.json lists
  every file above with its hash.
