# GreenNet — local GPU experimental package

**Version:** 1.0. The paper's results come from one execution of this package (350 planned jobs on a Windows workstation with an NVIDIA RTX A4000 GPU); its records are in [`../GreenNet Results Evidence/`](../GreenNet%20Results%20Evidence). Open this folder in VS Code; run `GreenNet_Local_GPU.ipynb` using the Python environment created below. The notebook is an orchestrator for the included Python modules, not a collection of old Kaggle outputs. No trained weights are included.

**Important:** Run the local environment check and smoke tests before the expensive experiments. The delivered implementation was tested on CPU with synthetic inputs; actual CUDA training, full dataset execution, dependency-aware pruning, and CodeCarbon monitoring must be verified on your PC. Do not submit generated results until the integrity report and underlying diagnostics have been reviewed.

## 1. Installation

Assumes an NVIDIA CUDA-capable GPU, Windows 10/11 or Linux x86-64 and a compatible driver. Python 3.11 or 3.12 is recommended. Install the Microsoft Python and Jupyter VS Code extensions. A compatible driver is required; the PyTorch wheel supplies its CUDA runtime, so a system-wide CUDA toolkit is not normally required for this package. Check `nvidia-smi` before installing.

Windows PowerShell (from the extracted package root):

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -m ipykernel install --user --name greennet-local --display-name "GreenNet Local GPU"
```

If PowerShell activation is blocked, use `.\.venv\Scripts\python.exe` directly in place of `python`, or activate in Command Prompt with `.venv\Scripts\activate.bat`; do not weaken system execution policy unnecessarily.

Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python -m ipykernel install --user --name greennet-local --display-name "GreenNet Local GPU"
```

The pinned torch/vision pair is a deliberate new reference environment, not a claim that old Kaggle runs used that build. For a GPU/driver requiring another CUDA wheel, use the official [PyTorch previous-version instructions](https://pytorch.org/get-started/previous-versions/) and the corresponding index (e.g. `cu130` if appropriate). Check support for your exact GPU, driver and OS. Do not mix environments in one results directory. `requirements.txt` pins the tested core scientific-library versions, with bounded ranges for uninstalled optional dependencies. `results/environment.lock.txt` records the *actual* resolved `pip freeze` at execution, not a fictitious fully tested GPU lock. Archive it with the outputs. Online downloads are required for initial public datasets and the official ImageNet V1 weights; TorchVision validates the dataset archives and checkpoint hash prefixes. Full downloaded weight hashes and dataset fingerprints are recorded. No previous research artifacts are required.

## 2. Configuration before execution

Open `config.json`. Default device is `cuda:0`, FP32, five training seeds (42, 123, 246, 456, 1024), split seed 2026, training batch 64, controlled grayscale batch 128, and validation/test batch 128. All job configurations and the exact runtime environment are hashed. If you need a different batch size or device, decide **before** real runs, apply uniformly within matched cohorts, and use a new `results_dir` whenever any material setting changes. Do not use automatic OOM batch shrinkage during a comparison. `workers=0` is deliberate for Windows and reliable epoch-boundary resume; increasing workers changes the experiment protocol. `precision=fp32` is required; AMP is not implemented, rather than silently changing precision. `energy_boundary=combined_epoch` preserves the target-task training+validation accounting boundary. Set `separate_train_validation` before any run if independent estimates are needed; shorter validation phases may yield null costs and thus unresolved Green Scores. The optional repeated inference energy pass runs for 15 seconds on each main CPU configuration and applicable GPU configuration, separately from timing. Set `inference_energy_seconds=0` to disable it explicitly. Set `country_iso_code` to the actual physical training location if using CodeCarbon offline (e.g. `BGD` only if appropriate); otherwise online detection is used and actual reported country must be verified. Do not choose a favorable carbon intensity after seeing results.

A full default run is **350 distinct jobs**, not 350 full training jobs: 104 original/control fits, 48 KD candidate fits, 90 unstructured recoveries, 90 structured recoveries, and 18 quantization conversions. The 45-run cohort reuses nine compatible seed-42 original fits within this new project. The remaining seed-42 baselines bring the reference cohort to 54 fits. The 50 controlled runs are separate. Up to 143 frozen configurations receive final test evaluation and profiling. Only the 57 predetermined main benchmark configurations (19 per dataset) feed the main 54-test McNemar family. The KD grid and non-primary pruning ratios remain validation-only. There may be missing compressed configurations if the backend cannot correctly implement them; never substitute original models.

Budget: 104 original/control fits + 48 KD fits with 10/30/40 epochs + 180 recoveries with 5/10/15 epochs by dataset = 5,920 training/recovery epochs (exact per-job counts in the plan; calculate your budget from measured per-epoch time, not a promised runtime). For instance, 30 seconds/epoch implies roughly 49 GPU-hours for fitting only; 2 minutes/epoch implies roughly 197 GPU-hours. This is illustrative, excludes downloads, diagnostics, profiling, energy monitoring overhead and exports, and is not a benchmark of your hardware. Reserve ample disk space (tens of GB or more); checkpoints include optimizer states. Default retains current/latest and best binary checkpoints, per-epoch JSON history and hashes for retired binaries, initial compressed topology and final model states. Set `keep_all_epoch_checkpoints=true` before beginning only if sufficient storage is available. Do not move or rename the result tree mid-run: its records include absolute artifact paths.

## 3. Run with the notebook (recommended)

Open `GreenNet_Local_GPU.ipynb` in VS Code and select the **GreenNet Local GPU** kernel. Run the check, smoke and plan cells first. Read `docs/EXPERIMENT_PLAN.md`. The notebook uses `sys.executable -m greennet.run` to execute each stage in a separate process, avoiding stale notebook objects. Set the explicit execution switches to True only when ready. Inspect the early MobileNetV2 pruning and latency diagnostic JSON records before launching the full grid. Review all warnings before freezing the project; the test set is not loaded by fit or diagnostic modules.

## 4. Terminal commands (equivalent)

```bash
python -m greennet.run check
python -m unittest discover -s tests -v
python -m greennet.run smoke
python -m greennet.run plan
python -m greennet.run prepare
python -m greennet.run fit --cohort reference --seed 42
python -m greennet.run fit --cohort pruning_grid --kind unstructured --dataset Fashion-MNIST --model MobileNetV2
python -m greennet.run fit --cohort pruning_grid --kind unstructured --dataset CIFAR-10 --model MobileNetV2
python -m greennet.run diagnose
python -m greennet.run fit
python -m greennet.run status
```

Review `results/jobs/*/result.json`, `compression_audit`, stage ledger and `latency_diagnostics.json`. Identical predictions are not proof of either a bug or robustness. Investigate newly masked nonzero weights, effective weight fingerprints, best recovery epoch, validation logit differences, and subnormal counts. The measured timing policy is predeclared, not chosen after diagnostic outcomes. Once all jobs are complete and you've reviewed the diagnostics:

```bash
python -m greennet.run freeze
python -m greennet.run profile
python -m greennet.run test
python -m greennet.run analyze
```

For an unattended complete run, `python -m greennet.run all` performs the stages sequentially; the staged notebook is safer. Do not start two writers in the same results directory. `--config other.json` must appear before the subcommand. A filtered `fit` automatically runs compatible dependencies. `fit --job <id>`, `fit --dataset CIFAR-10`, `fit --cohort gray_control`, `fit --kind kd`, and `fit --seed 123` are supported. `test` may be filtered after the complete freeze. `profile` interleaves rounds across the complete frozen group and is not filtered, to retain comparable timing conditions. `analyze` never starts training or test evaluation.

## 5. Resume and failures

Re-run the same command with the same config/environment. Completed jobs are verified and skipped. In-progress fits restore the latest durable epoch checkpoint, optimizer, scheduler, RNG states, history and best-checkpoint pointer. Interrupted work restarts from the last **completed epoch**, not an arbitrary minibatch. A failed job requires explicit `--retry-failed`. `--continue-on-failure` records a failure and continues other jobs; inspect the traceback before proceeding. If your machine shut down abruptly, verify no writer is running before removing `results/writer.lock`. Preserve all attempt/energy records, including interrupted and unresolved events. A crash between measurement and checkpoint publication can leave an orphan energy event; it remains in the project ledger but is not counted as a completed training epoch. Do not reuse any checkpoint from an old Kaggle run. Use a new output tree for any material protocol change, or a fresh documented attempt if a failure requires code/environment changes.

Freeze requires all fits and KD candidates to complete. The local `smoke` command records a protocol-bound PASS; fitting cannot start without it. Identical pruning-prediction warnings require explicit review before `freeze --acknowledge-pruning-warnings`. An acknowledgment does not certify scientific validity. A failed compression configuration can be explicitly acknowledged via `freeze --allow-failed-compression`; this does **not** certify it or fill its results, and the consistency report records missing rows. Review any warnings and unsupported variants before this step. After freezing, training is prohibited in that tree. If experimental errors are subsequently discovered, create a new documented protocol and report why the original experiment was invalidated. Do not optimize configurations based on the final test metrics.

## 6. Outputs and reproducibility

```text
results/
  project.json                     settings, environment and code hashes
  experiment_plan.json             immutable job identities/dependencies
  environment.lock.txt              actual installed environment
  splits/<dataset>.json             full train/validation indices and fingerprints
  jobs/<job-id>/
    experiment_config.json          actual recipe and protocol
    environment.json
    checkpoints/epoch_*.pt          current/best binaries (or all if configured)
    checkpoints/epoch_*.json        every saved epoch's metadata and hashes
    latest.json, best.json          durable checkpoint pointers
    selected_model.pt / .json       frozen validation-selected weights and metadata
    training_history.json           per-epoch train/validation records
    energy/<event-id>.json          detailed timestamped nonoverlapping stage ledger
    compression_setup.json          when applicable
    result.json                     fitting, selection and integrity record
    latency_diagnostics.json        selected baseline diagnostics
    profile_rounds/*.json           raw CPU/GPU timing samples
    profiling.json, memory.json     host/GPU measurements
    final_test.json                 final frozen evaluation
    test_predictions.npz            aligned IDs, labels, logits, probabilities, predictions
  freeze.json                      hash-bound final model selection manifest
  experiment_registry.json         consolidated job-level evidence
  overall_results.json              JSON publication inputs and energy ledger
  overall_statistics.json           actual seed-level and paired statistics
  publication/                      JSON, CSV, LaTeX, PDF/PNG and consistency report
```

Epoch metadata and main result records are schema-validated using the included JSON schemas. JSON numbers are full precision; missing/nonfinite values are `null`, never manufactured zero. Raw model/optimizer/RNG data are binary and large prediction arrays are NPZ with checksums. Locally generated structured topology files use PyTorch pickle; **never load untrusted checkpoints**. Quantized native FX models are reconstructed from the verified source model using the same training-only calibration recipe, then restored from the quantized state dict; this reconstruction overhead is not part of forward latency. Only the package's own trusted artifacts are accepted.

See `docs/EXPERIMENT_PLAN.md` and `docs/VALIDATION_AND_LIMITATIONS.md`. Publication tables are generated views, not a finished typeset manuscript: inspect the full JSON provenance and adapt formatting/labels to the final LaTeX source. Missing values or failed jobs must not be published as successes. No MCU deployment or ONNX measurement is claimed.
