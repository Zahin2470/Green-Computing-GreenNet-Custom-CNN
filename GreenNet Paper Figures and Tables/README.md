# GreenNet paper figures and tables

These scripts draw the paper's data figures and generate its result tables from the run evidence in
[`../GreenNet Results Evidence/`](../GreenNet%20Results%20Evidence). Every plotted or tabulated value is
read from the result files; no value is typed in by hand.

| File | What it produces |
|---|---|
| `make_figures.py` | `figures/fig_training_curves.pdf` (training and validation curves of GreenNet), `figures/fig_confusion.pdf` (row-normalized confusion matrices of GreenNet and GreenNet + KD), `figures/fig_pareto.pdf` (seed-42 test accuracy versus normalized fit CO₂e) and `figures/fig_gradcam.pdf` (Grad-CAM maps of GreenNet), plus `figures/figures_provenance.json` |
| `make_tables.py` | the bodies of the paper's Tables 3–5 and of the supplementary tables (written into the paper's LaTeX source), and `derived_numbers.json`, the derived numbers quoted in the text |

## Requirements

Python 3 with `numpy`, `matplotlib` and `torchvision` (torchvision is used only to load the
dataset images shown in the Grad-CAM figure). The figures in `figures/` were made with
matplotlib 3.10.5 and numpy 2.2.6.

## Usage

Run from this folder:

```bash
python -I make_figures.py "../GreenNet Results Evidence" DATA_DIR OUT_DIR
python -I make_tables.py  "../GreenNet Results Evidence" SOURCE_DIR [--check]
```

- `DATA_DIR` is a torchvision dataset root. MNIST and Fashion-MNIST are downloaded there if absent;
  CIFAR-10 is read from `DATA_DIR/cifar-10-batches-py` (download it once with
  `torchvision.datasets.CIFAR10(DATA_DIR, download=True)`).
- `OUT_DIR` receives the four figures and `figures_provenance.json`. An existing output is moved
  aside as `*.superseded_<UTC time>.pdf`, never overwritten.
- `SOURCE_DIR` is the folder of the paper's LaTeX source; `make_tables.py` replaces the text between
  its `% BEGIN GENERATED` and `% END GENERATED` markers. With `--check` it writes nothing and exits
  with status 1 if any generated table differs from the source.

## Checks built into the scripts

- The accuracies in the confusion-matrix titles are recomputed from the saved test predictions
  (`jobs/<job>/test_predictions.npz`).
- The distilled students are the evidence's selected seed-42 jobs (the only distillation jobs with
  test predictions): T = 2, α₀ = 0.4 (MNIST); T = 4, α₀ = 0.2 (Fashion-MNIST); T = 2, α₀ = 0.9 (CIFAR-10).
- Each Grad-CAM sample's dataset label must equal the label stored with its heat map
  (`publication/gradcam_<dataset>.json`).
- The Pareto figure uses `make_tables.py`'s loader, so its points are the values of Tables 3–5.
- `figures_provenance.json` records the script's SHA-256, the library versions and the SHA-256 of
  every input file.

## Emissions basis

Every CO₂e value is the logged CodeCarbon energy of a run's training and validation events multiplied
by 0.69613 kg CO₂e/kWh, CodeCarbon's carbon intensity for Bangladesh, where the workstation is located.
CodeCarbon's own per-event estimates used an IP geolocation that placed part of the run in Quebec
(about 0.003 kg/kWh), so they are not used.
