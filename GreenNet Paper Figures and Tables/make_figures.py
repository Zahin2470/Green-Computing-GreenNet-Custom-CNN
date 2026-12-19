"""Draw the paper's data figures from the run's result files.

Usage:
    python -I make_figures.py EVIDENCE_DIR DATA_DIR OUT_DIR

EVIDENCE_DIR  the run evidence ("GreenNet Results Evidence" in the code repository):
              jobs/<job>/test_predictions.npz, jobs/<job>/training_history.json,
              jobs/<job>/experiment_config.json, publication/gradcam_<dataset>.json
DATA_DIR      torchvision dataset root; MNIST and Fashion-MNIST are downloaded there if
              absent, CIFAR-10 is read from DATA_DIR/cifar-10-batches-py
OUT_DIR       where fig_confusion.pdf, fig_training_curves.pdf, fig_gradcam.pdf and fig_pareto.pdf
              are written (fig_pareto uses make_tables.py's loader, so its points equal Tables 3-5)

Every plotted value is read from the result files; nothing is typed in. The script checks that
the titles' accuracies equal the saved test predictions, that the distilled students are the
evidence's selected seed-42 jobs, and that each Grad-CAM sample's dataset label equals the
label stored with its heat map. Existing outputs are moved aside, never overwritten.
"""
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

DATASETS = ['MNIST', 'Fashion-MNIST', 'CIFAR-10']
CLASSES = {
    'MNIST': [str(i) for i in range(10)],
    'Fashion-MNIST': ['T-shirt', 'Trouser', 'Pullover', 'Dress', 'Coat', 'Sandal', 'Shirt',
                      'Sneaker', 'Bag', 'Ankle boot'],
    'CIFAR-10': ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse',
                 'ship', 'truck'],
}
TEXT_WIDTH_IN = 522.0 / 72.27          # elsarticle 5p \textwidth (measured: 522.0pt)
DARK, MID, BG = '#0b3d2e', '#2e9e6b', '#f1f8f4'   # greens of the paper's training-curve figure

plt.rcParams.update({
    'font.family': 'DejaVu Sans', 'font.size': 7.5, 'axes.titlesize': 8, 'axes.labelsize': 7.5,
    'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
    'pdf.fonttype': 42, 'ps.fonttype': 42, 'axes.spines.top': False, 'axes.spines.right': False,
})


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(fig, out, name, used):
    path = Path(out) / name
    if path.exists():
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')
        os.replace(path, path.with_name(f'{path.stem}.superseded_{stamp}{path.suffix}'))
    tmp = path.with_name(path.stem + '.tmp.pdf')
    fig.savefig(tmp, bbox_inches='tight', pad_inches=0.02,
                metadata={'Creator': 'make_figures.py', 'Producer': None, 'CreationDate': None})
    plt.close(fig)
    os.replace(tmp, path)
    print('wrote', path, '| inputs:', len(used))
    return {'file': name, 'sha256': sha(path), 'inputs': used}


def job(ev, name):
    d = Path(ev) / 'jobs' / name
    assert d.is_dir(), d
    return d


def predictions(d):
    z = np.load(d / 'test_predictions.npz', allow_pickle=False)
    return z['labels'].astype(int), z['predictions'].astype(int)


def selected_kd(ev, ds):
    """The seed-42 distillation job that was carried to the test set (the only one with test predictions)."""
    cands = [p for p in (Path(ev) / 'jobs').glob(f'kd_grid__{ds}__GreenNet__s42__kd__*')
             if (p / 'test_predictions.npz').exists()]
    assert len(cands) == 1, (ds, [c.name for c in cands])
    return cands[0]


def fig_confusion(ev, out):
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH_IN, TEXT_WIDTH_IN * 0.74))
    used = []
    for c, ds in enumerate(DATASETS):
        rows = [('GreenNet', job(ev, f'reference__{ds}__GreenNet__s42__train')),
                ('GreenNet + KD', selected_kd(ev, ds))]
        for r, (label, d) in enumerate(rows):
            y, p = predictions(d)
            cm = np.zeros((10, 10))
            np.add.at(cm, (y, p), 1)
            cmn = cm / cm.sum(axis=1, keepdims=True)
            acc = float((y == p).mean())
            ax = axes[r, c]
            ax.imshow(cmn, cmap='Greens', vmin=0, vmax=1)
            for i in range(10):
                for j in range(10):
                    ax.text(j, i, f'{cmn[i, j]:.2f}', ha='center', va='center', fontsize=4.6,
                            color='white' if cmn[i, j] > 0.5 else '#1a1a1a')
            ax.set_xticks(range(10))
            ax.set_yticks(range(10))
            ax.set_xticklabels(CLASSES[ds], rotation=45 if ds != 'MNIST' else 0,
                               ha='right' if ds != 'MNIST' else 'center', fontsize=6)
            ax.set_yticklabels(CLASSES[ds], fontsize=6)
            ax.set_xticks(np.arange(-.5, 10), minor=True)
            ax.set_yticks(np.arange(-.5, 10), minor=True)
            ax.grid(which='minor', color='white', linewidth=0.6)
            ax.tick_params(which='both', length=0)
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(f'{ds} - {label}\nAccuracy: {acc:.4f}', fontweight='bold', fontsize=7.5)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('True')
            used.append({'job': d.name, 'file': 'test_predictions.npz',
                         'sha256': sha(d / 'test_predictions.npz'), 'accuracy': acc})
    fig.tight_layout(h_pad=1.2, w_pad=0.8)
    return save(fig, out, 'fig_confusion.pdf', used)


def fig_training(ev, out):
    fig, axes = plt.subplots(2, 3, figsize=(TEXT_WIDTH_IN, TEXT_WIDTH_IN * 0.5))
    used = []
    for c, ds in enumerate(DATASETS):
        d = job(ev, f'reference__{ds}__GreenNet__s42__train')
        h = json.loads((d / 'training_history.json').read_text(encoding='utf-8'))
        ep = [e['epoch'] for e in h]
        tl = [e['training']['loss'] for e in h]
        vl = [e['validation']['loss'] for e in h]
        va = [100 * e['validation']['accuracy'] for e in h]
        top, bot = axes[0, c], axes[1, c]
        top.plot(ep, tl, color=DARK, marker='o', ms=2, lw=1.2, label='Training')
        top.plot(ep, vl, color=MID, marker='o', ms=2, lw=1.2, label='Validation')
        bot.plot(ep, va, color=MID, marker='o', ms=2, lw=1.2, label='Validation')
        top.set_title(f'{ds} - Loss', fontweight='bold')
        bot.set_title(f'{ds} - Accuracy', fontweight='bold')
        top.set_ylabel('Cross-entropy loss')
        bot.set_ylabel('Validation accuracy (%)')
        for ax in (top, bot):
            ax.set_facecolor(BG)
            ax.grid(True, ls='--', lw=0.4, color='#b7cfc1')
            ax.set_xlabel('Epoch')
            ax.set_xlim(1, ep[-1])
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True, nbins=6))
            ax.legend(frameon=True, framealpha=0.9, edgecolor='#cccccc', loc='best')
        used.append({'job': d.name, 'file': 'training_history.json',
                     'sha256': sha(d / 'training_history.json'), 'epochs': len(h)})
    fig.tight_layout(h_pad=1.0, w_pad=1.0)
    return save(fig, out, 'fig_training_curves.pdf', used)


def dataset(ds, root):
    from torchvision import datasets as tvd
    if ds == 'MNIST':
        return tvd.MNIST(root, train=True, download=True)
    if ds == 'Fashion-MNIST':
        return tvd.FashionMNIST(root, train=True, download=True)
    return tvd.CIFAR10(root, train=True, download=False)


def fig_gradcam(ev, data_root, out):
    # 11 grid columns: three per dataset plus two narrow spacers that separate the datasets
    fig, grid = plt.subplots(2, 11, figsize=(TEXT_WIDTH_IN, TEXT_WIDTH_IN * 0.30),
                             gridspec_kw={'width_ratios': [1, 1, 1, 0.22, 1, 1, 1, 0.22, 1, 1, 1]})
    for c in (3, 7):
        grid[0, c].axis('off')
        grid[1, c].axis('off')
    axes = grid[:, [0, 1, 2, 4, 5, 6, 8, 9, 10]]
    used = []
    for b, ds in enumerate(DATASETS):
        gpath = Path(ev) / 'publication' / f'gradcam_{ds}.json'
        g = json.loads(gpath.read_text(encoding='utf-8'))
        assert g['job_id'] == f'reference__{ds}__GreenNet__s42__train', g['job_id']
        data = dataset(ds, data_root)
        assert len(g['samples']) == 3, len(g['samples'])
        for k, s in enumerate(g['samples']):
            img, lab = data[int(s['sample_id'])]
            assert int(lab) == int(s['true_label']), (ds, s['sample_id'], lab, s['true_label'])
            img = np.asarray(img, dtype=float) / 255.0
            heat = np.asarray(s['heatmap'], dtype=float)
            assert heat.shape == img.shape[:2], (heat.shape, img.shape)
            col = 3 * b + k
            gray = img.ndim == 2
            top, bot = axes[0, col], axes[1, col]
            top.imshow(img, cmap='gray' if gray else None, vmin=0, vmax=1)
            bot.imshow(img, cmap='gray' if gray else None, vmin=0, vmax=1)
            bot.imshow(heat, cmap='jet', alpha=0.45, vmin=0, vmax=1)
            names = CLASSES[ds]
            t, pr = names[int(s['true_label'])], names[int(s['predicted_label'])]
            top.set_title(f'True: {t}\nPred: {pr}', fontsize=6.5,
                          color='#b00020' if t != pr else 'black')
            for ax in (top, bot):
                ax.set_xticks([])
                ax.set_yticks([])
                for sp in ax.spines.values():
                    sp.set_visible(False)
        axes[0, 3 * b + 1].annotate(ds, xy=(0.5, 1.62), xycoords='axes fraction', ha='center',
                                    fontsize=8, fontweight='bold')
        used.append({'file': gpath.name, 'sha256': sha(gpath), 'layer': g['layer'],
                     'sample_rule': g['sample_rule'],
                     'samples': [{'sample_id': s['sample_id'], 'true': s['true_label'],
                                  'pred': s['predicted_label']} for s in g['samples']]})
    axes[0, 0].set_ylabel('Input', fontsize=7)
    axes[1, 0].set_ylabel('Grad-CAM', fontsize=7)
    fig.subplots_adjust(left=0.03, right=0.92, top=0.80, bottom=0.02, wspace=0.12, hspace=0.06)
    cax = fig.add_axes([0.935, 0.06, 0.012, 0.36])
    # the scale shows the full colour map; the overlays blend it with the image at opacity 0.45
    sm = matplotlib.cm.ScalarMappable(norm=matplotlib.colors.Normalize(0, 1), cmap='jet')
    cb = fig.colorbar(sm, cax=cax)
    cb.set_ticks([0, 0.5, 1])
    cb.ax.tick_params(labelsize=6)
    return save(fig, out, 'fig_gradcam.pdf', used)


# colours and markers of the paper's Pareto figure
PARETO_STYLE = [  # (model in the result files, legend label, kind, colour, marker)
    ('GreenNet', 'GreenNet', 'train', '#167349', 'o'),
    ('TinyML-ResNet8', 'TinyML ResNet-8', 'train', '#527ca4', 'o'),
    ('MobileNetV2', 'MobileNetV2', 'train', '#d28b27', 'o'),
    ('MobileNetV3-Small', 'MobileNetV3-Small', 'train', '#8e72b1', 'o'),
    ('EfficientNet-B0', 'EfficientNet-B0', 'train', '#c65b63', 'o'),
    ('ShuffleNetV2', 'ShuffleNetV2', 'train', '#6e6e6e', 'o'),
    ('GreenNet', 'GreenNet + KD', 'kd', '#167349', 'D'),
]


def fig_pareto(ev, out):
    """Seed-42 test accuracy against normalized fit CO2e, computed exactly as for Tables 3-5."""
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import make_tables as mt          # the tables' own loader: same ledger, same CI_REF
    P, rd, led, fit = mt.load(ev)
    fig, axes = plt.subplots(1, 3, figsize=(TEXT_WIDTH_IN, TEXT_WIDTH_IN * 0.33))
    used = []
    for n, (ax, ds) in enumerate(zip(axes, DATASETS), start=3):
        rows = list(rd(f'main_table_{n}_{ds}.csv'))
        pts = []
        for model, label, kind, colour, marker in PARETO_STYLE:
            hit = [r for r in rows if r['model'] == model and r['kind'] == kind]
            assert len(hit) == 1, (ds, model, kind, len(hit))
            r = hit[0]
            raw = fit[r['job_id']][1]
            assert abs(raw - float(r['training_co2_kg'])) <= 1e-12 + 1e-9 * raw, r['job_id']
            x = fit[r['job_id']][0] * mt.CI_REF * 1000.0      # normalized fit CO2e, g
            y = 100.0 * float(r['accuracy'])
            pts.append((x, y))
            ax.scatter([x], [y], s=26 if marker == 'o' else 30, marker=marker, color=colour,
                       zorder=3, label=label, linewidths=0)
            used.append({'dataset': ds, 'job': r['job_id'], 'accuracy_pct': y, 'co2_g': x})
        # nondominated points of this two-objective set (lower CO2e, higher accuracy)
        front, best = [], -1.0
        for x, y in sorted(pts):
            if y > best:
                front.append((x, y))
                best = y
        ax.plot(*zip(*front), ls='--', lw=0.9, color='gray', zorder=2)
        ax.set_xscale('log')
        # plain-number labels on the log axis (avoids overlapping 3x10^1-style minor labels)
        ax.xaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, subs=(1, 2, 3, 4, 6)))
        ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f'{v:g}'))
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.set_title(ds, fontsize=8)
        ax.set_xlabel('Normalized fit CO$_2$e (g)')
        ax.grid(True, alpha=0.2)
        for s in ax.spines.values():
            s.set_visible(True)
    axes[0].set_ylabel('Test accuracy (%)')
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc='lower center', ncol=4, frameon=True, fontsize=7,
               bbox_to_anchor=(0.5, -0.02), columnspacing=1.6, handletextpad=0.4)
    fig.tight_layout(rect=(0, 0.17, 1, 1), w_pad=1.2)
    return save(fig, out, 'fig_pareto.pdf', used)


def main():
    ev, data_root, out = sys.argv[1], sys.argv[2], sys.argv[3]
    Path(out).mkdir(parents=True, exist_ok=True)
    rec = {'script': 'make_figures.py', 'script_sha256': sha(__file__),
           'run_utc': datetime.now(timezone.utc).isoformat(),
           'matplotlib': matplotlib.__version__, 'numpy': np.__version__, 'figures': []}
    for ds in DATASETS:
        k = selected_kd(ev, ds)
        cfg = json.loads((k / 'experiment_config.json').read_text(encoding='utf-8'))
        print('selected KD', ds, k.name)
        rec.setdefault('kd_jobs', {})[ds] = {'job': k.name, 'config_keys': sorted(cfg)[:12]}
    rec['figures'].append(fig_confusion(ev, out))
    rec['figures'].append(fig_training(ev, out))
    rec['figures'].append(fig_gradcam(ev, data_root, out))
    rec['figures'].append(fig_pareto(ev, out))
    p = Path(out) / 'figures_provenance.json'
    tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(rec, indent=1), encoding='utf-8')
    os.replace(tmp, p)
    for f in rec['figures'][0]['inputs']:
        print(f"  {f['job']}: accuracy {f['accuracy']:.4f}")


if __name__ == '__main__':
    main()
