#!/usr/bin/env python3
"""Generate the GreenNet paper's tables from the run evidence.

Usage:
    python -I make_tables.py EVIDENCE_DIR SOURCE_DIR [--check]

EVIDENCE_DIR is the 'GreenNet Results Evidence' folder of this repository.
SOURCE_DIR is the folder of the paper's LaTeX source.

Writes
  * the bodies of Tables 3-5 into SOURCE_DIR/main.tex, between the lines
    '% BEGIN GENERATED <label>' and '% END GENERATED <label>';
  * the supplementary tables to SOURCE_DIR/gen/*.tex (tabular bodies that
    Supplementary_Material.tex inputs);
  * every derived number quoted in the text to derived_numbers.json next to
    this script.
With --check nothing is written; the script exits 1 if any output differs.

Emissions basis: every CO2e value is the logged CodeCarbon energy of the
run's training+validation (fit) events times CI_REF = 0.69613 kg/kWh,
CodeCarbon's intensity for Bangladesh, where the workstation is located.
CodeCarbon's own per-event estimates used an IP geolocation that placed part
of the run in Quebec (about 0.003 kg/kWh), so they are not used.
"""
import csv, json, math, os, re, sys, itertools, collections, statistics as st
from pathlib import Path

CI_REF = 0.69613
DS = ['MNIST', 'Fashion-MNIST', 'CIFAR-10']
SEEDS = [42, 123, 246, 456, 1024]
NAME = {'GreenNet': 'GreenNet', 'TinyML-ResNet8': 'TinyML ResNet-8', 'MobileNetV2': 'MobileNetV2',
        'MobileNetV3-Small': 'MobileNetV3-Small', 'EfficientNet-B0': 'EfficientNet-B0',
        'ShuffleNetV2': 'ShuffleNetV2'}
SIX = ['GreenNet', 'TinyML-ResNet8', 'MobileNetV2', 'MobileNetV3-Small', 'EfficientNet-B0', 'ShuffleNetV2']
THREE = ['GreenNet', 'TinyML-ResNet8', 'MobileNetV2']
PRE = ['MobileNetV2', 'MobileNetV3-Small', 'EfficientNet-B0', 'ShuffleNetV2']


def load(ev):
    P = Path(ev) / 'publication'
    rd = lambda n: list(csv.DictReader(open(P / n, encoding='utf-8-sig')))
    led = json.load(open(Path(ev) / 'overall_results.json', encoding='utf-8-sig'))['energy_events']
    fit = collections.defaultdict(lambda: [0.0, 0.0, 0])   # kWh, raw kg, events
    unresolved_fit = 0
    for e in led:
        if not e.get('fit_component'):
            continue
        if e.get('energy_kwh') is None:
            unresolved_fit += 1
            continue
        f = fit[e['experiment_id']]
        f[0] += e['energy_kwh']; f[1] += e['co2_kg']; f[2] += 1
    assert unresolved_fit == 0, 'a training (fit) event has no energy estimate'
    return P, rd, led, fit


def gscore(acc, kg, mb, ms, w=(1 / 3, 1 / 3, 1 / 3), gamma=1.0):
    return acc ** gamma / ((kg / 1e-3) ** w[0] * mb ** w[1] * ms ** w[2])


def tex_p(p):
    if p >= 0.001:
        return f'{p:.4g}'
    m, e = f'{p:.3e}'.split('e')
    return f'${float(m):.3g}\\times10^{{{int(e)}}}$'


def sgn(x, fmt):
    """Format a signed number with a typographic minus (and plus) sign."""
    s = format(x, fmt)
    if s[0] in '+-':
        return '$' + s[0] + '$' + s[1:]
    return s


def num(x, d):
    return f'{x:,.{d}f}' if abs(x) >= 1000 else f'{x:.{d}f}'


def main():
    ev, src = sys.argv[1], Path(sys.argv[2])
    check = '--check' in sys.argv
    P, rd, led, fit = load(ev)
    nkg = lambda job: fit[job][0] * CI_REF          # normalized fit CO2e, kg
    out = {}                                        # name -> text
    D = {}                                          # derived numbers

    # ------------------------------------------------------------ Tables 3-5
    main_rows = {}
    for n, ds in zip((3, 4, 5), DS):
        for r in rd(f'main_table_{n}_{ds}.csv'):
            main_rows[r['job_id']] = r
            # the ledger mapping must reproduce the pipeline's raw training CO2
            if r['kind'] in ('train', 'kd'):
                raw = fit[r['job_id']][1]
                assert abs(raw - float(r['training_co2_kg'])) <= 1e-12 + 1e-9 * raw, r['job_id']

    def ref(ds, m):
        return f'reference__{ds}__{m}__s42__train'

    def find(ds, m, kind):
        hits = [r for j, r in main_rows.items() if r['model'] == m and r['kind'] == kind and f'__{ds}__' in j]
        assert len(hits) == 1, (ds, m, kind, len(hits))
        return hits[0]

    spec = [('\\textbf{GreenNet}', 'GreenNet', 'train'), ('\\textbf{GreenNet + KD}', 'GreenNet', 'kd'),
            ('TinyML ResNet-8', 'TinyML-ResNet8', 'train'), ('MobileNetV2', 'MobileNetV2', 'train'),
            ('MobileNetV3-Small', 'MobileNetV3-Small', 'train'), ('EfficientNet-B0', 'EfficientNet-B0', 'train'),
            ('ShuffleNetV2', 'ShuffleNetV2', 'train'), None]
    for kind, lab in (('unstructured', 'Unstructured 30\\%'), ('structured', 'Structured 30\\%'),
                      ('dynamic', 'Dynamic INT8'), ('static', 'Static PTQ INT8')):
        spec += [(f'\\textbf{{GreenNet {lab}}}', 'GreenNet', kind), (f'MobileNetV2 {lab}', 'MobileNetV2', kind),
                 (f'TinyML ResNet-8 {lab}', 'TinyML-ResNet8', kind), None]
    spec = spec[:-1]
    label = {'MNIST': 'tab:mnist_results', 'Fashion-MNIST': 'tab:fashion_mnist_results',
             'CIFAR-10': 'tab:cifar10_results'}
    for ds in DS:
        cells = []
        for s in spec:
            if s is None:
                cells.append(None); continue
            name, m, kind = s
            r = find(ds, m, kind)
            q = kind in ('dynamic', 'static')
            job_cost = r['job_id'] if kind in ('train', 'kd') else ref(ds, m)
            kg = nkg(job_cost)
            acc, size, lat = float(r['accuracy']), float(r['size_mb']), float(r['latency_ms'])
            g = gscore(acc, kg, size, lat)
            prm = float(r['fp32_reference_parameters'] if q or not r['parameters'] else r['parameters'])
            gm = float(r['fp32_reference_gmacs'] if q or not r['gmacs'] else r['gmacs'])
            v = dict(name=name, acc=f'{acc:.4f}', prec=f'{float(r["precision"]):.4f}',
                     roc=f'{float(r["roc_auc"]):.5f}', prm=f'{int(round(prm)):,}', gm=f'{gm:.6f}',
                     size=f'{size:.6f}', lat=f'{lat:.4f}', sd=f'{float(r["latency_sd_ms"]):.4f}',
                     co2=f'{kg:.8f}', gs=f'{g:.4f}', f1=float(r['macro_f1']))
            cells.append(v)
            D[f'{ds}|{m}|{kind}'] = dict(acc=acc, kg=kg, size=size, lat=lat, gs=g, prm=prm, gm=gm,
                                         raw_kg=float(r['training_co2_kg']), raw_gs=float(r['green_score']),
                                         sd=float(r['latency_sd_ms']), f1=float(r['macro_f1']))
        best = {}
        for k, fn in (('acc', max), ('prm', min), ('gm', min), ('size', min), ('lat', min), ('co2', min), ('gs', max)):
            vals = [float(c[k].replace(',', '')) for c in cells if c]
            best[k] = fn(vals)
        lines = []
        for c in cells:
            if c is None:
                lines.append('\\addlinespace[2pt]'); continue
            f = []
            for k in ('acc', 'prec', 'roc', 'prm', 'gm', 'size', 'lat', 'sd', 'co2', 'gs'):
                s = c[k]
                if k in best and float(s.replace(',', '')) == best[k]:
                    s = f'\\textbf{{{s}}}'
                f.append(s)
            lines.append(f'{c["name"]} & ' + ' & '.join(f) + ' \\\\')
        out[f'main:{label[ds]}'] = '\n'.join(lines)

    # ------------------------------------------- Table 18 (host profiling subset)
    cfg18 = [('GreenNet FP32', 'GreenNet', 'train', True), ('GreenNet Dynamic INT8', 'GreenNet', 'dynamic', True),
             ('GreenNet Static PTQ', 'GreenNet', 'static', True),
             ('TinyML ResNet-8 FP32', 'TinyML-ResNet8', 'train', False),
             ('TinyML ResNet-8 Static PTQ', 'TinyML-ResNet8', 'static', False),
             ('MobileNetV2 FP32', 'MobileNetV2', 'train', False),
             ('MobileNetV2 Dynamic INT8', 'MobileNetV2', 'dynamic', False),
             ('MobileNetV2 Static PTQ', 'MobileNetV2', 'static', False)]
    dslab = {'MNIST': '\\textbf{MNIST}', 'Fashion-MNIST': '\\shortstack[l]{\\textbf{Fashion-}\\\\\\textbf{MNIST}}',
             'CIFAR-10': '\\textbf{CIFAR-10}'}
    lines = []
    for i, ds in enumerate(DS):
        if i:
            lines.append('\\hline')
        lines.append(f'\\multirow{{8}}{{*}}{{{dslab[ds]}}}')
        for name, m, kind, bold in cfg18:
            v = D[f'{ds}|{m}|{kind}']
            cells = [name, f'{100 * v["acc"]:.2f}', f'{v["size"]:.6f}', f'{v["lat"]:.3f} $\\pm$ {v["sd"]:.3f}',
                     'Yes' if v['size'] <= 1.0 else 'No']
            if bold:
                cells = [f'\\textbf{{{c}}}' for c in cells]
            lines.append('              & ' + ' & '.join(cells) + ' \\\\')
    out['main:tab:edge_deployment'] = '\n'.join(lines)

    # ratios and percentages quoted in the text
    for ds in DS:
        G, M, T = D[f'{ds}|GreenNet|train'], D[f'{ds}|MobileNetV2|train'], D[f'{ds}|TinyML-ResNet8|train']
        D[f'{ds}|emission_reduction_vs_MobileNetV2_pct'] = 100 * (1 - G['kg'] / M['kg'])
        D[f'{ds}|gs_ratio_vs_MobileNetV2'] = G['gs'] / M['gs']
        D[f'{ds}|latency_reduction_vs_MobileNetV2_pct'] = 100 * (1 - G['lat'] / M['lat'])
        D[f'{ds}|GreenNet_vs_TinyML_kg'] = (G['kg'] * 1e3, T['kg'] * 1e3)

    # ------------------------------------------------- subnormal diagnostics
    diag = json.load(open(P / 'latency_diagnostic_summary.json', encoding='utf-8'))
    ftz = {}
    for d in diag:
        ftz.setdefault((d['dataset'], d['model']), {})[(d['backend'], d['flush'])] = d['mean_ms']
    sub = {}
    for ds in DS:
        for m in ('MobileNetV2', 'EfficientNet-B0'):
            j = json.load(open(Path(ev) / 'jobs' / ref(ds, m) / 'latency_diagnostics.json', encoding='utf-8'))
            pc = j['bitwise_subnormal_counts']['parameters']
            sub[(ds, m)] = 100 * sum(v['count'] for v in pc.values()) / sum(v['elements'] for v in pc.values())
            dis = [c['prediction_disagreement'] for c in j['validation_comparisons']]
            assert all(x == 0 for x in dis), (ds, m, dis)
    rows = []
    for ds in DS:
        for m in ('MobileNetV2', 'EfficientNet-B0'):
            f = ftz[(ds, m)]
            rows.append(f'{ds} & {m} & {sub[(ds, m)]:.1f} & {D[f"{ds}|{m}|train"]["lat"]:.2f} & '
                        f'{f[(True, False)]:.2f} & {f[(True, True)]:.2f} & {f[(False, False)]:.2f} & '
                        f'{f[(False, True)]:.2f} \\\\')
            D[f'{ds}|{m}|subnormal_pct'] = sub[(ds, m)]
            D[f'{ds}|{m}|ftz_ms'] = f[(True, True)]
            D[f'{ds}|{m}|diag_unflushed_ms'] = f[(True, False)]
    out['supp:latency_diag'] = '\n'.join(rows)
    rows = []
    for m in SIX:
        a, b, c = (D[f'{ds}|{m}|train']['lat'] for ds in DS)
        rows.append(f'{NAME[m]} & {a:.2f} & {b:.2f} & {c:.2f} & {b / a:.2f} \\\\')
        D[f'{m}|fashion_over_mnist_latency'] = b / a
    out['supp:latency_signature'] = '\n'.join(rows)
    for ds in DS:
        G, M = D[f'{ds}|GreenNet|train'], D[f'{ds}|MobileNetV2|train']
        mf = ftz[(ds, 'MobileNetV2')][(True, True)]
        D[f'{ds}|ftz|latency_reduction_vs_MobileNetV2_pct'] = 100 * (1 - G['lat'] / mf)
        D[f'{ds}|ftz|gs_ratio_vs_MobileNetV2'] = G['gs'] / gscore(M['acc'], M['kg'], M['size'], mf)
        for k in ('unstructured', 'static'):
            D[f'{ds}|MobileNetV2|{k}|latency_cut_pct'] = 100 * (1 - D[f'{ds}|MobileNetV2|{k}']['lat'] / M['lat'])

    # --------------------------------------------- preference-grid sensitivity
    W = [(a / 10, b / 10, round(1 - a / 10 - b / 10, 10)) for a in range(11) for b in range(11 - a)]
    assert len(W) == 66

    def counts(gammas, ftz_mnv2=False):
        res = {}
        for ds in DS:
            X = {}
            for m in THREE:
                v = D[f'{ds}|{m}|train']
                lat = ftz[(ds, m)][(True, True)] if (ftz_mnv2 and m == 'MobileNetV2') else v['lat']
                X[m] = (v['acc'], v['kg'], v['size'], lat)
            c = collections.Counter()
            for g in gammas:
                for w in W:
                    sc = {m: gscore(A, E, S_, L, w, g) for m, (A, E, S_, L) in X.items()}
                    top = max(sc.values())
                    win = [m for m in sc if sc[m] == top]
                    assert len(win) == 1
                    c[win[0]] += 1
            res[ds] = c
        return res
    main_grid = counts([0.5, 1, 2, 3, 5]); ext_grid = counts([1, 2, 4, 8, 16])
    main_ftz = counts([0.5, 1, 2, 3, 5], True); ext_ftz = counts([1, 2, 4, 8, 16], True)
    for nm, res in (('main', main_grid), ('extended', ext_grid), ('main_ftz', main_ftz), ('extended_ftz', ext_ftz)):
        for ds in DS:
            D[f'sensitivity|{nm}|{ds}'] = [res[ds][m] for m in THREE]
    out['supp:wide_sensitivity'] = '\n'.join(
        f'{ds} & ' + ' & '.join(f'{ext_grid[ds][m]}/330' for m in THREE) + ' & '
        + ' & '.join(f'{ext_ftz[ds][m]}/330' for m in THREE) + ' \\\\' for ds in DS)

    # ------------------------------------------------- historical allocation
    alloc_rows, wins = [], {}
    for ds in DS:
        for m in SIX:
            v = D[f'{ds}|{m}|train']
            tot = [v['kg'] + (64 / N if m in PRE else 0) for N in (1e3, 1e4, 1e5, 1e6)]
            gs = [gscore(v['acc'], t, v['size'], v['lat']) for t in tot]
            alloc_rows.append(f'{ds if m == "GreenNet" else ""} & {NAME[m]} & {v["kg"] * 1e3:.3f} & '
                              + ' & '.join(f'{t * 1e3:.3f}' for t in tot) + ' & '
                              + ' & '.join(f'{x:.4f}' for x in gs) + ' \\\\')
        alloc_rows.append('\\midrule')
        c = collections.Counter()
        for assign in itertools.product((12, 64, 240), repeat=4):
            h = dict(zip(PRE, assign))
            for N in (1e3, 1e4, 1e5, 1e6):
                sc = {}
                for m in SIX:
                    v = D[f'{ds}|{m}|train']
                    sc[m] = gscore(v['acc'], v['kg'] + h.get(m, 0) / N, v['size'], v['lat'])
                c[max(sc, key=sc.get)] += 1
        assert sum(c.values()) == 324
        wins[ds] = c
        D[f'allocation_winners|{ds}'] = dict(c)
    out['supp:allocation'] = '\n'.join(alloc_rows[:-1])
    out['supp:allocation_winners'] = '\n'.join(
        f'{ds} & ' + ' & '.join(f'{wins[ds][m]}' for m in SIX) + ' \\\\' for ds in DS)

    # ------------------------------------------------------- paired tables
    seedsum = {(r['cohort'], r['dataset'], r['model']): r for r in rd('main_table_12_seed_summaries.csv')}

    def seedvals(s):
        return {int(k): float(v) for k, v in re.findall(r'(\d+):\s*([0-9.]+)', s)}

    def paired_rows(rows, cohort_accs=None, first=None):
        lines = []
        for r in rows:
            diffs = json.loads(r['differences_pp'])
            if cohort_accs is not None:
                a = cohort_accs[(r['dataset'], r['model'])]; b = cohort_accs[(r['dataset'], r['comparator'])]
                re_d = [100 * (a[s] - b[s]) for s in SEEDS]
                assert all(abs(x - y) < 1e-6 for x, y in zip(diffs, re_d)), r
            ci = json.loads(r['bootstrap_ci_pp'])
            head = first(r) if first else f'{r["dataset"]} & {NAME.get(r["comparator"], r["comparator"])}'
            lines.append(f'{head} & '
                         + ', '.join(sgn(d, '+.2f') for d in diffs) + f' & {sgn(float(r["mean_difference_pp"]), "+.3f")} & '
                         f'{float(r["sd_difference_pp"]):.3f} & [{sgn(ci[0], "+.3f")}, {sgn(ci[1], "+.3f")}] & '
                         f'{sgn(float(r["paired_t"]), ".2f")} & {tex_p(float(r["p_t"]))} & {sgn(float(r["d_z"]), ".2f")} & '
                         f'{float(r["p_signflip"]):.4f} & {tex_p(float(r["p_holm"]))} \\\\')
        return '\n'.join(lines)
    accs = {(k[1], k[2]): seedvals(v['seed_values']) for k, v in seedsum.items() if k[0] == 'reference'}
    out['supp:primary_paired'] = paired_rows(rd('supp_table_1_paired.csv'), accs)

    gray = rd('supp_tables_3_4_gray.csv')
    gacc = {(r['dataset'], r['model']): seedvals(r['seed_values']) for r in gray}
    out['supp:gray_paired'] = paired_rows(rd('supp_table_5_gray_paired.csv'), gacc)
    lines_a, lines_r = [], []
    for r in gray:
        ds, m = r['dataset'], r['model']
        sv = gacc[(ds, m)]; ci = json.loads(r['bootstrap_ci'])
        lines_a.append(f'{ds if m == "GreenNet" else ""} & {NAME[m]} & {100 * float(r["mean_accuracy"]):.3f} '
                       f'$\\pm$ {100 * float(r["sample_sd"]):.3f} & [{100 * ci[0]:.3f}, {100 * ci[1]:.3f}] & '
                       + ' & '.join(f'{100 * sv[s]:.2f}' for s in SEEDS) + ' \\\\')
        jobs = [f'gray_control__{ds}__{m}__s{s}__train' for s in SEEDS]
        miss = [j for j in jobs if j not in fit]
        assert not miss, miss
        kg = st.mean(nkg(j) for j in jobs)
        size, lat, acc = float(r['mean_size_mb']), float(r['mean_latency_ms']), float(r['mean_accuracy'])
        lines_r.append(f'{ds if m == "GreenNet" else ""} & {NAME[m]} & {int(r["parameters"]):,} & '
                       f'{float(r["gmacs"]):.6f} & {size:.6f} & {lat:.3f} & {kg * 1e3:.3f} & '
                       f'{gscore(acc, kg, size, lat):.4f} \\\\')
        D[f'gray|{ds}|{m}'] = dict(acc=100 * float(r['mean_accuracy']), kg_g=kg * 1e3, lat=lat)
    def sep(lines):   # a rule between the datasets (three models each)
        return '\n'.join(l if i % 3 or i == 0 else '\\midrule\n' + l for i, l in enumerate(lines))
    out['supp:gray_accuracy'] = sep(lines_a)
    out['supp:gray_resource'] = sep(lines_r)

    ctl = rd('main_table_14_controlled.csv')
    lines = []
    lab = {('capacity_control', 'GreenNet'): 'GreenNet', ('capacity_control', 'TinyML-ResNet8'): 'TinyML ResNet-8 (matched width)',
           ('init_control', 'scratch'): 'MobileNetV2, random init.', ('init_control', 'imagenet_v1'): 'MobileNetV2, ImageNet init.'}
    for r in ctl:
        sv = seedvals(r['seed_values']); ci = json.loads(r['bootstrap_ci'])
        coh, m = r['cohort'], r['model']
        if coh == 'capacity_control':
            jobs = [f'capacity_control__CIFAR-10__{m}__s{s}__train' for s in SEEDS]
        else:
            jobs = [j for j in fit if j.startswith('init_control__CIFAR-10__MobileNetV2') and
                    (('imagenet' in j) == (m == 'imagenet_v1'))]
            assert len(jobs) == 5, jobs
        kg = st.mean(nkg(j) for j in jobs)
        lines.append(f'{lab[(coh, m)]} & {100 * float(r["mean_accuracy"]):.3f} $\\pm$ {100 * float(r["sample_sd"]):.3f} & '
                     f'[{100 * ci[0]:.3f}, {100 * ci[1]:.3f}] & ' + ' & '.join(f'{100 * sv[s]:.2f}' for s in SEEDS)
                     + f' & {kg * 1e3:.3f} \\\\')
        D[f'control|{coh}|{m}'] = dict(acc=100 * float(r['mean_accuracy']), kg_g=kg * 1e3,
                                       lat=float(r['mean_latency_ms']), size=float(r['mean_size_mb']))
    out['supp:cifar_controls'] = '\n'.join(lines)
    ctl_first = {('capacity_control', 'GreenNet', 'TinyML-ResNet8'): 'Capacity & GreenNet $-$ TinyML ResNet-8 (matched width)',
                 ('init_control', 'imagenet_v1', 'scratch'): 'Initialization & MobileNetV2: ImageNet $-$ random init.'}
    out['supp:cifar_controls_paired'] = paired_rows(rd('main_table_14_controlled_pairs.csv'),
                                                    first=lambda r: ctl_first[(r['cohort'], r['model'], r['comparator'])])
    # the seed-42 capacity-control GreenNet run repeats the reference run
    D['seed42_GreenNet_CIFAR_kWh'] = (fit[ref('CIFAR-10', 'GreenNet')][0], fit['capacity_control__CIFAR-10__GreenNet__s42__train'][0])
    D['seed42_energy_ratio'] = D['seed42_GreenNet_CIFAR_kWh'][0] / D['seed42_GreenNet_CIFAR_kWh'][1]
    for ds in DS:
        g = [nkg(f'reference__{ds}__GreenNet__s{s}__train') for s in SEEDS]
        mb = [nkg(f'reference__{ds}__MobileNetV2__s{s}__train') for s in SEEDS]
        D[f'{ds}|five_seed_reduction_pct'] = 100 * (1 - st.mean(g) / st.mean(mb))
    # five-seed resource means of the primary cohort (normalized fit CO2e)
    lines = []
    for ds in DS:
        mkg = {m: st.mean(nkg(f'reference__{ds}__{m}__s{s}__train') for s in SEEDS) for m in THREE}
        for m in THREE:
            r = seedsum[('reference', ds, m)]
            sv = seedvals(r['seed_values'])
            assert abs(st.mean(sv.values()) - float(r['mean_accuracy'])) < 1e-9, (ds, m)
            # the pipeline's raw mean must equal the ledger's raw fit CO2 mean
            raw = st.mean(fit[f'reference__{ds}__{m}__s{s}__train'][1] for s in SEEDS)
            assert abs(raw - float(r['mean_training_co2_kg'])) <= 1e-12 + 1e-9 * raw, (ds, m)
            acc, size, lat = float(r['mean_accuracy']), float(r['mean_size_mb']), float(r['mean_latency_ms'])
            red = '' if m == 'MobileNetV2' else f'{100 * (1 - mkg[m] / mkg["MobileNetV2"]):.1f}'
            lines.append(f'{ds if m == "GreenNet" else ""} & {NAME[m]} & {100 * acc:.3f} & {size:.6f} & {lat:.3f} & '
                         f'{mkg[m] * 1e3:.3f} & {red} & {gscore(acc, mkg[m], size, lat):.4f} \\\\')
            D[f'primary5|{ds}|{m}'] = dict(acc=100 * acc, kg_g=mkg[m] * 1e3, lat=lat, size=size,
                                           gs=gscore(acc, mkg[m], size, lat))
        lines.append('\\midrule')
    out['supp:primary_resource'] = '\n'.join(lines[:-1])

    # ------------------------------------------------------------ McNemar
    kindname = {'train': '', 'kd': ' + KD', 'unstructured': ' unstructured 30\\%', 'structured': ' structured 30\\%',
                'dynamic': ' dynamic INT8', 'static': ' static PTQ INT8'}
    sig = 0
    for ds in DS:
        lines = []
        for r in rd(f'supp_table_{ {"MNIST": 6, "Fashion-MNIST": 7, "CIFAR-10": 8}[ds] }_mcnemar_{ds}.csv'):
            ph = float(r['p_holm']); sig += ph < 0.05
            lines.append(f'{NAME[r["comparator"]]}{kindname[r["kind"]]} & {r["b"]} & {r["c"]} & '
                         f'{float(r["chi2_cc"]):.2f} & {tex_p(float(r["p_exact"]))} & {tex_p(ph)} \\\\')
        out[f'supp:mcnemar_{ds}'] = '\n'.join(lines)
    D['mcnemar_significant'] = sig

    # ------------------------------------------------------------ pruning
    un = rd('main_table_7_unstructured.csv')
    lines = []
    for ds in DS:
        for m in SIX:
            rr = sorted((r for r in un if r['dataset'] == ds and r['model'] == m), key=lambda r: float(r['ratio']))
            assert len(rr) == 5
            by = {round(float(r['ratio']), 1): r for r in rr}
            lines.append(f'{ds if m == "GreenNet" else ""} & {NAME[m]} & '
                         f'{100 * float(by[0.3]["eligible_sparsity"]):.2f} & {100 * float(by[0.5]["eligible_sparsity"]):.2f} & '
                         f'{100 * float(by[0.3]["all_parameter_sparsity"]):.2f} & {100 * float(by[0.5]["all_parameter_sparsity"]):.2f} & '
                         f'{max(int(float(r["regrowth"])) for r in rr)} & '
                         + ', '.join(str(int(float(r['best_epoch']))) for r in rr) + ' & '
                         + ', '.join(str(int(float(r['prediction_disagreement']))) for r in rr) + ' \\\\')
        lines.append('\\midrule')
    out['supp:mask_sparsity'] = '\n'.join(lines[:-1])

    rec = rd('main_table_15_recovery_co2.csv')
    lines = []
    for ds in DS:
        for m in SIX:
            cells = []
            for k in ('unstructured', 'structured'):
                hit = [r for r in rec if r['dataset'] == ds and r['model'] == m and r['kind'] == k]
                if not hit or hit[0]['status'] != 'COMPLETED':
                    cells.append('failed'); continue
                kg = nkg(hit[0]['job_id']); cells.append(f'{kg * 1e3:.4f}')
                D[f'recovery|{ds}|{m}|{k}'] = kg * 1e3
            lines.append(f'{ds if m == "GreenNet" else ""} & {NAME[m]} & ' + ' & '.join(cells) + ' \\\\')
        lines.append('\\midrule')
    out['supp:recovery'] = '\n'.join(lines[:-1])

    # ------------------------------------------------------------ memory
    mem = rd('supp_table_15_host_memory.csv')
    cfg = {'train': 'FP32', 'dynamic': 'dynamic INT8', 'static': 'static PTQ INT8'}
    lines = []
    for ds in DS:
        for m in THREE:
            for k in ('train', 'dynamic', 'static'):
                hit = [r for r in mem if r['dataset'] == ds and r['model'] == m and r['kind'] == k]
                if not hit:
                    continue
                r = hit[0]
                mb = lambda key: int(r[key]) / 1e6
                lines.append(f'{ds} & {NAME[m]} {cfg[k]} & {mb("baseline_rss_bytes"):.1f} & '
                             f'{mb("inference_sampled_peak_rss_bytes"):.1f} & {mb("baseline_to_peak_increase_bytes"):.1f} & '
                             f'{mb("inference_rss_increase_bytes"):.1f} & {float(r["largest_leaf_output_kib"]):.0f} \\\\')
                D[f'memory|{ds}|{m}|{k}'] = (mb('baseline_to_peak_increase_bytes'), float(r['largest_leaf_output_kib']))
        lines.append('\\midrule')
    out['supp:host_memory'] = '\n'.join(lines[:-1])

    # ------------------------------------------------------------ macro-F1
    lines = []
    for s in spec:
        if s is None:
            lines.append('\\addlinespace[2pt]'); continue
        name, m, kind = s
        lines.append(f'{name} & ' + ' & '.join(f'{D[f"{ds}|{m}|{kind}"]["f1"]:.4f}' for ds in DS) + ' \\\\')
    out['supp:macro_f1'] = '\n'.join(lines)

    # ------------------------------------------------------------ write
    gen = src / 'gen'
    changed = []
    mt = (src / 'main.tex').read_text(encoding='utf-8')
    for key, body in out.items():
        if key.startswith('main:'):
            lab = key[5:]
            pat = re.compile(r'(% BEGIN GENERATED ' + re.escape(lab) + r'\n)(.*?)(% END GENERATED ' + re.escape(lab) + r')', re.S)
            mm = pat.search(mt)
            assert mm, f'markers for {lab} missing in main.tex'
            if mm.group(2) != body + '\n':
                changed.append(f'main.tex:{lab}')
                mt = mt[:mm.start(2)] + body + '\n' + mt[mm.end(2):]
        else:
            f = gen / (key[5:] + '.tex')
            txt = '% generated by tools/make_tables.py from the run evidence; do not edit\n' + body + '\n'
            if not f.exists() or f.read_text(encoding='utf-8') != txt:
                changed.append(str(f.name))
                if not check:
                    gen.mkdir(exist_ok=True); f.write_text(txt, encoding='utf-8')
    if changed and not check:
        (src / 'main.tex').write_text(mt, encoding='utf-8')
    dn = Path(__file__).with_name('derived_numbers.json')
    js = json.dumps({k: v for k, v in sorted(D.items())}, indent=1, default=str)
    if not check:
        dn.write_text(js, encoding='utf-8')
    print('changed:' if changed else 'up to date', ', '.join(changed))
    if check and changed:
        sys.exit(1)


if __name__ == '__main__':
    main()
