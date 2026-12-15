"""Expand the former two-arm supplementary figure for main-text Figure 8.

Use completed, saved runs only. Reproduce the existing six-test robust-count
family and validate all 200 search histories using the original figure audit.
"""
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import csv, hashlib, itertools
from pathlib import Path
from paired import exact_pratt_p, holm
from perturbations import check_four_arms
DEFAULT_OUT = Path(__file__).resolve().parent/'logic_four_arm_50seed'
DEFAULT_CAMPAIGN = DEFAULT_OUT
ARMS = ('none', 'llm-to-rl', 'rl-to-llm', 'full')
SEEDS = tuple(range(1001, 1051))
LABELS = dict(zip(ARMS, ('Independent', 'Insertion only', 'Return only', 'Full duplex')))
COLORS = dict(zip(ARMS, ('#737980', '#D58B28', '#167CAB', '#943C87')))
SOURCE_HASHES = {}


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path, csv_rows=False):
    path = Path(path)
    raw = path.read_bytes()
    SOURCE_HASHES[str(path)] = hashlib.sha256(raw).hexdigest()
    return list(csv.DictReader(raw.decode().splitlines())) if csv_rows else json.loads(raw)


def write_csv(path, rows):
    with path.open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def style():
    # Same palette, typography and grid treatment as proposed_results_figures.py.
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10,
        'axes.spines.top': False, 'axes.spines.right': False,
        'axes.labelsize': 10, 'axes.titlesize': 11,
        'xtick.labelsize': 9, 'ytick.labelsize': 9,
        'pdf.fonttype': 42, 'svg.fonttype': 'none'})


def axes_style(ax, title, grid='y'):
    ax.set_title(title, loc='left', pad=10)
    ax.grid(axis=grid, color='#DDE2E6', lw=.55)
    ax.set_axisbelow(True)


def save(fig, output, name):
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(output / f'{name}.{ext}', dpi=220, facecolor='white')
    plt.close(fig)


def scientific(value):
    mantissa, exponent = f'{value:.2e}'.split('e')
    return rf'{mantissa}\times10^{{{int(exponent)}}}'


def validated_counts(campaign):
    analysis = campaign / 'analysis'
    status = read(analysis / 'completed.json')
    assert status['phase'] == 'complete'
    assert status['completed_network_draws'] == status['expected_network_draws']
    rows = [r for r in read(analysis / 'tables/run_counts.csv', True)
            if r['pooled'].lower() == 'true' and int(r['draws']) == 320]
    assert len(rows) == 200
    by = {(r['arm'], int(r['seed'])): r for r in rows}
    assert set(by) == set(itertools.product(ARMS, SEEDS))
    check_four_arms(campaign, by)
    counts = {a: np.array([int(by[a, s]['robust_originals']) for s in SEEDS]) for a in ARMS}
    for r in rows:
        assert 0 <= int(r['robust_originals']) <= int(r['valid_originals'])
    inference = read(analysis / 'final_inference.json')
    assert len(inference['comparisons']) == 6
    assert {(r['a'], r['b']) for r in inference['comparisons']} == set(itertools.combinations(ARMS, 2))
    bootstrap = np.random.default_rng(2026110200).integers(0, 50, (20000, 50))
    raw = []
    contrasts = []
    for test in inference['comparisons']:
        delta = counts[test['a']] - counts[test['b']]
        p = exact_pratt_p(delta)
        np.testing.assert_allclose(p, test['p'], rtol=1e-12, atol=1e-18)
        np.testing.assert_allclose(delta.mean(), test['mean_difference'], rtol=0, atol=1e-12)
        ci = np.quantile(delta[bootstrap].mean(axis=1), [.025, .975])
        np.testing.assert_allclose(ci, test['mean_difference_ci95'], rtol=0, atol=1e-12)
        raw.append(p)
        # Orient contrasts as the later arm minus the earlier arm for readability.
        contrasts.append(dict(a=test['b'], b=test['a'], mean_difference=-float(delta.mean()),
            ci95_low=-float(ci[1]), ci95_high=-float(ci[0]), p=p,
            p_holm6=test['p_holm6'], wins=int((delta < 0).sum()), ties=int((delta == 0).sum()),
            losses=int((delta > 0).sum())))
    np.testing.assert_allclose(holm(raw), [t['p_holm6'] for t in inference['comparisons']],
                               rtol=1e-12, atol=1e-18)
    summaries = {}
    for arm, values in counts.items():
        summaries[arm] = dict(n=50, mean_robust=float(values.mean()),
            median_robust=float(np.median(values)),
            mean_ci95=np.quantile(values[bootstrap].mean(axis=1), [.025, .975]).tolist())
    return counts, contrasts, summaries, status


def robust_panel(ax, counts, summaries):
    jitter = np.random.default_rng(20261104).uniform(-.18, .18, len(SEEDS))
    for x, arm in enumerate(ARMS):
        values = counts[arm]
        mean = summaries[arm]['mean_robust']
        lo, hi = summaries[arm]['mean_ci95']
        ax.bar(x, mean, width=.65, color=COLORS[arm], alpha=.24, zorder=1)
        ax.scatter(x+jitter, values, s=16, color=COLORS[arm], alpha=.62,
                   linewidths=0, zorder=3)
        ax.errorbar(x, mean, yerr=[[mean-lo], [hi-mean]], fmt='_', ms=15,
                    color='#20262C', capsize=4, lw=1.4, zorder=4)
        ax.text(x+.24, mean+.65, f'{mean:.2f}', ha='left', va='bottom',
                fontsize=10, weight='bold', color='#20262C', zorder=5)
    ax.set(xticks=range(4),
           xticklabels=['Independent', 'Insertion\nonly', 'Return\nonly', 'Full duplex'],
           xlim=(-.48, 3.65), ylim=(0, 32), yticks=range(0, 31, 5),
           ylabel='Robust topologies per run')
    axes_style(ax, 'A  Robust structural alternatives')


def paired_panel(ax, contrasts):
    for y, control in zip((2, 1, 0), ARMS[:-1]):
        row = next(r for r in contrasts if r['a'] == 'full' and r['b'] == control)
        mean, lo, hi = row['mean_difference'], row['ci95_low'], row['ci95_high']
        ax.errorbar(mean, y, xerr=[[mean-lo], [hi-mean]], fmt='o', ms=6,
                    color=COLORS[control], capsize=4, lw=1.8)
        ax.text(mean, y+.19, f'+{mean:.2f}', ha='center', va='bottom',
                fontsize=10, weight='bold')
        ax.text(11.5, y, '$'+scientific(row['p_holm6'])+'$', ha='center',
                va='center', fontsize=10)
    ax.text(11.5, 2.55, r'Holm-6 $p$', ha='center', va='center', fontsize=10)
    ax.axvline(0, color='#737980', ls=':', lw=1)
    ax.set(xlim=(-.3, 13.3), xticks=[0, 2, 4, 6, 8, 10],
           ylim=(-.55, 2.85), yticks=[2, 1, 0],
           yticklabels=['vs Independent', 'vs Insertion only', 'vs Return only'],
           xlabel='Additional robust topologies per run')
    ax.spines['bottom'].set_bounds(0, 10)
    axes_style(ax, 'B  Full-duplex paired gains', grid='x')


def search_panel(ax, runs, key, title, ylabel):
    summaries = {}
    for i, arm in enumerate(ARMS):
        group = sorted((r for r in runs if r['arm'] == arm), key=lambda r:r['seed'])
        assert [r['seed'] for r in group] == list(SEEDS)
        values = np.array([[c[key] for c in r['curves']] for r in group])
        lo, med, hi = np.quantile(values, [.25, .5, .75], axis=0)
        ax.step(range(1, 101), med[:100], where='post', color=COLORS[arm], lw=1.9)
        ax.fill_between(range(1, 101), lo[:100], hi[:100], step='post',
                        color=COLORS[arm], alpha=.12, lw=0)
        ax.errorbar(107+(i-1.5)*.8, med[-1],
                    yerr=[[med[-1]-lo[-1]], [hi[-1]-med[-1]]],
                    fmt='o', ms=4, capsize=2, color=COLORS[arm], lw=1)
        summaries[arm] = dict(median=float(med[-1]), q25=float(lo[-1]),
                              q75=float(hi[-1]), mean=float(values[:, -1].mean()))
    ax.axvline(103.5, color='#B7BDC3', ls=':', lw=.8)
    ax.set(xlim=(0, 111), xticks=[0, 25, 50, 75, 100, 107],
           xticklabels=['0', '25', '50', '75', '100', 'T'],
           xlabel='Completed search epochs', ylabel=ylabel)
    if key == 'loss':
        ax.set_yscale('log')
    else:
        ax.set_ylim(bottom=0)
    axes_style(ax, title)
    return summaries


def main():
    output = DEFAULT_OUT
    counts, contrasts, summaries, status = validated_counts(DEFAULT_CAMPAIGN)
    print('Reproduced all six paired tests, Holm adjustments and bootstrap intervals.', flush=True)
    runs = read(output/'convergence_snapshots.json')
    style()
    plt.rcParams.update({'font.size':11, 'axes.labelsize':11,
                         'axes.titlesize':12, 'xtick.labelsize':10,
                         'ytick.labelsize':10})
    fig, axes = plt.subplots(2, 2, figsize=(11.8, 7.2))
    fig.subplots_adjust(left=.075, right=.985, bottom=.09, top=.875,
                        wspace=.47, hspace=.48)
    robust_panel(axes[0, 0], counts, summaries)
    paired_panel(axes[0, 1], contrasts)
    terminal_loss = search_panel(axes[1, 0], runs, 'loss',
                                'C  Best-loss convergence', 'Best loss')
    terminal_qualifying = search_panel(axes[1, 1], runs, 'qualified',
                                      'D  Qualifying topology discoveries',
                                      'Distinct qualifying topologies')
    fig.legend([Line2D([], [], color=COLORS[a], lw=2) for a in ARMS],
               [LABELS[a] for a in ARMS], loc='upper center',
               bbox_to_anchor=(.53, .99), ncol=4, frameon=False)
    save(fig, output, 'figure8_logic_four_arm')
    rows = [dict(arm=arm, seed=seed, robust_topologies=int(value))
            for arm in ARMS for seed, value in zip(SEEDS, counts[arm])]
    write_csv(output/'figure8_robust_counts.csv', rows)
    result = dict(robust=summaries, contrasts=contrasts,
                  terminal_loss=terminal_loss, terminal_qualifying=terminal_qualifying,
                  n_histories=len(runs), seeds=list(SEEDS),
                  inference='Existing robust-count endpoint; all six exact Pratt tests and Holm-6 reproduced.',
                  intervals='Marginal percentile 95% paired seed-bootstrap intervals, 20000 resamples.',
                  convergence='Medians and interpolated empirical quartiles; separate terminal markers.',
                  cohorts='Full and Independent retained; directional arms use the same 50 seeds.',
                  baseline_matching_warnings=status['baseline_matching_warnings'],
                  baseline_unresolved=status['baseline_unresolved'],
                  reconstruction_warnings=[dict(arm=r['arm'], seed=r['seed'], warnings=r['warnings'])
                                           for r in runs if r.get('warnings')],
                  source_hashes=SOURCE_HASHES, script_sha256=digest(__file__))
    (output/'figure8_audit.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ('robust','n_histories','baseline_matching_warnings',
                                         'baseline_unresolved','reconstruction_warnings')}, indent=2))


if __name__ == '__main__':
    main()
