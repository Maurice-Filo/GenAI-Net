"""Figure 28 and the exploratory six-test family in Appendix C.4."""
import csv
import json
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import numpy as np

from crn.paired import exact_pratt_p, holm


STYLES = {
    'full_feedback': ('#147d92', '-', 'Full duplex (refined feedback)'),
    'sga': ('#d17b0f', '-', 'SGA-like (LLM + AdaGrad)'),
    'full_original': ('#7851a9', '--', 'Full duplex (feedback on original proposal)'),
    'sga_union': ('#438b35', '-.', 'Independent union (SGA-like + numerical)'),
}
NAMES = {
    'dielectric_6': 'Dielectric 6', 'dielectric_12': 'Dielectric 12',
    'metal_dielectric_8': 'Metal–dielectric 8',
    'notch_550': 'Single-band reflector', 'two_band': 'Two-band reflector',
    'broadband_absorber': 'Broadband absorber',
}
THRESHOLDS = [.001, .002, .005, .01, .025, .05, .075, .1, .125, .15, .2]


METHODS = ('full_feedback', 'sga', 'full_original', 'sga_union')


def unpack(record, cap):
    events = record['improvements']
    best = {tuple(materials): loss for materials, loss in record['scores']}
    if len(best) != len(record['scores']) or not events or not best:
        raise ValueError('Expected one score per ordered sequence')
    if not (0 < events[0][0] <= events[-1][0] <= cap <= record['charge']):
        raise ValueError('Invalid evaluation window')
    if not all(i < j and a > b for (i, a), (j, b) in zip(events, events[1:])):
        raise ValueError('Invalid best-loss history')
    if min(best.values()) != events[-1][1]:
        raise ValueError('Portfolio and best-loss history disagree')
    return events, best


def pool(first, second):
    best = first[1].copy()
    for key, loss in second[1].items():
        best[key] = min(best.get(key, math.inf), loss)
    events = []
    for step, loss in sorted(first[0] + second[0]):
        if not events or loss < events[-1][1]:
            events.append((step, loss))
    assert min(best.values()) == events[-1][1]
    return events, best


def draw_iqr(ax, grid, observations, method):
    q = np.quantile(observations, [.25, .50, .75], axis=0)
    # Drop redundant vertices, preserving each actual step and the final endpoint.
    keep = np.r_[True, np.any(np.diff(q, axis=1) != 0, axis=0)]
    keep[-1] = True
    x = grid[keep]
    lo, mid, hi = q[:, keep]
    color, style, _ = STYLES[method]
    ax.fill_between(x, lo, hi, step='post', color=color, alpha=.12, linewidth=0,
                    rasterized=True, zorder=1)
    ax.step(x, mid, where='post', color=color, ls=style, lw=1.5, zorder=3)


def draw_target(top, bottom, runs, cap, index, title):
    spectra = {method: [np.sort(list(best.values())) for _, best in group]
               for method, group in runs.items()}
    all_losses = np.unique(np.concatenate([x for group in spectra.values() for x in group]))
    thresholds = np.r_[all_losses[0] * .8, all_losses, all_losses[-1] * 1.03]
    for method in METHODS:
        traces = [np.asarray(events) for events, _ in runs[method]]
        start = max(trace[0, 0] for trace in traces)
        grid = np.unique(np.r_[start, cap, np.concatenate([t[t[:, 0] >= start, 0] for t in traces])])
        values = [t[np.searchsorted(t[:, 0], grid, side='right') - 1, 1] for t in traces]
        draw_iqr(top, grid / 1e6, values, method)
        counts = [np.searchsorted(losses, thresholds, side='right') for losses in spectra[method]]
        draw_iqr(bottom, thresholds, counts, method)
    top.set(title=f'{"ABCDEF"[index]}  {title}', xlabel='Charged spectrum evaluations (millions)',
            ylabel='Best spectral MAE', yscale='log', xlim=(0, 1))
    bottom.set(title=f'{"GHIJKL"[index]}  {title}', xlabel='Spectral MAE threshold',
               ylabel='Distinct material sequences', xscale='log')
    bottom.set_yscale('symlog', linthresh=1)
    bottom.set_ylim(bottom=0)
    lo, hi = bottom.get_xlim()
    decades = range(math.floor(math.log10(lo)), math.ceil(math.log10(hi)) + 1)
    ticks = [m * 10.**d for d in decades for m in (1, 2, 5) if lo <= m * 10.**d <= hi]
    if len(ticks) > 6:
        ticks = [10.**d for d in decades if lo <= 10.**d <= hi]
    bottom.xaxis.set_major_locator(FixedLocator(ticks))
    bottom.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f'{x:g}'))
    bottom.xaxis.set_minor_formatter(NullFormatter())
    for ax in (top, bottom):
        ax.grid(alpha=.18)
        ax.set_axisbelow(True)


def write_csv(path, fields, rows):
    with path.open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(fields)
        writer.writerows(rows)


def main(data, out):
    seeds = range(10)
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42, 'axes.spines.top': False,
                         'axes.spines.right': False})
    fig, axes = plt.subplots(4, 3, figsize=(12.2, 11.4))
    counts, endpoints, tests = [], [], []
    for i, target in enumerate(NAMES):
        records = [json.loads((data/f'{target}-{seed}.json').read_bytes()) for seed in seeds]
        cap = min(1_000_000, *(b['charge'] for r in records for b in r['branches'].values()))
        runs = {m: [] for m in METHODS}
        for seed, r in zip(seeds, records):
            if (r['target'], r['seed'], r['cap']) != (target, seed, cap):
                raise ValueError('Wrong target, seed or common charged allowance')
            branches = r['branches']
            if branches['sga']['charge'] != branches['numerical']['charge']:
                raise ValueError('The two independent branches must share one clock')
            for m in ('full_feedback', 'full_original', 'sga'):
                runs[m].append(unpack(branches[m], cap))
            runs['sga_union'].append(pool(runs['sga'][-1], unpack(branches['numerical'], cap)))
            for m in METHODS:
                events, best = runs[m][-1]
                endpoints.append((target, seed, m, cap, events[-1][1]))
                ns = np.searchsorted(sorted(best.values()), [*THRESHOLDS, np.inf], side='right')
                for threshold, n in zip([*THRESHOLDS, 'all'], ns):
                    counts.append((target, seed, m, cap, threshold, n))
        draw_target(axes.flat[i], axes.flat[i + 6], runs, cap, i, NAMES[target])
        full, union = (np.array([events[-1][1] for events, _ in runs[m]])
                       for m in ('full_feedback', 'sga_union'))
        difference = union - full
        difference[np.isclose(full, union, rtol=1e-9, atol=1e-12)] = 0.
        tests.append([target, cap, len(seeds), np.median(100*difference/union),
                      exact_pratt_p(difference)])
    for row, adj in zip(tests, holm([t[-1] for t in tests])):
        row.append(adj)
    write_csv(out/'optical-holm6.csv',
              ['target','charged_evaluations','n','median_paired_reduction_percent','p','p_holm6'], tests)
    fields = ['target','seed','method','charged_evaluations']
    write_csv(out/'optical-endpoints.csv', fields+['best_mae'], endpoints)
    write_csv(out/'optical-counts.csv', fields+['mae_threshold','count'], counts)
    handles = [Line2D([], [], color=STYLES[m][0], ls=STYLES[m][1], label=STYLES[m][2])
               for m in METHODS]
    fig.legend(handles=handles, loc='upper center', ncol=2, frameon=False)
    fig.subplots_adjust(left=.075, right=.99, bottom=.055, top=.93, wspace=.32, hspace=.48)
    fig.savefig(out/'figure-28.pdf', dpi=160, facecolor='white')
    plt.close(fig)


if __name__ == '__main__':
    main(*map(Path, sys.argv[1:]))
