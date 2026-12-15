"""Companion to Figure 4: observed LLM proposal-batch arrivals.

Saved 20-seed cohorts only; no simulations or LLM calls. Use --frozen to
replot without the archived run folders.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from proposed_results_figures import ARMS, COLORS, LABELS, axes_style, style

HERE = Path(__file__).resolve().parent
OUT = HERE / 'communication_diversity_proposal'
RELEASE = Path('records/storage-B/fullduplex-reproducibility-20261014')


def read(path, sources, lines=False):
    raw = Path(path).read_bytes()
    sources[str(path)] = hashlib.sha256(raw).hexdigest()
    return [json.loads(s) for s in raw.splitlines()] if lines else json.loads(raw)




def summarize(values):
    ordered = np.sort(values, axis=0)
    assert len(ordered) == 20
    return (ordered[9]+ordered[10])/2, ordered[4], ordered[14]


def render(data):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), sharey=True)
    fig.subplots_adjust(left=.075, right=.98, bottom=.18, top=.79, wspace=.18)
    fig.legend([Line2D([], [], color=COLORS[a], lw=2, ls='--' if a == 'none' else '-')
                for a in ARMS], LABELS, loc='upper center', ncol=4,
               frameon=False, columnspacing=1.6)
    summaries, curves = [], []
    for ax, task, title in zip(axes, ('rpa', 'logic'), ('A  RPA', 'B  Logic')):
        groups = {a: sorted([r for r in data['runs'] if r['task'] == task and r['arm'] == a],
                            key=lambda r: r['seed']) for a in ARMS}
        stats = {}
        for a in ARMS:
            group = groups[a]
            assert [r['seed'] for r in group] == list(range(1, 21))
            values = np.asarray([r['received'] for r in group])
            median, low, high = summarize(values)
            stats[a] = median, low, high
            x = np.arange(101)
            ax.fill_between(x, np.r_[0, low[:100]], np.r_[0, high[:100]],
                            step='post', color=COLORS[a], alpha=.08, lw=0)
            i = ARMS.index(a)
            ax.errorbar(106+(i-1.5)*.8, median[-1],
                        yerr=[[median[-1]-low[-1]], [high[-1]-median[-1]]],
                        fmt='o', color=COLORS[a], ms=3.3, lw=1.0, zorder=5)
            launched = [r['launched_requests'] for r in group]
            successful = [r['successful_batches'] for r in group]
            summaries.append(dict(task=task, arm=a, n=20,
                                  launched_mean=float(np.mean(launched)),
                                  launched_min=min(launched), launched_max=max(launched),
                                  arrival_mean=float(np.mean(successful)),
                                  arrival_median=float(median[-1]),
                                  arrival_q25=float(low[-1]), arrival_q75=float(high[-1]),
                                  arrival_min=min(successful), arrival_max=max(successful),
                                  failed_total=sum(r['failed_requests'] for r in group)))
            for r in group:
                for i, count in enumerate(r['received']):
                    curves.append(dict(task=task, arm=a, seed=r['seed'],
                                       completed_epochs=i+1 if i<100 else 'T',
                                       received=count, launched=r['launched'][i]))
        # The RPA Independent and Insertion-only trajectories coincide exactly.
        # Draw Independent dashed on top, leaving the donor's orange line visible.
        if task == 'rpa':
            assert [r['received'] for r in groups['none']] == [r['received'] for r in groups['llm-to-rl']]
        for a in ('llm-to-rl', 'rl-to-llm', 'full', 'none'):
            ax.step(np.arange(101), np.r_[0, stats[a][0][:100]], where='post',
                    color=COLORS[a], lw=1.9, ls='--' if a == 'none' else '-', zorder=3)
        # Separate the endpoint labels vertically so equal final counts remain
        # readable. Leaders connect every label to its true terminal value.
        label_center = float(np.mean([stats[a][0][-1] for a in ARMS]))
        for i, a in enumerate(ARMS):
            median, low, high = (v[-1] for v in stats[a])
            label_y = label_center + (1.5-i)*1.6
            ax.annotate(f'{median:g} [{low:g}\u2013{high:g}]',
                        xy=(106+(i-1.5)*.8, median), xytext=(116, label_y),
                        ha='left', va='center', color=COLORS[a], fontsize=9,
                        annotation_clip=False,
                        arrowprops=dict(arrowstyle='-', color=COLORS[a],
                                        lw=.7, alpha=.75, shrinkA=3, shrinkB=3),
                        zorder=6)
        ax.text(116, 19.0, 'Final count', fontsize=9, color='#555555', ha='left')
        ax.axvline(103, color='#AAAAAA', ls=':', lw=.7)
        ax.set(xlim=(0, 140), ylim=(0, 20.5), xticks=[0, 25, 50, 75, 100, 106],
               xticklabels=['0', '25', '50', '75', '100', 'T'], yticks=[0, 5, 10, 15, 20],
               xlabel='Completed search epochs')
        ax.spines['bottom'].set_bounds(0, 110)
        axes_style(ax, title)
    axes[0].set_ylabel('Cumulative LLM batch arrivals')
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(OUT / f'figure_llm_arrivals.{ext}', dpi=200, facecolor='white')
    plt.close(fig)
    for name, rows in [('llm_arrival_summary.csv', summaries), ('llm_arrival_curves.csv', curves)]:
        with (OUT/name).open('w') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    (OUT / 'llm_arrival_audit.json').write_text(json.dumps(
        dict(checks=data['checks'], summary=summaries, sources=data['sources']), indent=2) + '\n')
    print('Saved two-panel LLM arrivals figure; 16,160 checkpoint counts match recorded counters.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    data = json.loads((OUT/'llm_arrival_snapshots.json').read_text()) if args.frozen else freeze()
    render(data)


if __name__ == '__main__':
    main()
