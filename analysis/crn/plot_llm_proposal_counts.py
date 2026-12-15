"""Individual LLM proposal arrivals and direct archive admissions, saved runs only.

The separate and combined companion figures distinguish complete evaluated
proposals from recorded archive admissions.
Use --frozen to render without accessing the archived campaigns.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import gzip
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_llm_arrivals import OUT, summarize
from proposed_results_figures import ARMS, COLORS, LABELS, axes_style, style



def read(path, sources, lines=False):
    raw = Path(path).read_bytes()
    sources[str(path)] = hashlib.sha256(raw).hexdigest()
    return [json.loads(s) for s in raw.splitlines()] if lines else json.loads(raw)


def cumulative(epochs, weights=None):
    counts = np.zeros(101, dtype=int)
    for epoch, weight in zip(epochs, weights if weights is not None else [1]*len(epochs)):
        assert 0 <= epoch <= 100
        counts[epoch] += weight
    return counts.cumsum().tolist()






def write_csv(name, rows):
    with (OUT/name).open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def tables(data):
    summaries, endpoints, curves = [], [], []
    for task in ('rpa', 'logic'):
        for arm in ARMS:
            runs = [r for r in data['runs'] if r['task'] == task and r['arm'] == arm]
            row = dict(task=task, arm=arm, n=len(runs))
            for metric in ('valid', 'admitted', 'unique_admitted'):
                v = np.asarray([r[metric][-1] for r in runs])
                median, lo, hi = summarize(v)
                row.update({f'{metric}_mean':float(v.mean()), f'{metric}_median':float(median),
                            f'{metric}_q25':float(lo), f'{metric}_q75':float(hi),
                            f'{metric}_total':int(v.sum())})
            summaries.append(row)
    for r in data['runs']:
        s = data['scans'][r['folder']]
        endpoints.append(dict(task=r['task'], arm=r['arm'], seed=r['seed'],
                              requests=s['requests'], successful_batches=s['successful_batches'],
                              all_ten_valid_batches=s['all_ten_valid_batches'],
                              returned=s['returned'], valid=r['valid'][-1],
                              admitted=r['admitted'][-1], unique_admitted=r['unique_admitted'][-1],
                              admitted_during_training=r['admitted'][99],
                              admitted_at_terminal=r['admitted'][-1]-r['admitted'][99]))
        for i in range(101):
            curves.append(dict(task=r['task'], arm=r['arm'], seed=r['seed'],
                               completed_epochs=i+1 if i<100 else 'T',
                               **{m:r[m][i] for m in ('valid','admitted','unique_admitted')}))
    qwen = []
    for group in sorted({r['cohort'] for r in data['qwen']}):
        selected = [data['scans'][r['folder']] for r in data['qwen'] if r['cohort']==group]
        row = dict(cohort=group, n=len(selected))
        for field in ('requests', 'successful_batches', 'all_ten_valid_batches', 'returned'):
            row[field] = sum(s[field] for s in selected)
        for field in ('valid', 'admitted', 'unique_admitted'):
            row[field] = sum(s[field][-1] for s in selected)
        row['admitted_during_training'] = sum(s['admitted'][99] for s in selected)
        row['admitted_at_terminal'] = row['admitted']-row['admitted_during_training']
        qwen.append(row)
    for name, rows in [('llm_proposal_summary.csv', summaries), ('llm_proposal_endpoints.csv', endpoints),
                       ('llm_proposal_curves.csv', curves), ('qwen_proposal_counts.csv', qwen)]:
        write_csv(name, rows)
    print(json.dumps(dict(qwen=qwen, warnings=data['warnings']), indent=2))


def draw_panels(data, metric, axes, ylabel, titles, figure4_styles=False):
    groups = {(task, a):[r for r in data['runs'] if r['task']==task and r['arm']==a]
              for task in ('rpa','logic') for a in ARMS}
    stats = {key:summarize(np.asarray([r[metric] for r in group])) for key, group in groups.items()}
    ymax = np.ceil(max(v[2][-1] for v in stats.values())*1.18/20)*20
    spacing = ymax*.085
    for ax, task, title in zip(axes, ('rpa','logic'), titles):
        for a in ('llm-to-rl','rl-to-llm','full','none'):
            med, lo, hi = stats[task,a]
            ax.fill_between(np.arange(101), np.r_[0,lo[:100]], np.r_[0,hi[:100]],
                            step='post', color=COLORS[a], alpha=.08, lw=0)
            dashed = a == 'none' and (not figure4_styles or task == 'rpa')
            ax.step(np.arange(101), np.r_[0,med[:100]], where='post', color=COLORS[a],
                    lw=1.9, ls='--' if dashed else '-', zorder=3)
            i = ARMS.index(a)
            ax.errorbar(106+(i-1.5)*.8, med[-1],
                        yerr=[[med[-1]-lo[-1]], [hi[-1]-med[-1]]],
                        fmt='o', color=COLORS[a], ms=3.3, lw=1, zorder=5)
        # Sort labels by true value and space them without crossing leaders.
        order = sorted(ARMS, key=lambda a:stats[task,a][0][-1])
        ys = []
        for a in order:
            target = max(ymax*.035, stats[task,a][0][-1])
            ys.append(max(target, ys[-1]+spacing) if ys else target)
        if ys[-1] > ymax*.83:
            ys = np.asarray(ys)-(ys[-1]-ymax*.83)
        for a, y in zip(order, ys):
            med, lo, hi = (v[-1] for v in stats[task,a])
            i = ARMS.index(a)
            ax.annotate(f'{med:g} [{lo:g}\u2013{hi:g}]',
                        xy=(106+(i-1.5)*.8,med), xytext=(116,y),
                        ha='left', va='center', color=COLORS[a], fontsize=9,
                        annotation_clip=False,
                        arrowprops=dict(arrowstyle='-', color=COLORS[a], lw=.7,
                                        alpha=.75, shrinkA=3, shrinkB=3), zorder=6)
        ax.text(116,ymax*.94,'Final count',fontsize=9,color='#555555',ha='left')
        ax.axvline(103,color='#AAAAAA',ls=':',lw=.7)
        ax.set(xlim=(0,145),ylim=(-ymax*.025,ymax),xticks=[0,25,50,75,100,106],
               xticklabels=['0','25','50','75','100','T'],xlabel='Completed search epochs')
        ax.spines['bottom'].set_bounds(0,110)
        axes_style(ax,title)
    axes[0].set_ylabel(ylabel)


def save_figure(fig, name):
    for ext in ('pdf','png','svg'):
        fig.savefig(OUT/f'{name}.{ext}',dpi=200,facecolor='white')
    plt.close(fig)


def render(data, metric, name, ylabel):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(10.8, 3.8), sharey=True)
    fig.subplots_adjust(left=.075, right=.98, bottom=.18, top=.79, wspace=.18)
    fig.legend([Line2D([], [], color=COLORS[a], lw=2, ls='--' if a=='none' else '-')
                for a in ARMS], LABELS, loc='upper center', ncol=4, frameon=False, columnspacing=1.6)
    draw_panels(data, metric, axes, ylabel, ('A  RPA', 'B  Logic'))
    save_figure(fig, name)


def render_combined(data):
    style()
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.2), sharey='row')
    fig.subplots_adjust(left=.075, right=.98, bottom=.09, top=.89, wspace=.18, hspace=.55)
    # Use the same shared palette and legend line styles as Figure 4.
    fig.legend([Line2D([], [], color=COLORS[a], lw=2) for a in ARMS], LABELS,
               loc='upper center', ncol=4, frameon=False, columnspacing=1.6)
    draw_panels(data, 'valid', axes[0], 'Cumulative valid LLM proposals',
                ('A  RPA', 'B  Logic'), figure4_styles=True)
    draw_panels(data, 'admitted', axes[1], 'Cumulative LLM archive admissions',
                ('C  RPA', 'D  Logic'), figure4_styles=True)
    save_figure(fig, 'figure_llm_arrivals_admissions')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen',action='store_true')
    parser.add_argument('--combined-only',action='store_true')
    args = parser.parse_args()
    data = json.loads((OUT/'llm_proposal_snapshots.json').read_text()) if args.frozen else freeze()
    if not args.combined_only:
        tables(data)
        render(data,'valid','figure_llm_valid_proposals','Cumulative valid LLM proposals')
        render(data,'admitted','figure_llm_archive_admissions','Cumulative LLM archive admissions')
    render_combined(data)


if __name__ == '__main__':
    main()
