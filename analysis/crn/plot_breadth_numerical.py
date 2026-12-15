"""Add the completed no-LLM breadth cohort to allowance and epoch figures.

Reads frozen Full/Independent histories and completed numerical runs only.
All outputs go to breadth_numerical_proposal; experiment files are read-only.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import sqlite3

import matplotlib.pyplot as plt
import numpy as np

import plot_breadth_independent as shared
import plot_breadth_independent_epochs as epochs


OUT = shared.HERE / 'breadth_numerical_proposal'
CAMPAIGN = Path('campaign/breadth-numerical-20seed-20261110')
ARMS = ('full', 'none', 'numerical')
COLORS = {**shared.COLORS, 'numerical': shared.base.BLUE}
MODEL_NOTE = ('C-F and K-N compare 20 matched seeds from Full duplex, Independent, '
              'and the numerical-only cohort; G-J use the same new Full-duplex runs; '
              'A-B retain historical results.')






def bootstrap_interval(weights, counts):
    # Repeated checkpoints share identical count vectors; bootstrap each once.
    unique, inverse = np.unique(counts.T, axis=0, return_inverse=True)
    bands = np.quantile(weights @ unique.T, [.025, .975], axis=0)
    return bands[:, inverse]


def render(snapshot, mode, responses):
    fig, axes, fingerprints, boxes, height = shared.build_layout(snapshot, responses['tasks'])
    historical = shared.base.read(shared.HERE / 'genainet_comparison/audit.json')['runs']
    old_allowances = shared.read(shared.OUT / 'figure_audit.json')['checks']
    summaries, curves, checks = [], [], {}
    if mode == 'epochs':
        qwen = shared.base.read(shared.HERE / 'qwen_comparison/qwen_preliminary_convergence_snapshot.json')['qwen_runs']
        styles = [('original', shared.base.GRAY, '--'), ('hybrid', shared.base.BLUE, '-'),
                  ('full', shared.base.PURPLE, '-'), ('qwen', shared.base.GREEN, '-')]
        for k, (task, title) in enumerate([('rpa', 'RPA'), ('logic', 'Logic')]):
            groups = [(arm, [r for r in historical + qwen if r['task'] == task and r['arm'] == arm], color, ls)
                      for arm, color, ls in styles]
            assert all(len(g) == 20 for _, g, _, _ in groups)
            epochs.loss_panel(axes[k], groups, f'{chr(65+k)}  {title}', [], task)

    for k, (task, old_task, title) in enumerate(shared.TASKS):
        groups = {arm: sorted([r for r in snapshot['runs'] if r['task'] == task and r['arm'] == arm],
                             key=lambda r: r['seed']) for arm in ARMS}
        for group in groups.values():
            assert [r['seed'] for r in group] == list(range(1, 21))
        baseline = [r for r in historical if r['task'] == old_task and r['arm'] == 'original']
        assert len(baseline) == 20
        all_runs = baseline + [r for group in groups.values() for r in group]
        hi = min(old_allowances[task]['allowance'], *(r['cost'][-1] for r in all_runs))
        lo = max(r['cost'][0] for r in all_runs)
        if mode == 'allowance':
            grid = np.unique([lo, hi] + [c for r in all_runs for c in r['cost'] if lo <= c <= hi])
            get_values = lambda group, key: np.array([shared.align(r, key, grid) for r in group])
            x_values = grid / 1000
        else:
            grid = np.arange(1, 101)
            get_values = lambda group, key: np.array([epochs.series(r, key)[0] for r in group])
            x_values = grid
        styles = [('original', baseline, shared.base.GRAY, '--')]
        styles += [(arm, groups[arm], COLORS[arm], '-') for arm in ARMS]
        ax = axes[k + 2]
        limits = ax.get_ylim()
        ax.clear()
        for index, (arm, group, color, linestyle) in enumerate(styles):
            loss = get_values(group, 'loss')
            low, median, high = np.quantile(loss, [.25, .5, .75], axis=0)
            ax.step(x_values, median, where='post', color=color, ls=linestyle, lw=1.7)
            ax.fill_between(x_values, low, high, step='post', color=color, alpha=.11, lw=0)
            tl, tm, th = np.quantile([r['loss'][-1] for r in group], [.25, .5, .75])
            if mode == 'allowance':
                x_terminal = hi / 1000 * (1.15 + (index - (len(styles)-1)/2) * .025)
                ax.errorbar(x_terminal, tm, yerr=[[tm-tl], [th-tm]], fmt='o', ms=3.4, lw=1, color=color)
            else:
                epochs.marker(ax, (tl, tm, th), color, index, len(styles))
        ax.set_yscale('log')
        if mode == 'allowance':
            ax.set_ylim(min(limits[0], ax.get_ylim()[0]), max(limits[1], ax.get_ylim()[1]))
            shared.base.allowance_axis_with_terminal(ax, hi)
            ax.set_xlabel(r'Charged allowance ($\times 10^3$)', fontsize=9)
        else:
            epochs.epoch_axis(ax)
        shared.base.axes_style(ax, f'{chr(67+k)}  {title}')
        ax.tick_params(labelsize=8)

        x, _, width, _ = boxes[k + 2]
        count_ax = fig.add_axes([x, .65 / height, width, 1.75 / height])
        # The same sampled seed weights are used for the three matched arms.
        weights = np.random.default_rng(20261109 + k).multinomial(
            20, np.full(20, .05), size=shared.BOOTSTRAPS) / 20
        for index, arm in enumerate(ARMS):
            group = groups[arm]
            values = get_values(group, 'qualified')
            mean = values.mean(axis=0)
            low, high = bootstrap_interval(weights, values)
            count_ax.step(x_values, mean, where='post', color=COLORS[arm], lw=1.7)
            count_ax.fill_between(x_values, low, high, step='post', color=COLORS[arm], alpha=.11, lw=0)
            if mode == 'epochs':
                terminal = np.array([r['qualified'][-1] for r in group])
                tl, th = np.quantile(weights @ terminal, [.025, .975])
                epochs.marker(count_ax, (tl, terminal.mean(), th), COLORS[arm], index, len(ARMS))
            for j, r in enumerate(group):
                current_loss = get_values([r], 'loss')[0, -1]
                summaries.append(dict(task=task, arm=arm, seed=r['seed'],
                                      stage='matched_allowance' if mode == 'allowance' else 'epoch_100',
                                      allowance=hi if mode == 'allowance' else '',
                                      loss=float(current_loss), qualified=int(values[j, -1]),
                                      terminal_loss=r['loss'][-1], terminal_qualified=r['qualified'][-1],
                                      terminal_charged=r['cost'][-1]))
            curves.extend(dict(task=task, arm=arm, x=float(g), mean_qualified=float(m),
                               ci95_low=float(l), ci95_high=float(h)) for g, m, l, h in zip(grid, mean, low, high))
        shared.base.axes_style(count_ax, f'{chr(75+k)}  {title}')
        if mode == 'allowance':
            count_ax.set(xlim=(0, hi/1000), xticks=[t for t in (0,25,50,75,100) if t <= hi/1000])
            count_ax.set_xlabel(r'Charged allowance ($\times 10^3$)', fontsize=9)
        else:
            epochs.epoch_axis(count_ax)
        count_ax.set_ylim(bottom=0)
        count_ax.tick_params(labelsize=8)
        if k == 0:
            count_ax.set_ylabel('Mean qualifying topologies', fontsize=9)
        checks[task] = dict(n_per_arm=20, allowance=hi, previous_allowance=old_allowances[task]['allowance'])
    note = 'Mean qualifying topologies at matched ' + ('allowances' if mode == 'allowance' else 'epochs')
    fig.text(.53, 2.80 / height, note, ha='center', fontsize=10)
    preserved = (0,1,6,7,8,9) if mode == 'allowance' else (6,7,8,9)
    for index in preserved:
        assert shared.axis_fingerprint(axes[index]) == fingerprints[index]
    name = 'figure_tasks_and_models_numerical' + ('_epochs' if mode == 'epochs' else '')
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(OUT / f'{name}.{ext}', dpi=180, facecolor='white')
    plt.close(fig)
    for filename, rows in [(f'{mode}_endpoints.csv', summaries), (f'{mode}_qualifying_curves.csv', curves)]:
        with (OUT / filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    audit = dict(checks=checks, mode=mode, snapshot_sha256=hashlib.sha256((OUT/'convergence_snapshots.json').read_bytes()).hexdigest(),
                 configuration_differences=snapshot['configuration_differences'],
                 cohorts=snapshot['cohorts'],
                 genainet_reference_folders={task: sorted(r['folder'] for r in historical
                                                         if r['task'] == old_task and r['arm'] == 'original')
                                             for task, old_task, _ in shared.TASKS},
                 preserved_historical_panels=['A', 'B'] if mode == 'allowance' else [],
                 response_panels={task: dict(n=len(data['rows']), best_seed=data['best_seed'], best_loss=data['best_loss'])
                                  for task, data in responses['tasks'].items()},
                 response_cohort=responses['cohort'],
                 response_snapshots_sha256=hashlib.sha256((OUT/'response_snapshots.json').read_bytes()).hexdigest(),
                 response_fingerprints={chr(65+i): shared.axis_fingerprint(axes[i]) for i in (6,7,8,9)},
                 bootstrap_repetitions=shared.BOOTSTRAPS,
                 bands='Loss: median and empirical IQR. Qualifying topologies: mean and pointwise 95% seed-bootstrap intervals.',
                 terminal='Own final evaluation count, not the common allowance.',
                 numerical_llm_evaluations=0)
    (OUT / f'{mode}_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    (OUT / f'{mode}_caption.tex').write_text(
        r'\textbf{Search performance with and without LLM proposals.} '
        + ('Panels (A--F) show median best loss against charged evaluation allowance. ' if mode == 'allowance'
           else 'Panels (A--F) show median best loss against completed epochs. ')
        + r'Panels (C--F) compare Full duplex, Independent and hybrid numerical search without an LLM on 20 matched seeds per task, alongside 20 GenAI-Net reference runs. '
        + r'Shaded loss bands show empirical interquartile ranges across runs. Panels (K--N) show mean numbers of distinct qualifying topologies ($L<0.05$), including designs later evicted from the archive; bands show pointwise 95\% bootstrap confidence intervals from 20,000 seed resamples. '
        + r'Independent pools numerical-search and direct LLM proposals at their supplied rates. Terminal markers at $T$ in (A--F) show medians and interquartile whiskers after completion of pending work, at individual final evaluation counts. '
        + ('Topology counts stop at the matched allowance. ' if mode == 'allowance' else r'Terminal markers in (K--N) show means with the corresponding bootstrap confidence intervals. Equal epochs need not entail equal evaluation counts. ')
        + r'Panels (G--J) show terminal input--output responses of the Full-duplex run winners from the same cohorts as (C--F). Purple highlights the lowest-loss design across 20 runs; grey shows the other run winners, and dashed black lines show the targets. Designs are selected by their original loss after 100 epochs and completion of pending work. Dose-response markers show saved outputs at $t=100$ for ten evaluated input concentrations. Classification shows final output differences against initial input-concentration differences for 32 evaluated examples. Panels (A--B) retain the original cohorts.' + '\n')
    print(f'Rendered {mode}: {name}.pdf', flush=True)


if __name__ == '__main__':
    snapshot = shared.read(OUT / 'convergence_snapshots.json')
    responses = shared.read(OUT / 'response_snapshots.json')
    render(snapshot, 'allowance', responses)
    render(snapshot, 'epochs', responses)
