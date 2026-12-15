"""Eight-panel Figure 4 proposal, using recorded experiments only.

Run with .venv/bin/python from the repository root. --frozen replots the
validated snapshot without reading archived experiment records.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import gzip
import hashlib
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from proposed_results_figures import style, axes_style, COLORS, ARMS, LABELS

HERE = Path(__file__).resolve().parent
OUT = HERE / 'communication_diversity_proposal'
RELEASE = Path('records/storage-B/fullduplex-reproducibility-20261014')
GREEN = '#26845C'


def read(path, sources=None, lines=False):
    raw = Path(path).read_bytes()
    if sources is not None:
        sources[str(path)] = hashlib.sha256(raw).hexdigest()
    return [json.loads(x) for x in raw.splitlines()] if lines else json.loads(raw)


def exported_rows(folder, table, sources):
    path = folder / f'{table}.jsonl.gz'
    raw = path.read_bytes()
    sources[str(path)] = hashlib.sha256(raw).hexdigest()
    with gzip.open(io.BytesIO(raw), 'rt') as stream:
        yield from map(json.loads, stream)


def extract_folder(args):
    """Keep first qualifying observations, including designs later evicted."""
    original, run_id = args
    cache = OUT / 'run_snapshots' / f'{run_id}.json'
    if cache.exists():
        return original, read(cache)
    folder = RELEASE / 'data/runs' / run_id
    sources = {}
    export = read(folder / 'export.json', sources)
    manifest = read(folder / 'manifest.json', sources)
    threshold = manifest['config']['quality_threshold']
    qualified = {}
    for _, payload in exported_rows(folder, 'designs', sources):
        d = json.loads(payload)
        passes = bool(d.get('simulation_complete') and d.get('loss') is not None
                      and 0 <= d['loss'] < threshold)
        assert passes == bool(d['qualified'])
        if passes:
            qualified[d['candidate_hash']] = d['topology_hash']
    assert len(set(qualified.values())) == export['qualifying_topologies_in_designs']
    first = {}
    seen_candidates = set()
    for _, kind, payload, _ in exported_rows(folder, 'events', sources):
        if kind != 'archive_insertion':
            continue
        event = json.loads(payload)
        candidate = event['candidate_hash']
        if candidate in qualified:
            # Use the loss of this observation, not a future lower-loss record.
            if event['loss'] is None or not 0 <= event['loss'] < threshold:
                continue
            seen_candidates.add(candidate)
            topology = qualified[candidate]
            first[topology] = min(first.get(topology, 1000), int(event['epoch']))
    assert set(qualified) <= seen_candidates
    metrics = read(folder / 'metrics.jsonl', sources, lines=True)
    metrics = {int(m['epoch']): m for m in metrics}
    assert sorted(metrics) == list(range(101))
    metrics = [metrics[i] for i in range(101)]
    completed = read(folder / 'completed.json', sources)
    assert completed['status'] == 'complete' and completed['epochs'] == 100
    direct_first, direct_loss = {}, [None] * 101
    direct_sets = [[] for _ in range(101)]
    bank = folder / 'direct_llm_proposals.jsonl'
    if bank.exists():
        bank_rows = read(bank, sources, lines=True)
        assert all(r['direct_supplied_rate_only'] for r in bank_rows)
        records = [r['record'] for r in bank_rows if r['record'] is not None]
        counts = [int(m['LLM/direct_evaluated_records']) for m in metrics]
        assert counts[-1] == len(records) and np.all(np.diff(counts) >= 0)
        seen, cursor, best = set(), 0, np.inf
        for epoch, count in enumerate(counts):
            for d in records[cursor:count]:
                if d['simulation_complete'] and d['loss'] is not None:
                    best = min(best, d['loss'])
                    if 0 <= d['loss'] < threshold:
                        seen.add(d['topology_hash'])
                        direct_first.setdefault(d['topology_hash'], epoch)
            direct_sets[epoch] = sorted(seen)
            direct_loss[epoch] = float(best) if np.isfinite(best) else None
            cursor = count
    search_counts = [sum(epoch <= i for epoch in first.values()) for i in range(101)]
    union_counts = [len({t for t, epoch in first.items() if epoch <= i}
                        | set(direct_sets[i])) for i in range(101)]
    terminal_path = folder / 'terminal_union.json'
    if terminal_path.exists():
        terminal = read(terminal_path, sources)
        assert search_counts[-1] == terminal['search_qualified']
        assert len(direct_sets[-1]) == terminal['llm_qualified']
        assert union_counts[-1] == terminal['union_qualified']
        np.testing.assert_allclose(direct_loss[-1], terminal['llm_best_loss'], rtol=1e-12)
    result = dict(original=original, run_id=run_id, sources=sources, threshold=threshold,
                  search_first=first, direct_first=direct_first, direct_loss=direct_loss,
                  search_counts=search_counts, union_counts=union_counts)
    cache.write_text(json.dumps(result, indent=2) + '\n')
    return original, result




def summarize(values):
    ordered = np.sort(values, axis=0)
    assert len(ordered) == 20
    return (ordered[9] + ordered[10]) / 2, ordered[4], ordered[14]


def values(group, key):
    return np.asarray([[np.inf if x is None else x for x in r[key]] for r in group])


def budget_values(group, key, grid):
    result = []
    for r in group:
        assert grid[0] >= r['cost'][0] and grid[-1] <= r['cost'][-1]
        indices = np.searchsorted(r['cost'], grid, side='right') - 1
        result.append(values([r], key)[0, indices])
    return np.asarray(result)


def draw(ax, x, matrix, color, linestyle='-', alpha=.10, linewidth=1.65, zorder=2):
    median, low, high = summarize(matrix)
    ax.step(x, np.where(np.isfinite(median), median, np.nan), where='post',
            color=color, ls=linestyle, lw=linewidth, zorder=zorder)
    ax.fill_between(x, np.where(np.isfinite(low), low, np.nan),
                    np.where(np.isfinite(high), high, np.nan), step='post',
                    color=color, alpha=alpha, lw=0)


def terminal(ax, x, matrix, color):
    median, low, high = summarize(matrix)
    ax.errorbar(x, median[-1], yerr=[[median[-1]-low[-1]], [high[-1]-median[-1]]],
                fmt='o', color=color, ms=3.2, lw=.9)


def plot(data):
    style()
    fig, axes = plt.subplots(4, 2, figsize=(10.8, 12.2))
    fig.subplots_adjust(left=.085, right=.98, top=.935, bottom=.055, wspace=.27, hspace=.53)
    fig.legend([Line2D([], [], color=COLORS[a], lw=2) for a in ARMS]
               + [Line2D([], [], color='#222222', ls='--', lw=1.8),
                  Line2D([], [], color=GREEN, ls='--', lw=2.1)],
               LABELS + ['GenAI-Net (loss only)', 'Independent LLM only'],
               loc='upper center', ncol=3, frameon=False, columnspacing=1.8)
    audit = {'checks': data['checks'], 'tasks': {}, 'source_hashes': data['sources'],
             'llm_line': 'Median best-so-far supplied-rate LLM loss across all 20 seeds, updated at observed checkpoints; no first-arrival scatter.',
             'llm_budget_alignment': 'Total cost of the associated Independent run/union; not LLM-only cost.',
             'genainet_diversity': 'Unavailable: candidate portfolios were not saved.'}
    endpoint_rows = []
    for column, task in enumerate(('rpa', 'logic')):
        groups = {arm: sorted([r for r in data['runs'] if r['task'] == task and r['arm'] == arm],
                              key=lambda r: r['seed']) for arm in ARMS}
        reference = sorted([r for r in data['references'] if r['task'] == task], key=lambda r: r['seed'])
        all_runs = [r for g in groups.values() for r in g] + reference
        start = max(r['cost'][0] for r in all_runs)
        end = min(r['cost'][-1] for r in all_runs)
        assert end == (102400 if task == 'rpa' else 89892)
        grid = np.array(sorted({start, end} | {c for r in all_runs for c in r['cost'] if start <= c <= end}))
        task_audit = dict(n=20, common_allowance=end, llm_median_first_available={}, endpoints={})
        audit['tasks'][task] = task_audit
        for i, arm in enumerate(ARMS):
            group = groups[arm]
            assert [r['seed'] for r in group] == list(range(1, 21))
            linestyle = '--' if task == 'rpa' and arm == 'none' else '-'
            for row, key in ((0, 'loss'), (2, 'qualified')):
                matrix = values(group, key)
                draw(axes[row, column], np.arange(1, 101), matrix[:, :100], COLORS[arm], linestyle)
                terminal(axes[row, column], 106+(i-2)*.8, matrix, COLORS[arm])
                draw(axes[row+1, column], grid/1000, budget_values(group, key, grid), COLORS[arm], linestyle)
                terminal(axes[row+1, column], end/1000*(1.15+(i-2.5)*.016), matrix, COLORS[arm])
            task_audit['endpoints'][arm] = {
                'loss_median': float(np.median(values(group, 'loss')[:, -1])),
                'qualifying_median': float(np.median(values(group, 'qualified')[:, -1]))}
            for r in group:
                endpoint_rows.append(dict(task=task, arm=arm, seed=r['seed'], loss=r['loss'][-1],
                                          qualifying=r['qualified'][-1], evaluations=r['cost'][-1]))
        draw(axes[0, column], np.arange(1, 101), values(reference, 'loss'), '#222222', '--', .07)
        draw(axes[1, column], grid/1000, budget_values(reference, 'loss', grid), '#222222', '--', .07)
        terminal(axes[1, column], end/1000*(1.15+(4-2.5)*.016), values(reference, 'loss'), '#222222')
        group = groups['none']
        for row, key in ((0, 'direct_loss'), (2, 'direct_qualified')):
            matrix = values(group, key)
            draw(axes[row, column], np.arange(1, 101), matrix[:, :100], GREEN,
                 linestyle='--', alpha=.07, linewidth=2.1, zorder=4)
            terminal(axes[row, column], 106+(4-2)*.8, matrix, GREEN)
            draw(axes[row+1, column], grid/1000, budget_values(group, key, grid), GREEN,
                 linestyle='--', alpha=.07, linewidth=2.1, zorder=4)
            terminal(axes[row+1, column], end/1000*(1.15+(5-2.5)*.016), matrix, GREEN)
        direct = values(group, 'direct_loss')
        assert np.all(direct[:, 1:] <= direct[:, :-1])
        epoch_median = summarize(direct)[0]
        budget_median = summarize(budget_values(group, 'direct_loss', grid))[0]
        first_epoch = int(np.flatnonzero(np.isfinite(epoch_median))[0])
        first_budget = int(np.flatnonzero(np.isfinite(budget_median))[0])
        task_audit['llm_median_first_available'] = dict(
            completed_epochs=first_epoch+1, epoch_axis_loss=float(epoch_median[first_epoch]),
            evaluations=float(grid[first_budget]), budget_axis_loss=float(budget_median[first_budget]))
        for row in (0, 2):
            ax = axes[row, column]
            ax.axvline(103, color='#AAAAAA', ls=':', lw=.7)
            ax.set(xlim=(0, 110), xticks=[0, 25, 50, 75, 100, 106],
                   xticklabels=['0', '25', '50', '75', '100', 'T'], xlabel='Completed search epochs')
            ax = axes[row+1, column]
            last = end / 1000
            ticks = [x for x in [0, 25, 50, 75, 100] if x <= last]
            ax.axvline(last*1.05, color='#AAAAAA', ls=':', lw=.7)
            ax.set(xlim=(0, last*1.24), xticks=ticks+[last*1.15],
                   xticklabels=[str(x) for x in ticks]+['T'],
                   xlabel=r'Charged-evaluation allowance ($\times 10^3$)')
        for row in (0, 1):
            axes[row, column].set(yscale='log', ylabel='Best loss')
        bottom = min(axes[row, column].get_ylim()[0] for row in (0, 1))
        top = max(axes[row, column].get_ylim()[1] for row in (0, 1))
        for row in (0, 1):
            axes[row, column].set_ylim(bottom, top)
        top_count = max(axes[row, column].get_ylim()[1] for row in (2, 3))
        for row in (2, 3):
            axes[row, column].set(ylabel='Distinct qualifying topologies', ylim=(0, top_count))
            axes[row, column].yaxis.set_major_locator(MaxNLocator(5, integer=True))
        for row in range(4):
            letter = chr(ord('A') + row*2 + column)
            title = 'RPA' if task == 'rpa' else 'Logic'
            axes_style(axes[row, column], f'{letter}  {title}')
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(OUT / f'figure4_with_diversity.{ext}', dpi=180, facecolor='white')
    plt.close(fig)
    with (OUT / 'terminal_endpoints.csv').open('w') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(endpoint_rows[0]))
        writer.writeheader()
        writer.writerows(endpoint_rows)
    (OUT / 'audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    print('Saved Figure 4 proposal; all 160 count endpoints and direct-loss histories validated.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen', action='store_true')
    args = parser.parse_args()
    (OUT / 'run_snapshots').mkdir(parents=True, exist_ok=True)
    data = read(OUT / 'convergence_snapshots.json') if args.frozen else freeze()
    plot(data)


if __name__ == '__main__':
    main()
