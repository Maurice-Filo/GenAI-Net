"""Update the breadth figure with current paired Flash cohorts and diversity.

Refresh from completed runs with the default invocation; --frozen redraws the
saved snapshot. Original figure assets and experiment files are never modified.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import fcntl
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
from unittest.mock import patch

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

import proposed_results_figures as base


HERE = Path(__file__).resolve().parent
OUT = HERE / 'breadth_independent_proposal'
CAMPAIGN = Path('campaign/breadth-no-communication-20seed-20261109')
FULL_CAMPAIGN = Path('campaign/breadth-full-duplex-20seed-20261109')
TASKS = [('hill', 'dose_hill', 'Hill dose response'),
         ('ultrasensitive', 'dose_ultrasensitive', 'Ultrasensitivity'),
         ('biphasic', 'dose_biphasic', 'Biphasic response'),
         ('classifier', 'classifier', 'Classification')]
BOOTSTRAPS = 20000
COLORS = {'full': base.PURPLE, 'none': base.GRAY}
MODEL_NOTE = ('C-F and K-N use the current paired Full-duplex and Independent Flash cohorts; '
              'G-J use the same Full-duplex runs; A-B retain the historical results.')
QUERY = """SELECT json_extract(d.payload,'$.topology_hash'),
                  MIN(json_extract(e.payload,'$.epoch'))
           FROM events e JOIN designs d
             ON d.key=json_extract(e.payload,'$.candidate_hash')
           WHERE e.kind='archive_insertion'
             AND json_extract(d.payload,'$.simulation_complete')=1
             AND json_extract(d.payload,'$.qualified')=1
             AND json_extract(e.payload,'$.loss')>=0
             AND json_extract(e.payload,'$.loss')<?
           GROUP BY json_extract(d.payload,'$.topology_hash')"""


def read(path, hashes=None, lines=False):
    raw = Path(path).read_bytes()
    if hashes is not None:
        hashes[str(path)] = hashlib.sha256(raw).hexdigest()
    return [json.loads(x) for x in raw.splitlines()] if lines else json.loads(raw)


def archive_rows(path, hashes):
    hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
    with gzip.open(path, 'rt') as stream:
        yield from map(json.loads, stream)


def extract(spec):
    folder = Path(spec['folder'])
    hashes = {}
    manifest = read(folder / 'manifest.json', hashes)
    done = read(folder / 'completed.json', hashes)
    terminal = read(folder / 'terminal_union.json', hashes)
    metrics = read(folder / 'metrics.jsonl', hashes, lines=True)
    bank = read(folder / 'direct_llm_proposals.jsonl', hashes, lines=True)
    assert done['status'] == 'complete' and done['epochs'] == 100
    assert done['termination'] == 'epochs_and_all_streams_drained'
    assert manifest['communication_mode'] == spec['arm']
    threshold = manifest['config']['quality_threshold']
    assert threshold == .05
    first = {}
    if (folder / 'export.json').exists():
        export = read(folder / 'export.json', hashes)
        candidates = {}
        for key, payload in archive_rows(folder / 'designs.jsonl.gz', hashes):
            d = json.loads(payload)
            if d.get('simulation_complete') and d.get('loss') is not None and 0 <= d['loss'] < threshold:
                assert d['qualified']
                candidates[key] = d['topology_hash']
        assert len(set(candidates.values())) == export['qualifying_topologies_in_designs']
        seen = set()
        for _, kind, payload, _ in archive_rows(folder / 'events.jsonl.gz', hashes):
            if kind != 'archive_insertion':
                continue
            event = json.loads(payload)
            candidate = event['candidate_hash']
            if candidate in candidates and event['loss'] is not None and 0 <= event['loss'] < threshold:
                topology = candidates[candidate]
                first[topology] = min(first.get(topology, 1000), int(event['epoch']))
                seen.add(candidate)
        assert seen == set(candidates)
    else:
        # Coordinate with post-run diagnostic compaction; access scalar tables only.
        with (folder / 'run.lock').open('r') as lock:
            fcntl.flock(lock, fcntl.LOCK_SH)
            with sqlite3.connect(f'file:{folder}/exploration.sqlite?mode=ro', uri=True) as db:
                first = {key: int(epoch) for key, epoch in db.execute(QUERY, (threshold,))}
            fcntl.flock(lock, fcntl.LOCK_UN)
    assert len(first) == terminal['search_qualified']
    latest = {int(m['epoch']): m for m in metrics}
    assert sorted(latest) == list(range(101))
    direct = [r['record'] for r in bank if r['record'] is not None]
    assert all(r['direct_supplied_rate_only'] for r in bank)
    seen, direct_seen, direct_best, cursor = set(), set(), np.inf, 0
    costs, losses, counts = [], [], []
    for epoch in range(101):
        m = latest[epoch]
        seen.update(t for t, e in first.items() if e <= epoch)
        count = int(m['LLM/direct_evaluated_records'])
        assert cursor <= count <= len(direct)
        for record in direct[cursor:count]:
            if record['simulation_complete'] and record['loss'] is not None:
                direct_best = min(direct_best, record['loss'])
                if 0 <= record['loss'] < threshold:
                    direct_seen.add(record['topology_hash'])
        cursor = count
        counters = ({k.removeprefix('Compute/'): v for k, v in m.items() if k.startswith('Compute/')}
                    if epoch < 100 else done['counters'])
        cost = counters['expensive_evaluations']
        assert cost == sum(counters.get('evaluations/' + a, 0) for a in ('search', 'optimization', 'llm'))
        costs.append(int(cost))
        losses.append(float(min(m['Archive/best_loss'], direct_best)))
        counts.append(len(seen | direct_seen))
    assert cursor == len(direct)
    assert counts[-1] == terminal['union_qualified']
    assert len(direct_seen) == terminal['llm_qualified']
    np.testing.assert_allclose(losses[-1], terminal['union_best_loss'], rtol=1e-12)
    assert np.all(np.diff(costs) >= 0) and np.all(np.diff(counts) >= 0)
    assert np.all(np.diff(losses) <= 1e-12)
    if spec['arm'] == 'none':
        assert done['metrics']['LLM/merged_candidates'] == 0
    return dict(spec, cost=costs, loss=losses, qualified=counts, terminal=terminal,
                threshold=threshold, sources=hashes, first_qualification=first,
                first_qualification_sha256=hashlib.sha256(json.dumps(first, sort_keys=True).encode()).hexdigest())




def align(run, key, grid):
    assert grid[0] >= run['cost'][0] and grid[-1] <= run['cost'][-1]
    return np.asarray(run[key])[np.searchsorted(run['cost'], grid, side='right') - 1]


def axis_fingerprint(ax):
    digest = hashlib.sha256()
    for line in ax.lines:
        digest.update(repr((line.get_color(), line.get_linestyle(), line.get_linewidth(), line.get_marker())).encode())
        for values in (line.get_xdata(), line.get_ydata()):
            digest.update(np.asarray(values).tobytes())
    for collection in ax.collections:
        for p in collection.get_paths():
            digest.update(p.vertices.tobytes())
        digest.update(np.asarray(collection.get_offsets()).tobytes())
    digest.update(repr((ax.get_xlim(), ax.get_ylim(), ax.get_title(loc='left'),
                        ax.get_xlabel(), ax.get_ylabel())).encode())
    return digest.hexdigest()


def build_layout(snapshot, responses=None):
    """Reuse the paper layout without writing any figure artifacts."""
    assert snapshot.get('cohorts', {}).get('full') == str(FULL_CAMPAIGN), \
        'Refresh the snapshot to use the current paired Full-duplex campaign.'
    if responses is None:
        responses = response_snapshots(snapshot, OUT / 'response_snapshots.json')['tasks']
    base.style()
    capture = []
    # Existing frozen trajectories already include and validate the terminal
    # points. Avoid requiring deleted original run directories to redraw them.
    with patch.object(base, 'response_snapshots', return_value=responses), \
         patch.object(base, 'save', side_effect=lambda fig, *_: capture.append(fig)), \
         patch.object(base, 'terminal_summary', side_effect=lambda group:
                      np.quantile([r['loss'][-1] for r in group], [.25, .5, .75])):
        base.breadth(None)
    fig = capture[0]
    original_axes = list(fig.axes)
    preserved = {i: axis_fingerprint(original_axes[i]) for i in (0, 1, 6, 7, 8, 9)}
    old_h, addition = fig.get_figheight(), 3.0
    new_h = old_h + addition
    boxes = [ax.get_position().bounds for ax in original_axes]
    text_positions = [t.get_position() for t in fig.texts]
    fig.set_figheight(new_h)
    for ax, (x, y, w, h) in zip(original_axes, boxes):
        ax.set_position([x, (y * old_h + addition) / new_h, w, h * old_h / new_h])
    for text, (x, y) in zip(fig.texts, text_positions):
        text.set_position((x, (y * old_h + addition) / new_h))
    fig.legends[1].set_bbox_to_anchor((.53, (.025 * old_h + addition) / new_h))
    fig.legends[0].remove()
    styles = [(base.GRAY, '--', 'GenAI-Net'), (base.BLUE, '-', 'Hybrid numerical search'),
              (base.PURPLE, '-', 'Full duplex: Flash'), (base.GREEN, '-', 'Full duplex: Qwen'),
              (base.GRAY, '-', 'Independent: Flash')]
    fig.legend([Line2D([], [], color=c, ls=ls, lw=1.9) for c, ls, _ in styles],
               [label for _, _, label in styles], loc='upper center',
               bbox_to_anchor=(.53, (.99 * old_h + addition) / new_h),
               ncol=3, frameon=False, columnspacing=1.7)
    return fig, original_axes, preserved, boxes, new_h


def render(snapshot):
    fig, original_axes, preserved, boxes, new_h = build_layout(snapshot)
    endpoints, curve_rows, checks = [], [], {}
    old_summary = base.SUMMARY['common_allowance_endpoints']
    baseline_runs = base.read(HERE / 'genainet_comparison/audit.json')['runs']
    for k, (task, old_task, title) in enumerate(TASKS):
        independent = [r for r in snapshot['runs'] if r['task'] == task and r['arm'] == 'none']
        full = [r for r in snapshot['runs'] if r['task'] == task and r['arm'] == 'full']
        assert [r['seed'] for r in independent] == [r['seed'] for r in full]
        baseline = [r for r in baseline_runs if r['task'] == old_task and r['arm'] == 'original']
        assert len(baseline) == 20
        existing_hi = next(r['allowance'] for r in old_summary if r['task'] == old_task)
        selected = baseline + full + independent
        hi = min(existing_hi, *(r['cost'][-1] for r in selected))
        lo = max(r['cost'][0] for r in selected)
        grid = np.unique([lo, hi] + [c for r in selected for c in r['cost'] if lo <= c <= hi])
        ax = original_axes[k + 2]
        limits = ax.get_ylim()
        ax.clear()
        bottom, top = limits
        for index, (group, color, ls) in enumerate([
                (baseline, base.GRAY, '--'), (full, COLORS['full'], '-'),
                (independent, COLORS['none'], '-')]):
            values = np.array([align(r, 'loss', grid) for r in group])
            low, median, high = np.quantile(values, [.25, .5, .75], axis=0)
            assert np.isfinite(values).all() and (values > 0).all()
            ax.step(grid / 1000, median, where='post', color=color, ls=ls, lw=1.7)
            ax.fill_between(grid / 1000, low, high, step='post', color=color, alpha=.11, lw=0)
            tl, tm, th = np.quantile([r['loss'][-1] for r in group], [.25, .5, .75])
            ax.errorbar(hi / 1000 * (1.15 + (index - 1) * .025), tm,
                        yerr=[[tm - tl], [th - tm]], fmt='o', ms=3.4, lw=1,
                        color=color, zorder=5)
            bottom = min(bottom, float(low.min()) / 1.05, float(tl) / 1.05)
            top = max(top, float(high.max()) * 1.05, float(th) * 1.05)
        ax.set(yscale='log', ylim=(bottom, top))
        base.allowance_axis_with_terminal(ax, hi)
        base.axes_style(ax, f'{chr(67+k)}  {title}')
        ax.set_xlabel(r'Charged allowance ($\times 10^3$)', fontsize=9)
        ax.tick_params(labelsize=8)
        # Same x positions and panel width as the existing four-task rows.
        x, _, width, _ = boxes[k + 2]
        count_ax = fig.add_axes([x, .65 / new_h, width, 1.75 / new_h])
        rng = np.random.default_rng(20261109 + k)
        n = len(independent)
        weights = rng.multinomial(n, np.full(n, 1 / n), size=BOOTSTRAPS) / n
        for arm, group in [('full', full), ('none', independent)]:
            counts = np.array([align(r, 'qualified', grid) for r in group])
            mean = counts.mean(axis=0)
            # Seed resampling, with the same draws for both matched arms.
            unique, inverse = np.unique(counts.T, axis=0, return_inverse=True)
            lower, upper = np.quantile(weights @ unique.T, [.025, .975], axis=0)[:, inverse]
            count_ax.step(grid / 1000, mean, where='post', color=COLORS[arm], lw=1.7)
            count_ax.fill_between(grid / 1000, lower, upper, step='post', color=COLORS[arm], alpha=.11, lw=0)
            endpoints.append(dict(task=task, arm=arm, n=n, allowance=hi,
                mean_qualified=float(mean[-1]), ci95_low=float(lower[-1]), ci95_high=float(upper[-1]),
                median_loss=float(np.median([align(r, 'loss', np.array([hi]))[0] for r in group]))))
            curve_rows.extend(dict(task=task, arm=arm, n=n, allowance=float(g), mean_qualified=float(m),
                                   ci95_low=float(l), ci95_high=float(u))
                              for g, m, l, u in zip(grid, mean, lower, upper))
        base.axes_style(count_ax, f'{chr(75+k)}  {title}')
        count_ax.set(xlim=(0, hi / 1000), ylim=(0, None),
                     xticks=[t for t in (0, 25, 50, 75, 100) if t <= hi / 1000])
        count_ax.set_xlabel(r'Charged allowance ($\times 10^3$)', fontsize=9)
        if k == 0:
            count_ax.set_ylabel('Mean qualifying topologies', fontsize=9)
        count_ax.tick_params(labelsize=8)
        checks[task] = dict(matched_seeds=[r['seed'] for r in independent], allowance=hi,
                            full_loss_panel_n=n, independent_loss_panel_n=n,
                            genainet_loss_panel_n=len(baseline), diversity_n_per_arm=n,
                            full_campaign=str(FULL_CAMPAIGN), independent_campaign=str(CAMPAIGN))
    row_note = 'Mean qualifying topologies at matched allowances'
    if snapshot['preliminary']:
        row_note += '  ·  preliminary'
    fig.text(.53, 2.80 / new_h, row_note, ha='center', fontsize=10)
    for index, expected in preserved.items():
        assert axis_fingerprint(original_axes[index]) == expected
    for ext in ('pdf', 'png', 'svg'):
        fig.savefig(OUT / f'figure_tasks_and_models_independent.{ext}', dpi=180, facecolor='white')
    plt.close(fig)
    for name, rows in [('matched_allowance_endpoints.csv', endpoints), ('mean_qualifying_curves.csv', curve_rows)]:
        with (OUT / name).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    audit = dict(checks=checks, unchanged_panels=['A', 'B'],
                 unchanged_panel_fingerprints={chr(65 + k): v for k, v in preserved.items() if k < 2},
                 response_cohort=snapshot['cohorts']['full'],
                 response_fingerprints={chr(65 + k): v for k, v in preserved.items() if k >= 6},
                 bootstrap_repetitions=BOOTSTRAPS, bands='Pointwise marginal 95% seed-bootstrap intervals for means',
                 original_figure_sources=base.SOURCES, preliminary=snapshot['preliminary'],
                 note=snapshot['model_note'])
    (OUT / 'figure_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
    numbers = ', '.join(f'{title}: {len(snapshot["matched_seeds"][task])}' for task, _, title in TASKS)
    caption = r'''\textbf{Search performance across tasks and LLM deployments.}
Panels (A--F) show median best loss against charged-evaluation allowance,
with empirical interquartile bands. Panels (C--F) compare the new Full-duplex
and Independent Flash cohorts using completed seed pairs only
(''' + numbers + r'''); the GenAI-Net reference retains its 20 runs.
Panels (A--B) retain the original results. Independent pools numerical-search discoveries and
direct LLM proposals at their supplied rates, deduplicating topologies.
Terminal markers at $T$ report results after pending work has completed,
at unmatched final evaluation counts. Panels (G--J) show the terminal
run winners from the same Full-duplex cohorts as (C--F). Panels (K--N) compare the mean number of
distinct qualifying topologies ($L<0.05$) for Full duplex and Independent,
using the same completed seed pairs and evaluation allowances.
Counts include discoveries subsequently evicted from the live archive.
Shading in (K--N) gives pointwise 95\% seed-bootstrap intervals from
20,000 resamples. These panels stop at the common allowance and exclude
later discoveries. Both communication settings
in (C--F) and (K--N) use the current Flash deployment.
'''
    (OUT / 'caption.tex').write_text(caption)
    (OUT / 'README.txt').write_text(
        'Extended breadth figure: current paired Full/Independent loss in C-F and mean diversity in K-N.\n'
        'A-B retain the original RPA/Logic data. G-J use the terminal winners from the same new Full-duplex runs as C-F.\n'
        'C-F and K-N use the same completed seed pairs from the November Full/Independent campaigns.\n'
        'The GenAI-Net reference in C-F retains its original 20 runs.\n'
        'C-F terminal markers are unmatched final budgets; K-N excludes terminal markers and uses shared allowances only.\n'
        'Completed-seed counts: ' + numbers + '\n'
        'No experiment or original paper figure files are modified.\n\n'
        'Refresh as runs complete:\n'
        '.venv/bin/python paper/biomolecular_full_duplex_rewrite/plot_breadth_independent.py\n'
        'Redraw the saved snapshot:\n'
        '.venv/bin/python paper/biomolecular_full_duplex_rewrite/plot_breadth_independent.py --frozen\n')
    print(json.dumps(audit['checks'], indent=2), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--frozen', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    snapshot = read(OUT / 'convergence_snapshots.json') if args.frozen else freeze()
    if snapshot['model_note'] != MODEL_NOTE:
        snapshot['model_note'] = MODEL_NOTE
        (OUT / 'convergence_snapshots.json').write_text(json.dumps(snapshot, indent=2) + '\n')
    render(snapshot)
