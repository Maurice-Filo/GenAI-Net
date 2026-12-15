"""Render the older 20-pair cohort from pooled original-network robustness.

Uses frozen exact-vector provenance and completed 320-draw outcomes only.
Does not edit manuscript text, old figures, or simulation outputs.
"""
import csv
import gzip
import hashlib
import importlib.util
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from perturbations import passes

GROUPS = ("llm_direct", "llm_fit", "rl_direct", "rl_fit", "ga_rl", "ga_llm", "other", "multiple", "unknown")
LABELS = ("Direct LLM", "LLM + AdaGrad", "RL-sampled", "RL + AdaGrad", "Mutation: RL lineage",
          "Mutation: LLM lineage", "Other search", "Multiple observed paths", "Unresolved provenance")
COLORS = ("#a64e85", "#d08dae", "#168577", "#68b3a1", "#376ab3", "#bc7838", "#898989", "#56516e", "#ce3c49")


def merged_group(paths):
    paths = set(paths)
    return next(iter(paths)) if len(paths) == 1 else "multiple" if paths else "unknown"


ARMS = ['none', 'llm-to-rl', 'rl-to-llm', 'full']
PAPER = Path(__file__).resolve().parent
SOURCE = PAPER/'pooled320'
OUT = PAPER/'pooled320_robustness_figures'
ARM_LABELS = ['Independent', 'Insertion', 'Return', 'Full duplex']


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def write_csv(path, rows):
    with path.open('w') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    OUT.mkdir(exist_ok=True)
    analysis = SOURCE
    inputs = [SOURCE / 'provenance.json.gz', SOURCE / 'selection.json.gz',
              analysis / 'candidate_pooled_outcomes.csv', analysis / 'pooled_run_counts.csv',
              PAPER / 'results_figure_proposal/rpa_integral_screen.csv']
    with gzip.open(inputs[0], 'rt') as f:
        provenance = json.load(f)
    with gzip.open(inputs[1], 'rt') as f:
        selection = json.load(f)
    candidates = {r['candidate']: r for r in csv.DictReader(inputs[2].open())}
    rows = [{k: (v if k == 'arm' else float(v)) for k, v in r.items()}
            for r in csv.DictReader(inputs[3].open())]
    for r in rows:
        r['seed'] = int(r['seed'])
    pooled_passes = passes(SOURCE, 'original20')
    assert set(candidates) == set(pooled_passes)
    assert all(int(r['pooled_passes']) == pooled_passes[k] for k,r in candidates.items())
    by_run = {(r['arm'], r['seed']): r for r in rows}
    assert len(by_run) == 80
    by_member = {(w['arm'], w['seed'], w['candidate']): w for w in provenance}
    assert len(by_member) == len(provenance) == 18283
    structures, counts, union_counts = [], [], []
    for run in selection['runs']:
        arm, seed = run['arm'], run['seed']
        bank = {}
        for m in run['members']:
            w = by_member[arm, seed, m['candidate']]
            assert w['topology_hash'] == m['original_topology']
            routes = set(w['routes'])
            assert bool(routes & {'llm_direct', 'llm_fit', 'ga_llm'}) == m['llm_supported']
            if int(candidates[m['candidate']]['pooled_passes']) >= 288:
                assert w['topology_hash'] not in bank
                bank[w['topology_hash']] = routes
                structures.append(dict(w, group=merged_group(routes)))
        expected = by_run[arm, seed]
        assert len(bank) == expected['robust_originals']
        assert sum(bool(v & {'llm_direct', 'llm_fit', 'ga_llm'}) for v in bank.values()) == expected['llm_supported_robust_originals']
        counter = Counter(merged_group(v) for v in bank.values())
        counts.append(dict(arm=arm, seed=seed, **{g: counter[g] for g in GROUPS}))
    counts.sort(key=lambda r: (ARMS.index(r['arm']), r['seed']))
    for arm in ARMS:
        bank = defaultdict(set)
        for w in structures:
            if w['arm'] == arm:
                bank[w['topology_hash']].update(w['routes'])
        counter = Counter(merged_group(v) for v in bank.values())
        union_counts.append(dict(arm=arm, total=len(bank), **{g: counter[g] for g in GROUPS}))
    means = [dict(arm=arm, total=float(np.mean([r['robust_originals'] for r in rows if r['arm'] == arm])),
                  llm_supported=float(np.mean([r['llm_supported_robust_originals'] for r in rows if r['arm'] == arm])),
                  **{g: float(np.mean([r[g] for r in counts if r['arm'] == arm])) for g in GROUPS})
             for arm in ARMS]
    result = dict(rows=rows, counts=counts, pooled=union_counts, structures=structures,
                  means=means, draws=320, minimum_passes=288, search_seeds=20,
                  provenance='Exact selected original parameter vectors; exclusive per-run route groups; cross-seed unions merge observed routes by topology.')
    write_json(OUT / 'summary.json', result)
    write_csv(OUT / 'route_means.csv', means)
    write_csv(OUT / 'route_counts_by_run.csv', counts)
    write_csv(OUT / 'route_union_counts.csv', union_counts)

    spec = importlib.util.spec_from_file_location('paper_figures', PAPER / 'proposed_results_figures.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.OUT = OUT
    module.style()
    module.portfolios(None, logic_revision=OUT / 'summary.json', screening_path=inputs[4])

    fig, axes = plt.subplots(1, 2, figsize=(10.8, 4.5))
    fig.subplots_adjust(left=.065, right=.99, bottom=.23, top=.91, wspace=.23)
    for ax, data, title, ylabel in zip(
            axes, (means, union_counts),
            ('A  Per-run portfolios', 'B  Union across 20 runs'),
            ('Mean robust original structures per run', 'Distinct robust original structures')):
        bottom = np.zeros(4)
        for group, label, color in zip(GROUPS, LABELS, COLORS):
            values = np.array([r[group] for r in data])
            if not values.any():
                continue
            ax.bar(range(4), values, bottom=bottom, width=.62, color=color,
                   edgecolor='white', linewidth=.35, label=label)
            bottom += values
        np.testing.assert_allclose(bottom, [r['total'] for r in data], atol=1e-12)
        for i, total in enumerate(bottom):
            ax.text(i, total + bottom.max()*.025,
                    f'{total:.2f}' if data is means else f'{total:.0f}', ha='center', fontsize=10)
        ax.set(xticks=range(4), xticklabels=ARM_LABELS, ylabel=ylabel,
               ylim=(0, bottom.max()*1.16))
        module.axes_style(ax, title)
    legend = {}
    for ax in axes:
        handles, labels = ax.get_legend_handles_labels()
        legend.update(zip(labels, handles))
    fig.legend(list(legend.values()), list(legend), loc='lower center',
               bbox_to_anchor=(.53, .005), ncol=3, frameon=False, fontsize=9)
    module.save(fig, 'logic_original_provenance', None)
    write_json(OUT / 'validation.json', dict(
        all_80_run_totals_match=True, all_llm_supported_counts_match=True,
        all_memberships_match_frozen_provenance=True,
        original_networks_only=True, no_new_simulations=True,
        source_hashes={str(p.relative_to(PAPER)): hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs},
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()))
    print(json.dumps(dict(means=means, union_counts=union_counts), indent=2))


if __name__ == '__main__':
    main()
