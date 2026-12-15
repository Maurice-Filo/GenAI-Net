"""Replay Figures 17 and 18 from the per-run completion ledgers."""
import csv
import json
import math
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

LABELS = {"full": "Full duplex", "none": "Independent SGA + numerical",
          "llm-to-rl": "Insertion only", "rl-to-llm": "Return only",
          "full-no-eil": "Full duplex (EIL = 0)"}
COLORS = {"full": "#943c87", "none": "#737980", "llm-to-rl": "#bc7838",
          "rl-to-llm": "#376ab3", "full-no-eil": "#348663"}
SEEDS = range(2001, 2011)
MODES = {17: ('none', 'llm-to-rl', 'rl-to-llm', 'full'), 18: ('full', 'full-no-eil')}
POINTS = np.unique(np.r_[np.linspace(0, .2, 801), .01, .05])

OUT = Path('immediate')


def read(path):
    return json.loads(path.read_bytes())


def write_csv(name, entries):
    with (OUT/name).open('w', newline='') as stream:
        writer = csv.DictWriter(stream, entries[0].keys())
        writer.writeheader()
        writer.writerows(entries)


def ledger(record, allowances):
    """Accumulate the best loss for each topology at both applicable cutoffs."""
    best, saved = {}, {}
    charges, losses, counts = [], [], []
    pending = sorted(set(allowances))
    qualifying, running_loss = 0, math.inf
    for cost, key, loss in record['events']:
        if (charges and cost < charges[-1]) or cost > record['charge']:
            raise ValueError('Invalid evaluation counter')
        # Include every completion at the cutoff before taking a snapshot.
        while pending and pending[0] < cost:
            saved[pending.pop(0)] = np.sort(list(best.values()))
        # Repeated or failed trials still advance the charged evaluation clock.
        if key is not None:
            if not math.isfinite(loss) or loss < 0:
                raise ValueError('Invalid completed evaluation')
            prev = best.get(key, math.inf)
            best[key] = min(prev, loss)
            qualifying += int(prev >= .05 and loss < .05)
            running_loss = min(running_loss, loss)
        charges.append(cost)
        losses.append(running_loss)
        counts.append(qualifying)
    for budget in pending:
        saved[budget] = np.sort(list(best.values()))
    return np.array(charges), np.array(losses), np.array(counts), saved


def panel(axes, groups, grid, budget, fig_no):
    for mode, (loss, distribution, count) in groups.items():
        for ax, x, values in zip(axes, (grid/1000, POINTS, grid/1000), (loss, distribution, count)):
            lo, med, hi = np.quantile(values, [.25,.50,.75], axis=0)
            ax.fill_between(x, lo, hi, step='post', color=COLORS[mode], alpha=.12, linewidth=0)
            ax.step(x, med, where='post', color=COLORS[mode], lw=1.6)
        axes[1].plot(.05, np.median(count[:,-1]), 'o', ms=3.6, color=COLORS[mode])
    axes[0].set(yscale='log', ylabel='Best loss')
    axes[0].axhline(.05, color='#333333', ls='--', lw=.8)
    axes[1].set(xlim=(0,.201), xlabel='Loss threshold', ylabel='Distinct topologies', ylim=(0,None))
    axes[1].set_yscale('symlog', linthresh=1, linscale=.6)
    axes[1].set_xticks([.01,.05,.1,.15,.2], ['.01','.05','.10','.15','.20'])
    axes[1].axvspan(0, .05, color='#6ca474', alpha=.08, linewidth=0, zorder=0)
    axes[1].axvline(.05, color='#333333', ls='--', lw=.8)
    axes[2].set(ylabel=r'Qualifying topologies ($L<0.05$)', ylim=(0,None))
    for ax in (axes[0], axes[2]):
        ax.set(xlim=(0,budget/1000), xlabel='Charged evaluations (thousands)')
        ax.set_xticks([0,250,500,750,budget/1000], ['0','250','500','750',f'{budget/1000:,.0f}'])
    for ax, heading in zip(axes, ['A  Best-loss convergence', 'B  Diversity by loss threshold', 'C  Qualifying discoveries']):
        ax.set_title(heading, loc='left', pad=6, fontsize=10)
        ax.grid(axis='y', color='#DDE2E6', lw=.55)
        ax.set_axisbelow(True)
        ax.tick_params(labelsize=8.5)
    labels = LABELS if fig_no==17 else {'full':'Full duplex (EIL = 0.1)', 'full-no-eil':'Full duplex (EIL = 0)'}
    handles = [Line2D([], [], color=COLORS[m], lw=1.8, label=labels[m]) for m in groups]
    handles.append(Line2D([], [], color='#333333', ls='--', lw=.8, label=r'Qualification ($L=0.05$)'))
    return handles


def main():
    runs = {}
    for p in OUT.glob('*.json'):
        if p.name == 'matched-summary.json':
            continue
        record = read(p)
        key = (record['arm'], record['seed'])
        if key in runs:
            raise ValueError(f'Duplicate run {key}')
        runs[key] = record
    if set(runs) != {(m, s) for modes in MODES.values() for m in modes for s in SEEDS}:
        raise ValueError('Incomplete immediate-refinement cohort')
    charges = {k: v['charge'] for k, v in runs.items()}
    budgets = {f:min(charges[m,s] for m in modes for s in SEEDS) for f,modes in MODES.items()}
    ledgers = {(m,s):ledger(record, [budgets[f] for f,modes in MODES.items() if m in modes])
               for (m,s),record in runs.items()}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9.3,'pdf.fonttype':42,
                         'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.65})
    summaries, per_run = {}, []
    for f,modes in MODES.items():
        budget = budgets[f]
        start = max(cost[np.flatnonzero(np.isfinite(loss))[0]] for (m,s),(cost,loss,*_) in ledgers.items() if m in modes)
        grid = np.unique(np.rint(np.linspace(start,budget,2001)).astype(int))
        groups, summary = {}, {}
        for m in modes:
            los, dist, cnt = [], [], []
            for seed in SEEDS:
                cost, best, counts, saved = ledgers[m,seed]
                ix=np.searchsorted(cost, grid, side='right')-1
                assert np.all(ix>=0)
                spectrum = saved[budget]
                row = np.searchsorted(spectrum, POINTS, side='left')
                assert spectrum[0] == best[ix[-1]] and row[POINTS==.05].item() == counts[ix[-1]]
                los.append(best[ix]); cnt.append(counts[ix]); dist.append(row)
                per_run.append(dict(figure=f,mode=m,seed=seed,common_allowance=budget,
                                    last_cost=int(cost[ix[-1]]),final_cost=charges[m,seed],
                                    best_loss=best[ix[-1]],count_lt_001=int((spectrum<.01).sum()),
                                    count_lt_005=int((spectrum<.05).sum()),final_best=best[-1],final_count=counts[-1]))
            loss, distribution, count = map(np.asarray,(los,dist,cnt))
            groups[m]=(loss,distribution,count)
            summary[m] = dict(best_loss=float(np.median(loss[:,-1])),count_lt_001=float(np.median(distribution[:,POINTS==.01])),
                              count_lt_005=float(np.median(count[:,-1])),
                              first_grid_median_below_006=next((int(x) for x,y in zip(grid,np.median(loss,axis=0)) if y<.006),None))
        summaries[f] = {'common_allowance':budget,'seeds':list(SEEDS),'arms':summary}
        fig,axes = plt.subplots(1,3,figsize=(10.8,3.0))
        fig.subplots_adjust(left=.066,right=.985,bottom=.18,top=.74,wspace=.36)
        handles = panel(axes,groups,grid,budget,f)
        fig.legend(handles=handles,loc='upper center',bbox_to_anchor=(.51,.985),ncol=len(handles),frameon=False,fontsize=8.7)
        fig.savefig(OUT/f'figure-{f}.pdf', dpi=185, facecolor='white')
        plt.close(fig)
    write_csv('matched-per-seed.csv', per_run)
    (OUT/'matched-summary.json').write_text(json.dumps(summaries,indent=2)+'\n')


if __name__ == '__main__':
    main()
