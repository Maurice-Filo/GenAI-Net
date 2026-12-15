"""Draw an epoch-based companion using the allowance figure's frozen seed pairs.

No campaign refresh or edits to the allowance-based artifacts are performed.
Logged epochs 0--99 denote completed epochs 1--100; the final drain is T.
"""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import plot_breadth_independent as shared

OUT = shared.OUT / 'epochs'
GRID = np.arange(1, 101)


def series(run, key):
    values = np.asarray(run[key], dtype=float)
    expected = 100 if run['arm'] == 'original' else 101
    assert len(values) == expected
    assert np.isfinite(values).all()
    if 'epoch' in run:
        np.testing.assert_array_equal(run['epoch'][:100], GRID)
    if 'post_training_drain' in run:
        assert run['post_training_drain'] == [False] * 100 + [True]
    if key == 'loss':
        assert (values > 0).all() and (np.diff(values) <= 1e-12).all()
    else:
        assert (values >= 0).all() and (np.diff(values) >= 0).all()
    return values[:100], values[-1]


def epoch_axis(ax):
    ax.axvline(105, color='#AAAAAA', ls=':', lw=.7)
    ax.set(xlim=(0, 124), xticks=[0, 25, 50, 75, 100, 115],
           xticklabels=['0', '25', '50', '75', '100', 'T'])
    ax.set_xlabel('Completed epochs', fontsize=9)


def marker(ax, summary, color, index, total):
    low, center, high = summary
    ax.errorbar(115 + (index - (total - 1) / 2) * 2.5, center,
                yerr=[[max(0, center - low)], [max(0, high - center)]],
                fmt='o', ms=3.4, lw=1, color=color, zorder=5)


def loss_panel(ax, groups, title, rows, task, small=False):
    ax.clear()
    for index, (arm, group, color, ls) in enumerate(groups):
        values, terminal = zip(*(series(r, 'loss') for r in group))
        low, median, high = np.quantile(values, [.25, .5, .75], axis=0)
        final = np.quantile(terminal, [.25, .5, .75])
        ax.step(GRID, median, where='post', color=color, ls=ls, lw=1.7)
        ax.fill_between(GRID, low, high, step='post', color=color, alpha=.11, lw=0)
        marker(ax, final, color, index, len(groups))
        rows.extend(dict(task=task, arm=arm, n=len(group), epoch=int(e),
                         stage='epoch', median=float(m), q25=float(l), q75=float(h))
                    for e, l, m, h in zip(GRID, low, median, high))
        rows.append(dict(task=task, arm=arm, n=len(group), epoch=100,
                         stage='terminal', median=float(final[1]),
                         q25=float(final[0]), q75=float(final[2])))
    ax.set_yscale('log')
    epoch_axis(ax)
    shared.base.axes_style(ax, title)
    if small:
        ax.tick_params(labelsize=8)




if __name__ == '__main__':
    main()
