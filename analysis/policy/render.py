"""Render the standalone TMLR ablation figure from verified aggregate and paired data."""
import csv
import json

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

ARMS=('with_policy','no_policy')
COLORS={'with_policy':'#943C87','no_policy':'#263663'}
LINES={'with_policy':'-','no_policy':(0,(4.3,2.3))}
INK='#000000'
MUTED='#333333'
RULE='#ced4da'
GRID='#DDE2E6'
def read(path):
    return json.loads(path.read_bytes())
def rows(path):
    with path.open() as f:
        return list(csv.DictReader(f))
def title(ax,letter,words):
    ax.set_title(f'{letter}  {words}', loc='left', pad=7.5, fontsize=9.3,
                 fontweight='normal', color='black')
def textpanel(fig,box):
    ax=fig.add_axes(box);ax.set_xlim(0,1);ax.set_ylim(0,1);ax.axis('off');return ax
def centered(ax,x,y,s,**kw):
    ax.text(x,y,s,ha='center',va='center',**kw)
def num(v):
    return f'{v:,.0f}' if float(v).is_integer() else f'{v:,.1f}'
def pv(v):
    if v<.0001:
        mant,exp=f'{v:.2e}'.split('e')
        return rf'${mant}\,{{\times}}\,10^{{{int(exp)}}}$'
    return f'{v:.3g}'
def draw(outbase):
    summary=read(outbase.parent/'figure_statistics.json'); curves=rows(outbase.parent/'charged_curves.csv')
    threshold=summary['threshold']; budget=summary['common_allowance']
    inference = {row['test']: float(row['p_holm']) for row in rows(outbase.parent/'matched_figure_holm.csv')
                 if row['family'] == 'figure9_plus_policy_endpoints_10'}
    assert len(inference) == 10
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':8.8,'axes.titlesize':10.4,
        'axes.labelsize':9,'axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'black','axes.linewidth':.65,
        'text.color':INK,'axes.labelcolor':INK,'xtick.color':'black','ytick.color':'black',
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none','mathtext.fontset':'dejavusans'})
    fig=plt.figure(figsize=(8.6,5.16),facecolor='white')
    handles = [Line2D([], [], color=COLORS[arm], lw=1.7, ls=LINES[arm]) for arm in ARMS]
    fig.legend(handles, ['Full duplex', 'Full duplex, no learned policy'], ncol=2,
               loc='upper center', bbox_to_anchor=(.5, .99), frameon=False,
               fontsize=8.3, handlelength=2, columnspacing=2)
    for ix,(key,heading,ylabel) in enumerate([('best_loss','Best-loss convergence','Best loss'),
                                             ('qualifying_topologies','Structural discoveries','Distinct qualifying topologies')]):
        left, width = [(.077, .234), (.397, .244)][ix]
        ax=fig.add_axes([left,.604,width,.254])
        title(ax,'AB'[ix],heading)
        for arm in ARMS:
            data=[v for v in curves if v['arm']==arm and v['metric']==key]
            x=np.array([int(v['allowance']) for v in data])/1000
            lo,med,hi=([float(v[k]) for v in data] for k in ('q25','median','q75'))
            col=COLORS[arm]
            ax.fill_between(x,lo,hi,step='post',lw=0,color=col,alpha=.14 if arm=='with_policy' else .09)
            ax.step(x,med,where='post',color=col,ls=LINES[arm],lw=1.7)
            ax.plot(x[-1],med[-1],marker='o' if arm=='with_policy' else 'D',ms=4,mec=col,
                mfc=col if arm=='with_policy' else 'white',clip_on=False)
        ax.set(xlim=(0,budget/1000+1),xticks=[0,50,100,budget/1000],
               xticklabels=['0','50','100','138.1'],xlabel='Charged evaluations (thousands)',ylabel=ylabel)
        ax.set_axisbelow(True);ax.grid(axis='y',color=GRID,lw=.6);ax.tick_params(length=3,width=.7,labelsize=8.4)
        if ix==0:
            ax.set_yscale('log');ax.set_ylim(.003,.32);ax.set_yticks([.005,.01,.02,.05,.1,.2])
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
            ax.text(.97,.94,'Median at 138,145 evaluations',transform=ax.transAxes,ha='right',va='top',fontsize=7.9,color=MUTED)
            for j,a in enumerate(ARMS):
                ax.text(.97,.835-.105*j,f"{'Full duplex' if j==0 else 'No learned policy'}   {summary['matched_loss'][a]:.5f}",
                    transform=ax.transAxes,ha='right',va='top',color=COLORS[a],fontsize=8.1)
        else:
            ax.set_ylim(0,None);ax.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
    cut=fig.add_axes([.731,.604,.247,.254])
    title(cut,'C','Discoveries by loss threshold')
    strict=rows(outbase.parent/'cutoff_curves.csv')
    for arm in ARMS:
        data=[r for r in strict if r['arm']==arm and r['endpoint']=='matched']
        x=[float(r['cutoff']) for r in data]
        lo,med,hi=([float(r[k]) for r in data] for k in ('q25','median','q75'))
        col=COLORS[arm]
        cut.fill_between(x,lo,hi,color=col,alpha=.14 if arm=='with_policy' else .09,lw=0)
        cut.plot(x,med,color=col,ls=LINES[arm],lw=1.7)
        cut.plot(x[-1],med[-1],marker='o' if arm=='with_policy' else 'D',ms=4,mec=col,
                 mfc=col if arm=='with_policy' else 'white')
    cut.set(xlim=(.003,.0435),ylim=(0,None),xticks=[.01,.02,.03,threshold],xticklabels=['0.01','0.02','0.03','0.0427'],
            xlabel='Loss threshold',ylabel='Distinct topologies')
    cut.text(.04,.93,'Common allowance (138,145)',transform=cut.transAxes,va='top',fontsize=8,color=MUTED)
    med01=[float(r['median']) for r in strict if r['endpoint']=='matched' and float(r['cutoff'])==.01]
    if len(med01)==2 and med01[0]==med01[1]:
        cut.text(.04,.80,rf'Both medians are {med01[0]:g} at $L<0.01$',transform=cut.transAxes,va='top',fontsize=8,color=MUTED)
    cut.yaxis.set_major_locator(MaxNLocator(nbins=5,integer=True));cut.set_axisbelow(True)
    cut.grid(axis='y',color=GRID,lw=.6);cut.tick_params(length=3,width=.7,labelsize=8.4)
    # Use identical seed resamples for bar whiskers and for the paired differences.
    source = rows(outbase.parent/'endpoints_per_seed.csv')
    by_arm = {arm: sorted((r for r in source if r['arm'] == arm), key=lambda r: int(r['seed']))
              for arm in ARMS}
    for runs in by_arm.values():
        assert [int(r['seed']) for r in runs] == list(range(1001, 1051))
        assert all(int(r['common_allowance']) == budget for r in runs)
    boot = np.random.default_rng(2026110200).integers(0, 50, (20000, 50))
    jitter = np.random.default_rng(42).uniform(-.17, .17, 50)
    panels = [
        (.077, .234, 'D', 'Qualifying topologies', 'matched_qualified', 'matched_qualified',
         'matched_qualifying', [0, 100, 200, 300]),
        (.397, .244, 'E', 'Robust topologies', 'robust_matched', 'robust_matched',
         'matched_robust', [0, 5, 10, 15, 20, 25]),
    ]
    for left, width, letter, heading, field, summary_key, test, ticks in panels:
        ax = fig.add_axes([left, .115, width, .272])
        title(ax, letter, heading)
        values = {arm: np.array([int(r[field]) for r in by_arm[arm]]) for arm in ARMS}
        means = {arm: values[arm].mean() for arm in ARMS}
        np.testing.assert_allclose(list(means.values()), summary[summary_key]['means'])
        paired_ci = np.quantile((values['with_policy']-values['no_policy'])[boot].mean(axis=1), [.025, .975])
        np.testing.assert_allclose(paired_ci, summary[summary_key]['ci95'])
        # Figure 6 puts the ablation on the left and uses the ratio of the bar means.
        for x, arm in enumerate(('no_policy', 'with_policy')):
            v, color = values[arm], COLORS[arm]
            low, high = np.quantile(v[boot].mean(axis=1), [.025, .975])
            avg = means[arm]
            ax.bar(x, avg, width=.6, color=color, alpha=.20, edgecolor=color, linewidth=.8)
            ax.scatter(x+jitter, v, s=10, color=color, alpha=.75,
                       edgecolors='white', linewidths=.25, zorder=3)
            ax.errorbar(x, avg, yerr=[[avg-low], [high-avg]], fmt='none',
                        color=color, capsize=3.2, lw=1.3, zorder=4)
        peak = max(v.max() for v in values.values())
        for x, arm in enumerate(('no_policy', 'with_policy')):
            ax.text(x-.21, means[arm]+peak*.026, f'{means[arm]:.2f}', ha='right',
                    va='bottom', fontsize=7.4, color=COLORS[arm])
        bracket = peak * 1.07
        ax.plot([0, 0, 1, 1], [bracket-peak*.035, bracket, bracket, bracket-peak*.035],
                color='#51565C', lw=.85)
        ratio = means['with_policy'] / means['no_policy']
        ax.text(.5, bracket+peak*.025, f'{ratio:.2f}×', ha='center', va='bottom',
                fontsize=9, color=COLORS['with_policy'], fontweight='bold')
        ax.text(.5, bracket+peak*.205, f'Holm-10 $p$ = {pv(inference[test])}',
                ha='center', va='bottom', fontsize=7.65)
        ax.set(xlim=(-.55, 1.55), ylim=(-peak*.015, peak*1.44), yticks=ticks,
               xticks=[0, 1], xticklabels=['No learned policy', 'Full duplex'],
               ylabel=f'{heading} per run')
        ax.set_axisbelow(True)
        ax.grid(axis='y', color=GRID, lw=.55)
        ax.tick_params(length=3, width=.7, labelsize=8)
        ax.tick_params(axis='x', length=0, pad=4)

    tab = textpanel(fig, [.697, .241, .290, .159])
    title(tab, 'F', 'Qualifying counts and paired gains')
    stats = summary['matched_qualified']
    pooled = summary['unique']['matched']
    xleft, xright = .565, .865
    tab.text(.01, .91, f'$L < {threshold:.4f}$', va='center', fontsize=8.0)
    for x, label, arm in [(xleft, 'No policy', 'no_policy'), (xright, 'Full duplex', 'with_policy')]:
        centered(tab, x, .91, label, fontsize=8.0, color=COLORS[arm], fontweight='bold')
    tab.hlines(.79, 0, 1, color=RULE, lw=.7)
    table_rows = [
        ('Median per run', [num(v) for v in stats['medians'][::-1]]),
        ('Seed wins', [stats['signs'][2], stats['signs'][0]]),
        ('Pooled unique', [f"{pooled[arm]:,}" for arm in ('no_policy', 'with_policy')]),
        ('Exclusive', [f"{pooled[arm]-pooled['shared']:,}" for arm in ('no_policy', 'with_policy')]),
    ]
    for y, (label, entries) in zip([.67, .48, .29, .10], table_rows):
        tab.text(.01, y, label, va='center', fontsize=8.1)
        for x, val in zip((xleft, xright), entries):
            centered(tab, x, y, str(val), fontsize=8.15)
    tab.hlines(.005, 0, 1, color=RULE, lw=.7)

    # Two linear axes keep each interval legible in its original units.
    fig.text(.700, .219, 'Mean paired gain per run', ha='left', va='top', fontsize=8.2)
    for left, label, key, xmax in [
        (.704, 'Qualifying', 'matched_qualified', 180),
        (.864, 'Robust', 'robust_matched', 6),
    ]:
        result = summary[key]
        gain = result['mean_difference']
        lo, hi = result['ci95']
        ax = fig.add_axes([left, .081, .109, .050])
        ax.set(xlim=(0, xmax), ylim=(0, 1), xticks=[0, xmax], yticks=[])
        ax.spines['left'].set_visible(False)
        ax.spines['bottom'].set_color('#737980')
        ax.tick_params(axis='x', length=2.4, width=.55, pad=1.5, labelsize=7)
        ax.errorbar(gain, .48, xerr=[[gain-lo], [hi-gain]], fmt='D', ms=3.5, lw=1.3,
                    color=COLORS['with_policy'], capsize=2.5, markeredgewidth=.8)
        ax.text(.5, 1.80, f'{label}  +{gain:.2f}', transform=ax.transAxes,
                ha='center', va='center', fontsize=7.6)
        ax.text(.5, 1.16, f'[{lo:.2f}, {hi:.2f}]', transform=ax.transAxes,
                ha='center', va='center', fontsize=7.4)
    for ext in ('pdf','png'):
        fig.savefig(f'{outbase}.{ext}',dpi=220,facecolor='white')
    plt.close(fig)
