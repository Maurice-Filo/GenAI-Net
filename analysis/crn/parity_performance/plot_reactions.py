"""Frequent added reactions and best parity network from the frozen 20-run cohort."""
import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from proposed_results_figures import style, axes_style, PURPLE




def side_math(side):
    if side.strip()=='∅':return r'\varnothing'
    terms=[]
    for name,count in Counter(side.strip().split(' + ')).items():
        symbol=r'\mathrm{OUT}' if name=='OUT' else name.split('_')[0]+'_{'+name.split('_')[1]+'}'
        terms.append((str(count) if count>1 else '')+symbol)
    return ' + '.join(terms)


def equation(display,rate=None):
    left,right=display.split(';')[0].strip().split(' ----> ')
    arrow=r'\longrightarrow' if rate is None else r'\overset{'+format(rate,'.6g')+r'}{\longrightarrow}'
    return '$'+side_math(left)+r'\;'+arrow+r'\;'+side_math(right)+'$'


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--refresh',action='store_true');args=parser.parse_args()
    data=extract() if args.refresh else json.loads((HERE/'reaction_network_snapshot.json').read_text())
    style()
    fig,axes=plt.subplots(1,3,figsize=(12.5,4),gridspec_kw={'width_ratios':[1,1.15,1.5]},constrained_layout=True)
    top=data['ranking'][:5];ax=axes[0]
    bars=ax.barh(range(5),[r['count'] for r in top],color=PURPLE,height=.55)
    ax.bar_label(bars,labels=[str(r['count']) for r in top],padding=4,fontsize=9)
    ax.set(yticks=range(5),yticklabels=[equation(r['display']) for r in top],
           xlim=(0,data['denominator']*1.17),xlabel='Qualifying topologies',ylim=(4.6,-.6))
    axes_style(ax,'A  Frequent reactions')
    ax=axes[1];ax.set_axis_off();ax.set_title('B  Best network',loc='left')
    for i,r in enumerate(data['winner_reactions']):
        col,row=divmod(i,6)
        ax.text(.02+col*.50,.9-row*.128,equation(r['display'],r['rate']),
                transform=ax.transAxes,fontsize=11,va='center')
    ax.text(.02,.045,r'$\varnothing\;\overset{u_i}{\longrightarrow}\;X_i,\quad i=1,2,3,4$',
            transform=ax.transAxes,fontsize=11,va='center')
    path=HERE/'qualification_snapshot.json'
    assert hashlib.sha256(path.read_bytes()).hexdigest()==data['source_sha256']
    cohort=json.loads(path.read_text())
    winner=next(r for r in cohort['topologies']
                if r['seed']==data['winner_seed'] and r['candidate_hash']==data['winner']['candidate_hash'])
    assert winner['loss']==data['winner']['loss'] and winner['diagnostics_available']
    responses=sorted(zip(winner['inputs'],winner['targets'],winner['terminal_outputs'],strict=True))
    inputs=np.array([r[0] for r in responses]);targets=np.array([r[1] for r in responses])
    outputs=np.array([r[2] for r in responses])
    assert inputs.shape==(16,4) and np.isin(inputs,[0,1]).all()
    np.testing.assert_array_equal(inputs.sum(axis=1)%2,targets)
    assert np.isfinite(outputs).all() and np.all((2*targets-1)*(outputs-.5)>1e-6)
    ax=axes[2];x=np.arange(16)
    ax.bar(x,outputs,color=PURPLE,width=.7,label='Network')
    ax.hlines(targets,x-.45,x+.45,color='#222222',ls='--',lw=1.3,label='Target',zorder=3)
    ax.set(xticks=x,xticklabels=[''.join(str(int(u)) for u in r) for r in inputs],
           xlabel=r'Input $(u_1,u_2,u_3,u_4)$',ylabel='Terminal output',
           xlim=(-.7,15.7),ylim=(-.04,max(1.22,float(outputs.max())*1.2)))
    ax.tick_params(axis='x',labelrotation=90,labelsize=8)
    ax.legend(frameon=False,fontsize=8,loc='upper right',ncol=2)
    axes_style(ax,'C  Input–output response')
    with (HERE/'best_network_response.csv').open('w') as stream:
        writer=csv.writer(stream);writer.writerow(['u1','u2','u3','u4','target','terminal_output'])
        writer.writerows([*map(int,u),t,y] for u,t,y in responses)
    for ext in ['pdf','png','svg']:fig.savefig(HERE/f'parity_reactions_and_network.{ext}',dpi=180)
    plt.close(fig)
    print(json.dumps(dict(top5=top,winner_seed=data['winner_seed'],loss=data['winner']['loss']),indent=2))


if __name__=='__main__':main()
