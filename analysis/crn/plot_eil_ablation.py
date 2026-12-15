"""Read-only, paired Logic EIL ablation analysis; plots and review text are separate.
Run from the repository root with .venv/bin/python. No simulations or model calls.
"""
import csv
import gzip
import hashlib
import json
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
from scipy.stats import rankdata

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))


from proposed_results_figures import style, axes_style

ROOT = Path('campaign/logic-flash-full-eil0-20seed-20261012-r2')
OUT = HERE / 'eil_ablation'
CATALOG = Path('campaign/logic5-portfolio-diagnostics-order-fallback-20260924/selection.json.gz')
COLORS = {'eil': '#943C87', 'zero': '#737980'}
LABELS = {'eil': 'Full duplex', 'zero': 'Full duplex, EIL = 0'}

def read(p):
    return json.loads(p.read_text())

def lines(p):
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def lines_or_json(p):
    return read(p)

def write_csv(name, rows):
    with (OUT/name).open('w') as f:
        w=csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader();w.writerows(rows)

def exact_pratt_p(a, b):
    # Exact paired sign permutation of Pratt signed ranks, including tied ranks.
    d = np.asarray(a)-np.asarray(b)
    ranks = np.rint(2*rankdata(abs(d))).astype(int)
    nonzero = ranks[d != 0]
    if not len(nonzero):
        return 1.0
    counts = np.zeros(int(nonzero.sum())+1, dtype=np.int64)
    counts[0] = 1
    for rank in nonzero:
        counts[rank:] += counts[:-rank].copy()
    positive = int(ranks[d > 0].sum())
    tail = min(positive, int(nonzero.sum())-positive)
    return min(1.0, 2*int(counts[:tail+1].sum())/2**len(nonzero))


def summarize(endpoints):
    summary={}
    for key in ['loss','qualified','categories','evaluations','merged','common_loss']:
        a=np.array([r[key] for r in endpoints if r['arm']=='eil']);b=np.array([r[key] for r in endpoints if r['arm']=='zero'])
        summary[key]={arm:dict(mean=float(v.mean()), median=float(np.median(v)), min=float(v.min()),max=float(v.max())) for arm,v in [('eil',a),('zero',b)]}
        rng=np.random.default_rng(20261013);idx=rng.integers(0,20,(20000,20))
        d=a-b
        summary[key]['paired_mean_difference_ci95']=np.quantile(d[idx].mean(axis=1),[.025,.975]).tolist()
        summary[key]['eil_lower']=int(sum(a<b));summary[key]['eil_higher']=int(sum(a>b))
        if key in ['loss','qualified','categories']:
            summary[key]['paired_wilcoxon_p']=exact_pratt_p(a,b)
    # Holm correction across the three displayed final endpoints.
    tests=sorted((summary[k]['paired_wilcoxon_p'],k) for k in ['loss','qualified','categories'])
    bound=0
    for i,(p,k) in enumerate(tests):
        bound=max(bound,min(1,(3-i)*p));summary[k]['holm_p']=bound
    return summary

def save(fig,name):
    for ext in ['pdf','svg','png']:
        fig.savefig(OUT/f'{name}.{ext}',dpi=200,facecolor='white')
    plt.close(fig)

def plot(endpoints,curves,members,*,supplementary=True):
    style()
    fig,panels=plt.subplots(2,3,figsize=(10.8,6.65),gridspec_kw={'width_ratios':[1.1,1.1,.9]})
    fig.subplots_adjust(left=.075,right=.985,bottom=.10,top=.90,wspace=.40,hspace=.57)
    axes=panels[0]
    x=np.arange(1,101)
    for i,arm in enumerate(['eil','zero']):
        color=COLORS[arm];rows=[r for r in endpoints if r['arm']==arm]
        for ax,key,curvekey in [(axes[0],'loss','loss'),(axes[1],'qualified','qualified')]:
            a=np.array([[v[curvekey] for v in curves if v['arm']==arm and v['seed']==seed] for seed in range(1,21)])
            lo,med,hi=np.quantile(a,[.25,.5,.75],axis=0)
            ax.step(x,med,where='post',color=color,lw=1.8)
            ax.fill_between(x,lo,hi,step='post',color=color,alpha=.12,lw=0)
            low,mid,high=np.quantile([v[key] for v in rows],[.25,.5,.75])
            ax.errorbar(108+(i-.5)*2,mid,yerr=[[mid-low],[high-mid]],fmt='o',color=color,ms=4,capsize=2,lw=1.2)
        values=np.array([v['categories'] for v in rows]);idx=np.random.default_rng(20261013).integers(0,20,(20000,20))
        low,high=np.quantile(values[idx].mean(axis=1),[.025,.975])
        bar_x = 1-i  # Ablation first, full system second.
        axes[2].bar(bar_x,values.mean(),width=.6,color=color,alpha=.2,edgecolor=color,linewidth=.8)
        jitter=np.random.default_rng(42).uniform(-.17,.17,20)
        axes[2].scatter(bar_x+jitter,values,s=18,color=color,alpha=.75,linewidths=.3,edgecolors='white',zorder=3)
        axes[2].errorbar(bar_x,values.mean(),yerr=[[values.mean()-low],[high-values.mean()]],fmt='none',color=color,capsize=4,lw=1.5,zorder=4)
    for ax in axes[:2]:
        ax.set(xlim=(0,114),xticks=[0,25,50,75,100,108],xticklabels=['0','25','50','75','100','T'],xlabel='Completed epochs')
        ax.tick_params(axis='x',labelsize=8)
    axes[0].set(yscale='log',ylabel='Best loss')
    axes[1].set(ylabel='Cumulative qualifying topologies',ylim=(0,None))
    ratios = {key: np.mean([r[key] for r in endpoints if r['arm']=='eil']) /
              np.mean([r[key] for r in endpoints if r['arm']=='zero'])
              for key in ['qualified','categories']}
    lower, upper = [np.mean([r['qualified'] for r in endpoints if r['arm']==arm])
                    for arm in ['zero','eil']]
    axes[1].plot([114,116,116,114],[lower,lower,upper,upper],color='#51565C',lw=.9)
    axes[1].text(119,(lower+upper)/2,f"{ratios['qualified']:.1f}×",
                 ha='left',va='center',color=COLORS['eil'],fontsize=10,fontweight='bold')
    axes[1].set_xlim(0,132)
    bracket_y = max(r['categories'] for r in endpoints)+3
    axes[2].plot([0,0,1,1],[bracket_y-1,bracket_y,bracket_y,bracket_y-1],
                 color='#51565C',lw=.9)
    axes[2].text(.5,bracket_y+1,f"{ratios['categories']:g}×",ha='center',va='bottom',
                 color=COLORS['eil'],fontsize=10,fontweight='bold')
    axes[2].set(xticks=[0,1],xticklabels=['EIL = 0','Full duplex'],
                ylabel='Qualifying categories',ylim=(0,bracket_y+7))
    for ax,title in zip(axes,['A  Convergence','B  Structural discoveries','C  Category coverage']):
        axes_style(ax,title)
        for spine in ax.spines.values():spine.set_linewidth(.7)

    # Matched-allowance histories use the last complete checkpoint at or below
    # each allowance. The separate T markers use the full terminal endpoints.
    cap=min(r['evaluations'] for r in endpoints)//1000*1000
    histories={}; matched=[]
    for endpoint in endpoints:
        arm,seed=endpoint['arm'],endpoint['seed']
        rs=sorted([r for r in curves if r['arm']==arm and r['seed']==seed],
                  key=lambda r:r['completed_epochs'])
        bank=[r for r in members if r['arm']==arm and r['seed']==seed]
        assert [r['completed_epochs'] for r in rs] == list(range(1,101))
        assert len(bank)==endpoint['qualified']
        assert len({r['reaction_ids'] for r in bank})==len(bank)
        assert len({r['category'] for r in bank})==endpoint['categories']
        counts=[]
        for r in rs:
            seen=[t for t in bank if t['first_recorded_epoch']<r['completed_epochs']]
            assert len(seen)==r['qualified'],(arm,seed,r['completed_epochs'])
            counts.append(len({t['category'] for t in seen}))
        costs=np.array([r['evaluations'] for r in rs])
        assert np.all(np.diff(costs)>=0) and costs[0]<=cap<=endpoint['evaluations']
        history=dict(cost=costs,loss=np.array([r['loss'] for r in rs]),
                     qualified=np.array([r['qualified'] for r in rs]),categories=np.array(counts))
        histories[arm,seed]=history
        index=np.searchsorted(costs,cap,side='right')-1
        assert np.isclose(history['loss'][index],endpoint['common_loss'])
        matched.append(dict(arm=arm,seed=seed,allowance=cap,
            recorded_evaluations=int(costs[index]),completed_epochs=rs[index]['completed_epochs'],
            **{key:float(history[key][index]) for key in ('loss','qualified','categories')}))
    start=max(h['cost'][0] for h in histories.values())
    grid=np.unique(np.concatenate(([start,cap],*[h['cost'][(h['cost']>=start)&(h['cost']<=cap)] for h in histories.values()])))
    terminal_x=cap/1000+10
    for ax,key,title,ylabel in zip(panels[1],['loss','qualified','categories'],
            ['D  Convergence','E  Structural discoveries','F  Category coverage'],
            ['Best loss','Cumulative qualifying topologies','Qualifying categories']):
        for i,arm in enumerate(COLORS):
            matrix=np.array([histories[arm,seed][key][np.searchsorted(histories[arm,seed]['cost'],grid,side='right')-1]
                             for seed in range(1,21)])
            low,mid,high=np.quantile(matrix,[.25,.5,.75],axis=0)
            ax.step(grid/1000,mid,where='post',color=COLORS[arm],lw=1.8)
            ax.fill_between(grid/1000,low,high,step='post',color=COLORS[arm],alpha=.12,lw=0)
            low,mid,high=np.quantile([r[key] for r in endpoints if r['arm']==arm],[.25,.5,.75])
            ax.errorbar(terminal_x+(i-.5)*2,mid,yerr=[[mid-low],[high-mid]],
                        fmt='o',color=COLORS[arm],ms=4,capsize=2,lw=1.2)
        ax.set(xlim=(0,terminal_x+6),xticks=[0,40,80,120,terminal_x],
               xticklabels=['0','40','80','120','T'],
               xlabel='Charged evaluations (thousands)',ylabel=ylabel)
        ax.tick_params(axis='x',labelsize=8)
        if key=='loss':ax.set_yscale('log')
        else:ax.set_ylim(bottom=0)
        axes_style(ax,title)
        for spine in ax.spines.values():spine.set_linewidth(.7)
    # Use the same vertical scale for corresponding quantities in both rows.
    for column in (0,1):
        pair=panels[:,column]
        limits=[ax.get_ylim() for ax in pair]
        for ax in pair:ax.set_ylim(min(v[0] for v in limits),max(v[1] for v in limits))
    panels[1,2].set_ylim(axes[2].get_ylim())
    fig.legend([Line2D([],[],color=COLORS[a],lw=2) for a in COLORS],[LABELS[a] for a in COLORS],loc='upper center',bbox_to_anchor=(.5,1),ncol=2,frameon=False)
    save(fig,'eil_ablation')
    write_csv('figure6_common_allowance_endpoints.csv',matched)
    (OUT/'figure6_provenance.json').write_text(json.dumps({
        'source_hashes':{name:sha(OUT/name) for name in ('curves.csv','endpoints.csv','topology_membership.csv')},
        'common_allowance':int(cap),'matched_seeds_per_arm':20,
        'curves':'Latest recorded checkpoint at or below each charged allowance; no interpolation of per-run counts.',
        'terminal':'T uses each run\'s final endpoint after draining, at its own total expenditure; it is not an equal-allowance comparison.',
        'quartiles':'numpy.quantile with the default linear method, matching the original Figure 6.',
        'new_simulations':0,'new_model_requests':0,
    },indent=2)+'\n')
    if not supplementary:return
    # SI: same best-loss trajectories aligned to the largest common allowance.
    cap=min(r['evaluations'] for r in endpoints)//1000*1000
    grid=np.linspace(0,cap,301)
    fig,ax=plt.subplots(figsize=(5.6,3.4));fig.subplots_adjust(left=.15,right=.97,bottom=.19,top=.9)
    for arm in COLORS:
        ys=[]
        for seed in range(1,21):
            rs=[r for r in curves if r['arm']==arm and r['seed']==seed]
            costs=np.array([r['evaluations'] for r in rs]);loss=np.array([r['loss'] for r in rs]);ix=np.searchsorted(costs,grid,side='right')-1
            ys.append(np.where(ix>=0,loss[np.maximum(ix,0)],np.nan))
        a=np.array(ys);mask=np.all(np.isfinite(a),axis=0);lo,med,hi=np.quantile(a[:,mask],[.25,.5,.75],axis=0)
        ax.step(grid[mask]/1000,med,where='post',color=COLORS[arm],lw=1.8,label=LABELS[arm]);ax.fill_between(grid[mask]/1000,lo,hi,step='post',color=COLORS[arm],alpha=.12,lw=0)
    ax.set(yscale='log',xlabel='Charged evaluations (thousands)',ylabel='Best loss',xlim=(0,cap/1000));axes_style(ax,'Logic: common simulation allowance');ax.legend(frameon=False,fontsize=9)
    save(fig,'eil_ablation_common_allowance')

def main():
    OUT.mkdir(exist_ok=True)
    if '--cached' in sys.argv:
        # Regenerate only the main figure from the existing audited CSV files.
        integers={'seed','completed_epochs','qualified','categories','evaluations',
                  'merged','common_allowance','first_recorded_epoch'}
        def cached(name):
            with (OUT/name).open() as stream:rows=list(csv.DictReader(stream))
            return [{key:int(value) if key in integers else float(value) if key in {'loss','common_loss'} else value
                     for key,value in row.items()} for row in rows]
        plot(cached('endpoints.csv'),cached('curves.csv'),cached('topology_membership.csv'),supplementary=False)
        print('Saved expanded Figure 6 with common-allowance panels and terminal T markers:',OUT/'eil_ablation.pdf')
        return
    jobs=read(ROOT/'plan.json')['jobs']
    assert [j['seed'] for j in jobs]==list(range(1,21))
    for j in jobs:
        a=read(Path(j['reference'])/'manifest.json');b=read(Path(j['output'])/'manifest.json')
        assert {k:(a['config'].get(k),b['config'].get(k)) for k in a['config'].keys()|b['config'].keys() if a['config'].get(k)!=b['config'].get(k)}=={'imitation_weight':(.1,0.)}
        for k in ['task_config','julia_recipe','model','system_prompt_sha256','task_prompt_sha256','search_workers','optimization_workers','llm_every','llm_candidates','llm_timeout','policy']:
            assert a[k]==b[k],k
    with gzip.open(CATALOG,'rt') as f:catalog=json.load(f)['catalog']
    library={int(k):Reaction(v['structure']) for k,v in catalog.items()}
    with ThreadPoolExecutor(max_workers=4) as pool:
        data=list(pool.map(extract,[(j,arm,library) for arm in ['eil','zero'] for j in jobs]))
    endpoints=[v[0] for v in data];curves=[r for v in data for r in v[1]];members=[r for v in data for r in v[2]]
    cap=min(r['evaluations'] for r in endpoints)//1000*1000
    for row in endpoints:
        eligible=[v for v in curves if v['arm']==row['arm'] and v['seed']==row['seed'] and v['evaluations']<=cap]
        row['common_loss']=eligible[-1]['loss'];row['common_allowance']=cap
    write_csv('endpoints.csv',endpoints);write_csv('curves.csv',curves);write_csv('topology_membership.csv',members)
    (OUT/'audit.json').write_text(json.dumps({'source':str(ROOT),'catalog_sha256':sha(CATALOG),'paired_config_check':'Only imitation_weight differs; task, prompts, model, worker settings and policy match','epoch_mapping':'Recorded epoch 0..99 maps to completed epochs 1..100. Recorded epoch 100 is terminal draining, plotted separately at T. Topology discovery uses first archive-insertion or direct-proposal receipt, regardless of archive admission.','statistics':'Exact paired Pratt signed-rank sign-permutation tests; Holm correction across final loss, qualifying topology count and category count. Paired seed bootstrap (20,000 resamples) gives marginal mean-difference intervals. Panel C shows marginal bootstrap mean intervals.', 'counts':'Complete, finite, below-threshold designs deduplicated by sorted reaction IDs; species labels preserved. No pruning or robustness filter.','runs':[v[3] for v in data]},indent=2)+'\n')
    (OUT/'summary.json').write_text(json.dumps(summarize(endpoints),indent=2)+'\n')
    plot(endpoints,curves,members)
    print('Saved',OUT)

if __name__=='__main__':main()
