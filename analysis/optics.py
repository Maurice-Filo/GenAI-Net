"""Regenerate optical figures from paired ledgers, per-sequence scores and saved spectra."""
import csv
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

NAMES={'dielectric_6':'Dielectric 6','dielectric_12':'Dielectric 12','metal_dielectric_8':'Metal–dielectric 8',
       'notch_550':'Single-band reflector','two_band':'Two-band reflector','broadband_absorber':'Broadband absorber'}
NICE={'full':'Full duplex','optogpt':'OptoGPT + AdaGrad','numerical':'Numerical only','independent':'Independent',
      'return':'Return only','insertion':'Insertion only','llm':'Independent LLM only','full_original':'Full duplex (original feedback)',
      'full_feedback':'Full duplex (refined feedback)','sga':'SGA-like'}
COLORS={'full':'#81428d','numerical':'#222222','independent':'#777777','insertion':'#d78b29','return':'#127cb0','llm':'#438b35',
        'optogpt':'#cd7930','full_original':'#635cac','full_feedback':'#8b3e86','sga':'#ce8028'}


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def band(ax,x,ys,method,*,step=True):
    low,median,high=np.quantile(ys,[.25,.5,.75],axis=0)
    color=COLORS.get(method)
    opts=dict(color=color,label=NICE.get(method,method))
    if step:
        ax.step(x,median,where='post',**opts)
    else:
        ax.plot(x,median,**opts)
    ax.fill_between(x,low,high,color=ax.lines[-1].get_color(),alpha=.13,step='post' if step else None)


def sample(trace,grid,col):
    trace=np.asarray(trace)
    indices=np.searchsorted(trace[:,col],grid,side='right')-1
    if np.any(indices<0):
        raise ValueError('Allowance precedes the first eligible observation')
    return trace[indices,-1]


def optical_figures(data,out):
    figures={i:plt.subplots(2,3,figsize=(13,7),layout='constrained') for i in (11,12,13)}
    traces=read(data/'improvements.json')
    llm=read(data/'independent_llm.json')
    seeds=range(10)
    caps=read(data/'design_score_distributions/metadata.json')['matched_allowances']
    clocks={r['target']:r['paired_deadlines_seconds'] for r in read(data/'walltime_display.json')['targets']}
    expected={(r['target'],r['method'],int(r['seed'])):float(r['loss_at_display_allowance']) for r in rows(data/'endpoints.csv')}
    timings={(r['target'],int(r['seed'])):r for r in rows(data/'paired_walltime_endpoints.csv')}
    with np.load(data/'design_score_distributions/per_run_scores.npz') as scores:
        for ix,target in enumerate(NAMES):
            groups={method:[np.asarray(traces[f'{target}/{method}-seed-{s:03}']) for s in seeds]
                    for method in ('full','optogpt','insertion','return','numerical','independent')}
            cap=int(caps[target])
            deadlines=clocks[target]
            ax=figures[11][1].flat[ix]
            first=max(t[0,1] for m in ('full','optogpt') for t in groups[m])
            grid=np.unique(np.r_[np.linspace(first,max(deadlines),601),deadlines])
            for m in ('full','optogpt'):
                ys=[sample(t,np.minimum(grid,d),1) for t,d in zip(groups[m],deadlines)]
                np.testing.assert_allclose([y[-1] for y in ys],[float(timings[target,s][m+'_loss']) for s in seeds],rtol=0,atol=1e-12)
                band(ax,grid/60,ys,m)
            ax.set(xlabel='Elapsed time (min)',ylabel='Best spectral MAE',yscale='log')
            ax=figures[13][1].flat[ix]
            for m in ('numerical','independent','return','insertion','full','llm'):
                if m=='llm':
                    logs=[np.array(llm[f'{target}/independent-seed-{s:03}']) for s in seeds]
                    if not all(t.size for t in logs):continue
                    group=[np.column_stack((t[:,0],np.minimum.accumulate(t[:,1]))) for t in logs]
                else:group=groups[m]
                start=max(t[0,0] for t in group);grid=np.unique(np.linspace(start,cap,301).astype(int))
                if m=='llm':
                    grid=np.unique(np.concatenate([grid]+[t[(t[:,0]>=start)&(t[:,0]<=cap),0] for t in group]))
                ys=[sample(t,grid,0) for t in group]
                if m!='llm':np.testing.assert_allclose([y[-1] for y in ys],[expected[target,m,s] for s in seeds],rtol=0,atol=1e-12)
                band(ax,grid,ys,m)
            ax.set(xlabel='Charged spectrum evaluations',ylabel='Best spectral MAE',yscale='log')
            ax=figures[12][1].flat[ix]
            values={m:[scores[f'{target}__{m}__{s:03}__matched_evaluations'] for s in seeds] for m in ('full','optogpt')}
            plot_counts(ax,values)
            for _,axes in figures.values():
                axes.flat[ix].set_title(NAMES[target])
                axes.flat[ix].legend(fontsize=7)
    for i,(fig,_) in figures.items():
        fig.savefig(out/f'figure-{i:02}.pdf');plt.close(fig)


def plot_counts(ax,groups):
    all_scores=np.concatenate([s for runs in groups.values() for s in runs]);grid=np.geomspace(max(1e-8,all_scores.min()*.8),all_scores.max()*1.05,350)
    for method,runs in groups.items():
        band(ax,grid,[np.searchsorted(s,grid,side='right') for s in runs],method)
    ax.set(xlabel='Spectral MAE threshold',ylabel='Distinct material sequences',xscale='log',yscale='symlog',ylim=(0,None))


def strategies(data,out):
    d=data/'time-share-best-full-refinement-two-band-20261113'
    summary=read(d/'summary.json');traces=read(d/'trajectories.json'); spectra=read(d/'best_spectra.json')
    fig,axes=plt.subplots(2,3,figsize=(13,7),layout='constrained')
    targets=np.genfromtxt(data/'targets/two_band.csv',delimiter=',',names=True)
    names=targets.dtype.names
    for i,z in enumerate(spectra):
        method=z['variant'];batch=[np.array(traces[f'{method}/{s}']) for s in summary['seeds']]
        for j,(col,limit,label) in enumerate([(0,summary['common_allowance'],'Charged evaluations'),(1,summary['common_elapsed_seconds'],'Elapsed time (min)')]):
            grid=np.linspace(max(t[0,col] for t in batch),limit,301)
            band(axes[0,j],grid/(60 if col else 1),[sample(t,grid,col) for t in batch],method)
            axes[0,j].set(xlabel=label,ylabel='Best spectral MAE',yscale='log')
            ref=summary['optogpt_best_reference']
            if i==0 and isinstance(ref,dict) and 'loss' in ref:axes[0,j].axhline(ref['loss'],ls='--',color='black',label='OptoGPT + AdaGrad')
        best=z['best'];ax=axes[1,i]
        for k,col in [('R',1),('T',2)]:
            ax.plot(targets[names[0]],np.ravel(best[k]),label=k)
            ax.plot(targets[names[0]],targets[names[col]],ls='--',label='Target '+k)
        ax.set(title=method,xlabel='Wavelength (nm)',ylabel='Response');ax.legend(fontsize=7)
    rows=read(d/'worker_times.json');ax=axes[0,2]
    ax.scatter(range(len(rows)),[100*r['measured_refinement_share'] for r in rows]);ax.axhline(20,ls='--')
    ax.set(xlabel='Seed',ylabel='Measured refinement share (%)');axes[0,0].legend(fontsize=7)
    fig.savefig(out/'figure-27.pdf');plt.close(fig)


if __name__=='__main__':
    data,out=map(Path,sys.argv[1:]);optical_figures(data,out);strategies(data,out)
