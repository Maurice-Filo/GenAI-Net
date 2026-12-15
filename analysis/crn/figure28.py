"""Read existing experiment records only; no simulation or model requests."""
from pathlib import Path
import csv, hashlib, json, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
HERE = Path(__file__).resolve().parent
PAPER = HERE
REPO = PAPER.parent.parent
sys.path.insert(0, str(PAPER))
from proposed_results_figures import style, axes_style, COLORS
(HERE/'figures').mkdir(exist_ok=True)
(HERE/'data').mkdir(exist_ok=True)
style()
sources = {}
def read(path, kind='json'):
    path = Path(path); raw = path.read_bytes()
    sources[str(path)] = hashlib.sha256(raw).hexdigest()
    return json.loads(raw) if kind == 'json' else list(csv.DictReader(raw.decode().splitlines()))
def save(name, value):
    (HERE/'data'/name).write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
def csvwrite(name, rows):
    with (HERE/'data'/name).open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def draw(ax, x, matrix, color, label, ls='-'):
    a=np.asarray(matrix, float); a[~np.isfinite(a)] = np.nan
    # Use the same empirical order-statistic quartiles as Figure 4.
    a=np.sort(a,axis=0); n=len(a)
    median=np.median(a,axis=0); lo=a[max(0,int(np.ceil(n*.25))-1)]; hi=a[max(0,int(np.ceil(n*.75))-1)]
    ax.step(x,median,where='post',color=color,lw=1.6,label=label,ls=ls)
    ax.fill_between(x,lo,hi,step='post',color=color,alpha=.12,lw=0)
def finish(fig,name):
    fig.savefig(HERE/'figures'/f'{name}.pdf',bbox_inches='tight')
    fig.savefig(HERE/'figures'/f'{name}.png',dpi=160,bbox_inches='tight');plt.close(fig)

def plot_proposal_disposition():
    # Replayed archive decisions, not new scientific evaluations.
    rejections=read(PAPER/'communication_diversity_proposal/llm_rejection_causes.json')
    by_task={r['cohort'].split('/')[-1]:r for r in rejections['summary']}
    order=['rpa_full','logic_full','hill','ultrasensitive','biphasic','classifier',
           'parity','qwen_rpa','qwen_logic','qwen60']
    assert len(by_task)==len(rejections['summary'])==len(order)
    rs=[by_task[k] for k in order]
    assert all(r['n']==20 for r in rs)
    fig,ax=plt.subplots(figsize=(8.0,3.8));left=np.zeros(len(rs))
    labels=['Flash RPA','Flash Logic','Flash Hill','Flash ultrasensitive','Flash biphasic','Flash classifier','Flash parity','Qwen RPA 15 min','Qwen Logic 60 min','Qwen RPA 60 min']
    assert len(rs)==len(labels)
    categories=[
        ('admitted','Recorded admission','#3b7a57'),
        ('existing_topology_not_improved','Rejection as non-improving parametrization of existing topology','#c89148'),
        ('immediate_capacity_eviction','Rejection due to live archive capacity','#925e9f'),
        ('pre_archive_rejected','Rejection before archive consideration','#aaaeb3'),
    ]
    for key,title,c in categories:
        vals=np.array([r['counts'].get(key,0)/r['n'] for r in rs])
        ax.barh(np.arange(len(rs)),vals,left=left,label=title,color=c,height=.72);left+=vals
    np.testing.assert_allclose(left,[r['counts']['returned']/r['n'] for r in rs])
    ax.set_yticks(np.arange(len(rs)),labels);ax.invert_yaxis()
    ax.set_xlabel('Mean returned proposals per run (20 seeds)');axes_style(ax, '')
    handles,titles=ax.get_legend_handles_labels()
    # Matplotlib fills legend columns first; this preserves the stack order
    # when the two-column legend is read across rows.
    order=[0,2,1,3]
    fig.legend([handles[i] for i in order],[titles[i] for i in order],
        loc='upper left',bbox_to_anchor=(.015,.985,.97,0),mode='expand',
        ncol=2,frameon=False,borderaxespad=0,fontsize=8.3,
        columnspacing=1.8,labelspacing=.9,handlelength=1.5)
    fig.subplots_adjust(left=.22,right=.985,bottom=.15,top=.84)
    finish(fig,'proposal_disposition')
    save('proposal_disposition.json',rs)
if __name__=='__main__': plot_proposal_disposition()
