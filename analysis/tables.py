"""Tabulate the manuscript endpoints using the matched seeds and correction families."""
import csv
import json
import itertools
import re
import shutil
import sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from paired import exact_pratt_p,holm


def rows(p):
    with p.open() as f:
        return list(csv.DictReader(f))


def read(p):
    return json.loads(p.read_bytes())


def write(p, values):
    keys=list(dict.fromkeys(k for r in values for k in r))
    with p.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(values)


def group(values,*keys):
    out=defaultdict(list)
    for row in values:
        out[tuple(row[k] for k in keys)].append(row)
    return out


def compare(a,b,key):
    a=sorted(a,key=lambda r:int(r['seed']));b=sorted(b,key=lambda r:int(r['seed']))
    if len(a)!=len(b) or [int(r['seed']) for r in a]!=[int(r['seed']) for r in b]:
        raise ValueError('Mismatched paired seeds')
    x,y=[np.array([float(r[key]) for r in rs]) for rs in [a,b]]
    d=x-y;ties=np.isclose(x,y,rtol=1e-9,atol=1e-12) if 'loss' in key else x==y
    result=dict(n=len(d),mean_difference=d.mean(),p=exact_pratt_p(np.where(ties,0.,d)))
    if np.all(y>0):result['median_paired_reduction_percent']=100*(1-np.median(x/y))
    return result


def adjust(rs,key):
    for r,adjusted in zip(rs,holm([i['p'] for i in rs])):
        r[key]=adjusted


def tables(data,out):
    crn=data/'crn';meth=data/'method'
    for i in [1,23,24]:shutil.copy2(meth/f'table-{i:02}.txt',out/f'table-{i:02}.txt')
    layers=[]
    for p in sorted((data/'optics/targets').glob('*.json')):
        d=read(p)
        for i,(material,nm) in enumerate(zip(d['materials'],d['thickness_nm']),1):
            layers.append(dict(target=p.stem,layer_from_air=i,material=material,thickness_nm=nm))
    write(out/'table-02.csv',layers)
    breadth=rows(crn/'breadth_independent_proposal/threshold_success_per_run.csv')
    t3=[dict(task=t,arm=a,stage=s,n=len(rs),qualifying_runs=sum(int(x['qualifying']) for x in rs),
             median_loss=np.median([float(x['loss']) for x in rs])) for (t,a,s),rs in group(breadth,'task','arm','stage').items()]
    parity=rows(crn/'parity_performance/best_loss_vs_epochs.csv');last=[r for r in parity if r['completed_epoch']=='T']
    if len(last)!=20:raise ValueError('Incomplete parity terminal cohort')
    losses=[float(r['loss']) for r in last]
    t3.append(dict(task='parity',arm='full',stage='terminal',n=20,qualifying_runs=sum(x<.05 for x in losses),median_loss=np.median(losses)))
    write(out/'table-03.csv',t3)
    audit=rows(meth/'TMLR_v56_architecture_audit.csv')
    write(out/'table-04.csv',[dict(task=t,policy=p,parameter_count=n) for t,p,n in sorted({(r['task'],r['policy'],r['model_parameter_count']) for r in audit})])
    tex=(meth/'TMLR_v56_tables_3_and_4.tex').read_text()
    fragments=re.findall(r'\\begin\{table\*?\}.*?\\end\{table\*?\}',tex,re.S)
    if len(fragments)!=2:raise ValueError('Expected both archived hyperparameter tables')
    for i,t in enumerate(fragments,5):(out/f'table-{i:02}.tex').write_text(t+'\n')
    numeric=read(crn/'endpoints/rpa_optimizers.json')['primary'];ns=group(numeric['endpoints'],'arm')
    t7=[]
    for ref in numeric['contrasts']:
        a,b,k=ref['arm'],ref['control'],ref['metric']
        comp=compare(ns[a,],ns[b,],k);np.testing.assert_allclose(comp['p'],ref['p'],rtol=1e-10,atol=1e-12)
        t7.append(dict(arm=a,control=b,metric=k,**comp))
    adjust(t7,'p_holm4');write(out/'table-07.csv',t7)
    threshold = read(crn/'numerical_comparison/frozen_runs.json')['threshold']
    t10=[dict(arm=a,n=len(rs),successes=sum(float(r['loss'])<threshold for r in rs),median_loss=np.median([r['loss'] for r in rs]),
              mean_qualifying=np.mean([r['qualified_discovered'] for r in rs])) for (a,),rs in ns.items()]
    write(out/'table-10.csv',t10)
    terminal=rows(crn/'communication_diversity_proposal/terminal_endpoints.csv')
    rs=[dict(arm=a,n=len(rr),median_loss=np.median([float(r['loss']) for r in rr]),mean_qualifying=np.mean([int(r['qualifying']) for r in rr])) for (a,),rr in group([r for r in terminal if r['task']=='rpa'],'arm').items()]
    rs+=[dict(t10[next(i for i,t in enumerate(t10) if t['arm']=='julia')],arm='no-llm')]
    write(out/'table-11.csv',rs)
    analysis=read(crn/'endpoints/logic_endpoints.json');endpoints=group(analysis['endpoints'],'arm')
    pooled=group(rows(crn/'pooled320/pooled_run_counts.csv'),'arm')
    t12=[]
    for (arm,),members in pooled.items():
        t12.append(dict(arm=arm,median_loss=np.median([r['loss'] for r in endpoints[arm,]]),**{k:np.mean([float(r[k]) for r in members]) for k in ('valid','valid_subnetworks','robust_originals')}))
    write(out/'table-12.csv',t12)
    family=rows(crn/'pooled320/pooled_all_42_tests.csv')
    result=[]
    for ref in family:
        a,b,k,f=ref['a'],ref['b'],ref['metric'],ref['family']
        by=endpoints if f=='Endpoint' else pooled
        vals=compare(by[a,],by[b,],k)
        np.testing.assert_allclose([vals['mean_difference'],vals['p']],[float(ref['mean_difference']),float(ref['p'])],rtol=1e-9,atol=1e-12)
        result.append(dict(family=f,arm=a,control=b,metric=k,**vals))
    adjust(result,'p_holm42')
    for f,i in [('Endpoint',8),('Portfolio',13),('Component',14)]:
        part=[r for r in result if r['family']==f];adjust(part,'p_local')
        for row in part:
            ref=next(j for j in family if (j['family'],j['a'],j['b'],j['metric'])==(f,row['arm'],row['control'],row['metric']))
            np.testing.assert_allclose([row['p_local'],row['p_holm42']],[float(ref['p_local']),float(ref['p_holm42'])],rtol=1e-9,atol=1e-12)
        write(out/f'table-{i:02}.csv',part)
    histories=read(crn/'communication_diversity_proposal/convergence_snapshots.json')['runs']
    matched=defaultdict(list)
    for r in histories:
        if r['task']=='logic':
            index=np.searchsorted(r['cost'],89892,side='right')-1
            matched[r['arm']].append(dict(seed=r['seed'],loss=r['loss'][index]))
    t9=[dict(arm=a,control=b,allowance=89892,**compare(matched[a],matched[b],'loss')) for b,a in itertools.combinations(('none','llm-to-rl','rl-to-llm','full'),2)]
    adjust(t9,'p_holm6');write(out/'table-09.csv',t9)
    components=group(rows(crn/'endpoints/rpa_components.csv'),'arm')
    t15=[dict(arm=a,control=b,metric=k,**compare(components[a,],components[b,],k)) for a,b in [('llm-to-rl','none'),('full','rl-to-llm')] for k in ['rl_sampled_loss','rl_with_fit_loss']]
    adjust(t15,'p_holm4');write(out/'table-15.csv',t15)
    different=rows(crn/'breadth_numerical_proposal/allowance_endpoints.csv')
    t16 = [dict(task=t, arm=a, allowance=rs[0]['allowance'], median_loss=np.median([float(x['loss']) for x in rs]))
           for (t,a),rs in group(different,'task','arm').items() if a in ('full', 'numerical')]
    older = read(crn/'genainet_comparison/audit.json')['runs'] + read(crn/'qwen_comparison/qwen_preliminary_convergence_snapshot.json')['qwen_runs']
    for (task,arm), members in group(older,'task','arm').items():
        if arm == 'original' or (task in ('logic','rpa') and arm in ('hybrid','full','qwen')):
            task = task.removeprefix('dose_')
            cap = {'logic':102383, 'classifier':84396}.get(task,102400)
            losses = [r['loss'][np.searchsorted(r['cost'],cap,side='right')-1] for r in members]
            t16.append(dict(task=task, arm=arm, allowance=cap, median_loss=np.median(losses)))
    write(out/'table-16.csv',t16)
    q=rows(crn/'qwen_comparison/qwen_archive_insertions_by_seed.csv');errors=read(crn/'qwen_comparison/request_errors.json');rs=[]
    for (task,),members in group(q,'task').items():
        sums={k:sum(int(r[k]) for r in members) for k in ('requested_batches','failed_batches','returned','valid','direct_admitted','direct_admitted_training')}
        if sum(errors[task].values())!=sums['failed_batches']:raise ValueError(task)
        rs.append(dict(task=task,**sums,successful_batches=sums['requested_batches']-sums['failed_batches'],**errors[task]))
    write(out/'table-17.csv',rs)
    timing=crn/'timing';runs=read(timing/'summary.json')['runs']
    t19=[]
    for r in runs:
        edges=read(timing/(r['name']+'-boundaries.json'))
        t19.append(dict(task='RPA',arm=r['name'],n=1,charged=r['counters']['expensive_evaluations'],elapsed_minutes=r['process_elapsed_seconds']/60,drain_seconds=edges[1]['elapsed_seconds']-edges[0]['elapsed_seconds']))
    for (task,),members in group(rows(timing/'wall_clock_pairs.csv'),'task').items():
        if task=='RPA':continue
        x,y=[np.array([float(r[k]) for r in members])/60 for k in ('numerical_elapsed_s','full_duplex_elapsed_s')]
        t19.append(dict(task=task,n=len(x),numerical_minutes=np.median(x),full_minutes=np.median(y),paired_difference_minutes=np.median(y-x)))
    write(out/'table-19.csv',t19)
    rs=[]
    for r in read(timing/'worker_timing_breakdown.json')['runs']:
        total=r['cvode_search_worker_seconds']+r['julia_fit_worker_seconds_including_canonical_checks']
        for operation,count,t in [('CVODE search','cvode_search_evaluations','cvode_search_worker_seconds'),('AdaGrad job','recorded_fit_jobs','julia_fit_worker_seconds_including_canonical_checks'),('Joint loss and gradient','joint_loss_gradient_evaluations','julia_optimizer_internal_seconds')]:
            n=r[count];s=r[t];rs.append(dict(arm=r['arm'],operation=operation,count=n,mean_seconds=s/n,total_minutes=s/60,worker_share_pct=100*s/total))
    for (role,),rr in group(read(timing/'role_calls.json'),'role').items():
        z=[r['duration_seconds'] for r in rr];rs.append(dict(arm='full-duplex',operation={'0001':'Decider','0002':'Writer'}[role],count=len(z),mean_seconds=np.mean(z),total_minutes=sum(z)/60))
    write(out/'table-20.csv',rs)
    requests=group(rows(crn/'communication_diversity_proposal/llm_request_outcomes_by_seed.csv'),'cohort')
    for number,local in [(21,False),(22,True)]:
        write(out/f'table-{number}.csv',[dict(cohort=cohort,**{k:np.mean([int(r[k]) for r in rs]) for k in ('requests','successful','failed','inserted','rejected')}) for (cohort,),rs in requests.items() if ('qwen' in cohort)==local])


if __name__=='__main__':tables(*map(Path,sys.argv[1:]))
