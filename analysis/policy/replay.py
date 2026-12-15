"""Reconstruct the full-duplex Logic policy ablation from recorded checkpoints and draw masks."""
import csv
import itertools
import json
import shutil
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'crn'))
from paired import exact_pratt_p, holm
from render import draw

ARMS = ('with_policy', 'no_policy')


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def write_csv(path, values):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(values[0]))
        writer.writeheader()
        writer.writerows(values)


def robust(candidate):
    masks = candidate['masks']
    observed = [v for v in masks if v is not None]
    if len(masks) != 10 or any(v < 0 or v >= 2**32 for v in observed):
        raise ValueError('Invalid perturbation bank')
    if not candidate['baseline_valid']:
        return False
    passes = sum(v.bit_count() for v in observed)
    if passes >= 288:
        return True
    if passes + (10-len(observed))*32 >= 288:
        raise ValueError('Incomplete evidence for robustness classification')
    return False


def paired_summary(a, b, boot):
    delta = a-b
    return dict(means=[a.mean(), b.mean()], medians=[np.median(a), np.median(b)],
                iqr=[np.quantile(v, [.25,.75]).tolist() for v in (a,b)],
                totals=[int(a.sum()), int(b.sum())], mean_difference=delta.mean(),
                ci95=np.quantile(delta[boot].mean(axis=1), [.025,.975]).tolist(),
                signs=[int((delta>0).sum()), int((delta==0).sum()), int((delta<0).sum())],
                exact_two_sided_p=exact_pratt_p(delta))


def adjustments(historical, seeds, endpoints):
    arms = ('none','llm-to-rl','rl-to-llm','full')
    records = {(r['arm'], int(r['seed'])):int(r['robust_topologies']) for r in historical}
    old = {a:np.array([records[a,s] for s in seeds]) for a in arms}
    np.testing.assert_array_equal(old['full'], endpoints['terminal_robust'][0])
    six = {f'{a} vs {b}':exact_pratt_p(old[a]-old[b]) for a,b in itertools.combinations(arms, 2)}
    raw = {k:exact_pratt_p(a-b) for k,(a,b) in endpoints.items()}
    matched = {k:p for k,p in raw.items() if k.startswith('matched_')}
    families = {
        'matched_endpoints_3': matched,
        'figure9_plus_terminal_robust_7': {**six,'terminal_robust':raw['terminal_robust']},
        'figure9_plus_matched_robust_7': {**six,'matched_robust':raw['matched_robust']},
        'figure9_plus_matched_counts_8': {**six,'matched_qualifying':raw['matched_qualifying'],
                                          'matched_robust':raw['matched_robust']},
        'figure9_plus_matched_endpoints_9': {**six,**matched},
        'figure9_plus_policy_endpoints_10': {**six,**raw},
    }
    return [dict(family=family, n_tests=len(tests), test=test, p_raw=p, p_holm=adj)
            for family,tests in families.items()
            for (test,p),adj in zip(tests.items(),holm(list(tests.values())))]


def replay(data, out):
    policy = data/'policy'
    protocol = read(policy/'protocol.json')
    seeds, threshold = protocol['seeds'], protocol['threshold']
    history = defaultdict(list)
    for r in rows(policy/'checkpoints.csv'):
        history[r['arm'],int(r['seed'])].append(r)
    assert set(history) == set(itertools.product(ARMS,seeds))
    budget = min(int(h[-1]['charged_evaluations']) for h in history.values())
    start = max(int(h[0]['charged_evaluations']) for h in history.values())
    grid = np.unique(np.r_[np.linspace(start,budget,500,dtype=int),budget])
    cuts = np.r_[np.arange(4,43,.5)/1000, threshold]
    cuts = cuts[cuts <= threshold]
    matched = read(policy/'matched.json')
    terminal = {arm:read(policy/f'terminal-{arm}.json') for arm in ARMS}
    unique = {scope:{arm:set() for arm in ARMS} for scope in ('matched','terminal')}
    curves, cutoff, records = [], [], []
    for arm in ARMS:
        metrics = defaultdict(list)
        sweep = []
        for seed in seeds:
            h = history[arm,seed]
            assert [r['checkpoint'] for r in h] == [*map(str,range(1,101)),'T']
            charge = np.array([int(r['charged_evaluations']) for r in h])
            assert np.all(np.diff(charge)>=0)
            ix = np.searchsorted(charge,grid,side='right')-1
            assert np.all(ix>=0)
            for name in ('best_loss','qualifying_topologies'):
                metrics[name].append(np.array([float(r[name]) for r in h])[ix])
            row = dict(arm=arm, seed=seed, common_allowance=budget,
                       matched_checkpoint=h[ix[-1]]['checkpoint'], matched_recorded_charge=int(charge[ix[-1]]),
                       terminal_charge=int(charge[-1]))
            for name,selection,key,checkpoint in [('matched',matched,f'{arm}/{seed}',h[ix[-1]]),
                                                  ('terminal',terminal[arm],str(seed),h[-1])]:
                candidates = [selection['candidates'][k] for k in selection['runs'][key]]
                topologies = {c['topology'] for c in candidates}
                assert len(topologies)==len(candidates)==int(checkpoint['qualifying_topologies'])
                unique[name][arm].update(topologies)
                row[name+'_loss'] = float(checkpoint['best_loss'])
                row[name+'_qualified'] = len(candidates)
                row['robust_'+name] = sum(robust(c) for c in candidates)
                if name=='matched':
                    low = np.array([c['loss_min'] for c in candidates])
                    high = np.array([c['loss_max'] for c in candidates])
                    counts = (high[:,None]<cuts).sum(axis=0)
                    np.testing.assert_array_equal(counts,(low[:,None]<cuts).sum(axis=0))
                    assert counts[-1] == len(candidates)
                    sweep.append(counts)
            records.append(row)
        for name, values in metrics.items():
            q = np.quantile(values,[.25,.5,.75],axis=0)
            curves.extend(dict(arm=arm,metric=name,allowance=int(x),q25=lo,median=med,q75=hi)
                          for x,(lo,med,hi) in zip(grid,q.T))
        q = np.quantile(sweep,[.25,.5,.75],axis=0)
        cutoff.extend(dict(arm=arm,endpoint='matched',cutoff=c,q25=lo,median=med,q75=hi,mean=m)
                      for c,(lo,med,hi),m in zip(cuts,q.T,np.mean(sweep,axis=0)))
    out.mkdir(parents=True,exist_ok=False)
    write_csv(out/'endpoints_per_seed.csv',records)
    write_csv(out/'charged_curves.csv',curves)
    write_csv(out/'cutoff_curves.csv',cutoff)

    boot = np.random.default_rng(2026110200).integers(0,len(seeds),(20000,len(seeds)))
    def values(field):
        return [np.array([r[field] for r in records if r['arm']==arm]) for arm in ARMS]
    stats = {k:paired_summary(*values(k),boot) for k in
             ('matched_qualified','terminal_qualified','robust_matched','robust_terminal')}
    costs = values('terminal_charge')
    stats.update(common_allowance=budget, first_common_checkpoint=start, threshold=threshold, seeds=len(seeds),
                 matched_loss=dict(zip(ARMS,map(np.median,values('matched_loss')))),
                 terminal_mean_charged_evaluations=[v.mean() for v in costs],
                 seeds_no_policy_used_more=int((costs[1]>costs[0]).sum()),
                 unique={scope:dict(**{arm:len(v) for arm,v in sets.items()},
                                    shared=len(set.intersection(*sets.values())),
                                    combined=len(set.union(*sets.values()))) for scope,sets in unique.items()})
    (out/'figure_statistics.json').write_text(json.dumps(stats,indent=2)+'\n')
    historical = rows(policy/'figure9_robust_counts.csv')
    tests = adjustments(historical,seeds,{name:values(field) for name,field in
                        [('matched_best_loss','matched_loss'),('matched_qualifying','matched_qualified'),
                         ('matched_robust','robust_matched'),('terminal_robust','robust_terminal')]})
    write_csv(out/'matched_figure_holm.csv',tests)
    draw(out/'logic-policy-ablation-matched')
    for name in ('resources.csv','protocol.json'):
        shutil.copyfile(policy/name,out/name)


if __name__=='__main__':
    replay(Path(sys.argv[1]),Path(sys.argv[2]))
