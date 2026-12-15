"""Read packed pass/fail outcomes for the ten 32-draw perturbation banks."""
import gzip
import json
import numpy as np


def passes(folder, cohort):
    with np.load(folder / (cohort + '-masks.npz'),allow_pickle=False) as data:
        masks = data['valid_masks']
        ids = [key.decode('ascii') for key in data['candidate']]
        if masks.dtype != np.uint32 or masks.shape != (len(set(ids)), 10):
            raise ValueError('Unexpected perturbation mask dimensions')
        return {key:sum(int(mask).bit_count() for mask in row) for key,row in zip(ids,masks)}


def check_four_arms(folder, recorded):
    verified = set()
    for cohort in ('full-independent','directional'):
        outcomes = passes(folder,cohort)
        with gzip.open(folder/(cohort+'-selection.json.gz'),'rt') as f:
            selected = json.load(f)
        for run,candidates in selected['membership'].items():
            arm,seed = run.split('/')
            key = (arm,int(seed))
            row = recorded[key]
            assert key not in verified
            assert len(candidates) == int(row['valid_originals'])
            assert len({selected['candidates'][k]['topology_hash'] for k in candidates}) == len(candidates)
            assert sum(outcomes[k] >= 288 for k in candidates) == int(row['robust_originals'])
            verified.add(key)
    if verified != set(recorded):
        raise ValueError('Incomplete perturbation experiment')
