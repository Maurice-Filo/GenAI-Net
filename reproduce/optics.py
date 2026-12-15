"""Materialize the recorded optical search implementation and run one target/seed."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import later

ROOT = later.ROOT


def prepare(a, *, communication=None):
    definition = json.loads((ROOT/'references/optics'/f'{a.variant}.json').read_text())
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    src = out/'source'
    src.mkdir()
    shutil.copytree(ROOT/'RL4CRN',src/'RL4CRN',ignore=shutil.ignore_patterns('__pycache__'))
    later.install_tree(definition['source'],src)
    cfg = definition['protocol']
    if communication:
        cfg['communication'].update(communication)
    if a.dsh_home:
        cfg['communication']['harness_home'] = str(a.dsh_home.expanduser().resolve())
    if a.model:
        cfg['communication']['provider'],cfg['communication']['model_called'] = a.model.split('/',1)
    for name, key in definition['targets'].items():
        path = out/'targets'/name
        path.mkdir(parents=True)
        (path/'target.npy').write_bytes(later.object_bytes(key))
    if a.evaluations:
        if a.evaluations < 404:
            raise ValueError('The four-start reference fit requires at least 404 charged evaluations.')
        cfg['search_budget']['charged_spectrum_ceiling'] = a.evaluations
    if 'optogpt' in definition['methods']:
        frozen = ROOT/'references/optogpt'
        dest = out/'checkpoint'
        dest.mkdir()
        weights = dest/'optogpt_weights.pt'
        with weights.open('wb') as stream:
            for chunk in sorted(frozen.glob('weights.*')):
                with chunk.open('rb') as part:
                    shutil.copyfileobj(part,stream)
        digest = hashlib.sha256()
        with weights.open('rb') as stream:
            for block in iter(lambda: stream.read(1024*1024), b''):
                digest.update(block)
        if digest.hexdigest() != json.loads((frozen/'conversion.json').read_text())['weights_sha256']:
            raise ValueError('OptoGPT weights checksum mismatch')
        for n in ('optogpt_config.json','conversion.json'):
            shutil.copy2(frozen/n,dest/n)
        cfg['checkpoint_dir'] = str(dest)
    (out/'protocol.json').write_text(json.dumps(cfg,indent=2)+'\n')
    (out/'release.json').write_text(json.dumps({'variant':a.variant,'methods':definition['methods']})+'\n')
    print('Prepared',out,'for',', '.join(definition['methods']))


def run(a):
    out = a.output.resolve()
    cfg = json.loads((out/'protocol.json').read_text())
    methods = json.loads((out/'release.json').read_text())['methods']
    if a.method not in methods or a.seed not in cfg['seeds'] or a.target not in {t['name'] for t in cfg['targets']}:
        raise ValueError('Method, target or seed is outside this recorded configuration.')
    llm = a.method not in ('optogpt','numerical')
    if llm and (not a.live or not cfg['communication'].get('harness_home')):
        raise ValueError('Prepare with --dsh-home, then run with --live for a model-enabled method.')
    # The study pinned each worker to one available CPU. Start timing before worker imports.
    cmd=[sys.executable,'-m','Opto.async_worker','--output',str(out),'--method',a.method,'--target',a.target,
         '--seed',str(a.seed),'--core',str(min(os.sched_getaffinity(0))),'--started',str(time.monotonic())]
    if llm:cmd.append('--live')
    env=dict(os.environ,PYTHONPATH=str(out/'source'),PYTHONNOUSERSITE='1',
             MPLCONFIGDIR=str(out/'.mpl'))
    subprocess.run(cmd,cwd=out/'source',env=env,check=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('prepare')
    p.add_argument('--variant',choices=sorted(f.stem for f in (ROOT/'references/optics').glob('*.json')),default='main')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dsh-home',type=Path,default=os.getenv('DSH_HOME'))
    p.add_argument('--model',help='Optional configured PROVIDER/MODEL override')
    p.add_argument('--evaluations',type=int,help='Optional smoke-test budget; default is the recorded ceiling')
    p=sub.add_parser('run')
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--method',required=True)
    p.add_argument('--target',required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--live',action='store_true')
    a=parser.parse_args()
    (prepare if a.command=='prepare' else run)(a)
