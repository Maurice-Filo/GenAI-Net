"""Verify recorded inputs or reproduce the 31 figures and 24 tables in the paper."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parent
# Native renderer output filenames, in manuscript order.
CRN_FIGURES = {
    3: 'rpa_mechanisms/rpa_numerical_search',
    4: 'communication_diversity/figure4_with_diversity',
    5: 'communication_diversity/figure_llm_arrivals_admissions',
    6: 'eil_ablation/eil_ablation',
    7: 'pooled320_robustness_figures/portfolios_and_robustness',
    9: 'logic_four_arm_50seed/logic_communication',
    10: 'breadth_numerical/figure_tasks_and_models_numerical',
    14: 'breadth_numerical/figure_tasks_and_models_numerical_epochs',
    15: 'rpa_mechanisms/rpa_numerical_search_full',
    16: 'convergence/search_archive_convergence',
    17: 'immediate/figure-17',
    18: 'immediate/figure-18',
    19: 'maxrpa_audit/figure_maxrpa_ablation',
    20: 'rpa_mechanisms/rpa_prompt_ablation',
    21: 'pooled320_robustness_figures/logic_original_provenance',
    22: 'rpa_mechanisms/rpa_provenance',
    23: 'parity_performance/parity_qualification',
    24: 'parity_performance/parity_reactions_and_network',
    25: 'rpa_mechanisms/qwen_rpa_timeout',
    29: 'figures/proposal_disposition',
    30: 'token_costs/llm_resources_tools',
    31: 'token_costs/llm_resources_tokens_cost',
}
SCHEMATICS = {1: 'Figure1.pdf', 2: 'Figure2.pdf', 26: 'optical_geometry.pdf'}
CRN_COMMANDS = [
    ['numerical.py'], ['plot_communication_diversity.py', '--frozen'],
    ['plot_llm_proposal_counts.py', '--frozen'], ['plot_eil_ablation.py', '--cached'],
    ['pooled.py'], ['logic_communication.py'], ['plot_breadth_numerical.py'], ['plot_convergence.py'],
    ['immediate.py'], ['rpa_certificates.py'], ['plot_prompt_ablation.py'],
    ['parity_performance/plot_qualification.py'], ['parity_performance/plot_reactions.py'],
    ['qwen_comparison/plot_timeout_supplement.py'], ['proposal_outcomes.py'], ['token_costs/plot_resources.py'],
]


def unpack(destination=None, *, manifest_name='manifest.json'):
    manifest = json.loads((ROOT/'data'/manifest_name).read_text())
    archive = ROOT/'data'/manifest['archive']
    if hashlib.sha256(archive.read_bytes()).hexdigest() != manifest['sha256']:
        raise ValueError('Data archive SHA-256 mismatch')
    seen = set()
    with tarfile.open(archive, 'r:gz') as tar:
        for item in tar:
            key = PurePosixPath(item.name)
            if (not item.isfile() or key.is_absolute() or '..' in key.parts or item.name not in manifest['files']
                    or item.name in seen or str(key) != item.name):
                raise ValueError(f'Unexpected archive member {item.name}')
            payload = tar.extractfile(item).read()
            if hashlib.sha256(payload).hexdigest() != manifest['files'][item.name]:
                raise ValueError(f'Checksum mismatch for {item.name}')
            if destination is not None:
                target = destination / key
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(payload)
            seen.add(item.name)
    if seen != set(manifest['files']):
        raise ValueError('Incomplete archive')
    print(f'Checked {len(seen)} data files, SHA-256 {manifest["sha256"]}', flush=True)


def policy_replay(data, out, temp):
    env = dict(os.environ, MPLBACKEND='Agg', MPLCONFIGDIR=str(temp/'mpl-policy'),
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONNOUSERSITE='1')
    subprocess.run([sys.executable, str(ROOT/'analysis/policy/replay.py'), str(data), str(out)],
                   env=env, check=True)


def run_all(temp, out, workers):
    data = temp / 'records'
    unpack(data)
    unpack(data, manifest_name='logic-policy-manifest.json')
    crn = data / 'crn'
    shutil.copytree(ROOT/'analysis/crn', crn, dirs_exist_ok=True, ignore=shutil.ignore_patterns('__pycache__'))
    env = dict(os.environ, PYTHONPATH=str(crn), MPLBACKEND='Agg', MPLCONFIGDIR=str(temp/'mpl'),
               OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1')
    commands = CRN_COMMANDS + [[ROOT/'analysis/tables.py',data,out],
                                [ROOT/'analysis/optics.py',data/'optics',out],
                                [ROOT/'analysis/charged_optics.py',data/'optics/charged',out],
                                [ROOT/'analysis/opto_stats.py','--campaign',data/'optics','--output',temp/'pratt']]
    def execute(command):
        proc = subprocess.run([sys.executable,*command],cwd=crn,env=env,
                              stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        if proc.returncode:
            raise RuntimeError(f'{command[0]} failed\n{proc.stdout[-3500:]}')
    with ThreadPoolExecutor(max_workers=workers) as pool:
        list(pool.map(execute, commands))
    policy_replay(data, out/'figure_policy_ablation', temp)
    shutil.copyfile(out/'figure_policy_ablation/logic-policy-ablation-matched.pdf', out/'figure-08.pdf')
    for name in ('matched-per-seed.csv', 'matched-summary.json'):
        shutil.copyfile(crn/'immediate'/name, out/('logic-immediate-' + name))
    for idx, name in CRN_FIGURES.items():
        shutil.copyfile(crn/(name+'.pdf'),out/f'figure-{idx:02}.pdf')
    for idx, name in SCHEMATICS.items():
        shutil.copyfile(data/'method'/name,out/f'figure-{idx:02}.pdf')
    shutil.copyfile(temp/'pratt/channel_tests_pratt.csv',out/'table-18.csv')
    for kind, total in [('figure',31),('table',24)]:
        for num in range(1,total+1):
            matches = list(out.glob(f'{kind}-{num:02}.*'))
            if len(matches) != 1 or not matches[0].stat().st_size:
                raise ValueError(f'Missing or duplicate {kind} {num}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command',required=True)
    sub.add_parser('verify',help='Validate the data package using only the Python standard library')
    policy = sub.add_parser('logic-policy', help='Reproduce Figure 8 and the paired Logic policy comparisons')
    policy.add_argument('--output', type=Path, default=Path('results/figure_policy_ablation'), help='New output directory (default: %(default)s)')
    q = sub.add_parser('all',help='Reproduce all 31 figures and 24 tables')
    q.add_argument('--output',type=Path,default=Path('results/paper'), help='New output directory (default: %(default)s)')
    q.add_argument('--workers',type=int,default=2,help='Number of concurrent plotting scripts')
    args = parser.parse_args()
    if args.command == 'verify':
        unpack()
        unpack(manifest_name='logic-policy-manifest.json')
        return
    out = args.output.resolve()
    if out.exists() or getattr(args, 'workers', 1) < 1:
        parser.error('Choose a new output directory and at least one worker.')
    out.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.tmlr-replay-',dir=out.parent) as temp_dir:
        temp = Path(temp_dir)
        staged = temp/'results'
        if args.command == 'logic-policy':
            data = temp/'records'
            unpack(data, manifest_name='logic-policy-manifest.json')
            policy_replay(data, staged, temp)
        else:
            staged.mkdir()
            run_all(temp, staged, args.workers)
        staged.rename(out)
    print(f'Replay complete: {out}')


if __name__ == '__main__':
    main()
