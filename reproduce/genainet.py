"""Run the GenAI-Net reference policy with the paper's recorded seed configuration."""
import argparse
import json
import os
from pathlib import Path
import sys

from search import positive

ROOT = Path(__file__).resolve().parents[1]


PARAMETERS = {'epochs': 'epochs', 'batch_size': 'batch_size', 'search_workers': 'n_cpus',
                 'policy_width': 'policy_width', 'policy_depth': 'policy_depth',
                 'deep_layer_size': 'deep_layer_size', 'hall_of_fame_size': 'hall_of_fame_size'}


def main():
    catalog = json.loads((ROOT / 'references/genainet.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list')
    for action in ('prepare', 'run'):
        p = sub.add_parser(action)
        p.add_argument('--task', choices=sorted(catalog), required=True)
        p.add_argument('--seed', type=int, required=True)
        p.add_argument('--output', type=Path, required=True)
        for name in PARAMETERS:
            p.add_argument('--' + name.replace('_', '-'), type=positive)
    args = parser.parse_args()
    if args.command == 'list':
        for task, seeds in catalog.items():
            print(task, ','.join(map(str, sorted(map(int, seeds)))))
        return
    if str(args.seed) not in catalog[args.task]:
        parser.error('Seed outside the recorded cohort.')
    task, seed = args.task, args.seed
    config = catalog[task][str(seed)]
    for name, field in PARAMETERS.items():
        override = getattr(args, name)
        if override is not None:
            config['rl4crn'][field] = override
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    config['benchmark']['output_root'] = str(out)
    (out / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    if args.command == 'prepare':
        return
    os.chdir(out)
    sys.path.insert(0, str(ROOT))
    from comparisons.rpa_search.src.common.task_factory import build_components
    from comparisons.rpa_search.src.methods.rl4crn_runner import run_rl4crn
    if task in ('rpa', 'logic'):
        components = build_components(config)
    else:
        from comparisons.llm_crn_generation.paper_breadth_tasks import build_paper_breadth_components
        components = build_paper_breadth_components(config, task)
    result = run_rl4crn(config, out, 'rl4crn', f'{task}-seed-{seed}', components)
    (out / 'completed.json').write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
