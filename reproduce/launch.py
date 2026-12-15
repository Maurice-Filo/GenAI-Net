"""Run a new search with the paper’s settings. Use --prepare-only to inspect the inputs without running a search."""
import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import genainet
import later
import optics
import search

ROOT = search.REPO
SEARCH_FIELDS = ('epochs', 'batch_size', 'evaluation_budget', 'search_workers', 'optimization_workers',
                 'llm_every', 'llm_candidates', 'llm_timeout')
OPTICAL_FIELDS = {'llm_every': 'eligible_epoch_stride', 'llm_timeout': 'timeout_seconds_per_stage'}


HELP = {
    'seed': 'Recorded seed', 'target': 'Optical target', 'model': 'Harness provider/model',
    'dsh_home': 'Harness profile directory', 'epochs': 'Number of training epochs',
    'batch_size': 'Numerical proposals per batch', 'evaluation_budget': 'Evaluation allowance',
    'search_workers': 'Numerical search workers', 'optimization_workers': 'Parameter-fitting workers',
    'rl_fraction': 'Fraction of numerical proposals assigned to the learned policy',
    'mutation_fraction': 'Fraction assigned to archive mutation (remaining proposals are random)',
    'workers': 'Workers in the immediate-refinement pool', 'llm_every': 'Epochs between model rounds',
    'llm_candidates': 'Requested proposals per model round', 'llm_timeout': 'Model timeout in seconds',
    'numerical_updates': 'Refinement updates per numerical proposal', 'llm_updates': 'Refinement updates per model proposal',
}


@dataclass
class Preset:
    family: str
    name: str
    runs: dict
    method: str = ''


def catalog():
    crn = search.read(ROOT / 'references/crn.json')
    presets = {}
    for name, seeds in crn['experiments'].items():
        runs = {s: crn['runs'][ref]['manifest'] for s, ref in seeds.items()}
        presets[name] = Preset('CRN', name, runs)
    presets['rpa-independent'] = Preset('Paired RPA', 'rpa-independent', presets['rpa-insertion'].runs)
    for name, runs in search.read(ROOT / 'references/later.json').items():
        presets[name] = Preset('Additional CRN', name, runs)
    for task, runs in search.read(ROOT / 'references/genainet.json').items():
        presets['genainet-' + task] = Preset('GenAI-Net', task, runs)
    for path in sorted((ROOT / 'references/optics').glob('*.json')):
        definition = search.read(path)
        runs = {str(seed): definition['protocol'] for seed in definition['protocol']['seeds']}
        for method in definition['methods']:
            name = f'optics-{path.stem}'
            if len(definition['methods']) > 1:
                name += '-' + method
            presets[name] = Preset('Optics', path.stem, runs, method)
    return presets


def describe(name):
    """Expand the command names used in the paper's search presets."""
    if name in search.EXPERIMENTS:
        return search.EXPERIMENTS[name][2]
    tasks = {'rpa': 'RPA', 'logic': 'Logic', 'classifier': 'Classifier',
             'dose_hill': 'Hill dose response', 'dose_biphasic': 'Biphasic dose response',
             'dose_ultrasensitive': 'Ultrasensitive dose response'}
    if name.startswith('genainet-'):
        return 'GenAI-Net baseline, ' + tasks[name.removeprefix('genainet-')]
    labels = {
        'rpa-independent': 'RPA, paired independent numerical and LLM results',
        'rpa-evolution': 'RPA, numerical hybrid with evolutionary fitting',
        'timing-full-duplex': 'RPA timing, full duplex (Table 19)',
        'timing-no-llm': 'RPA timing, numerical only (Table 19)',
        'immediate-eil0-logic-full': 'Logic, immediate refinement without elite imitation',
        'optics-main-optogpt': 'Full duplex followed by OptoGPT at matched elapsed time',
        'optics-refined-feedback': 'Optics, full duplex with direct refined feedback',
        'optics-sga': 'Optics, SGA-like LLM and independent numerical branch',
        'optics-screened': 'Two-band reflector, selective refinement after screening',
        'optics-time-share-best': 'Two-band reflector, prioritize the best screening loss',
    }
    if name in labels:
        return labels[name]
    modes = {'full': 'full duplex', 'full-no-policy': 'full duplex without the learned policy',
             'llm-to-rl': 'insertion only', 'insertion': 'insertion only',
             'rl-to-llm': 'return feedback only', 'return': 'return feedback only',
             'none': 'independent branches', 'independent': 'independent branches',
             'numerical': 'numerical only'}
    family, task, mode = name.split('-', 2)
    group = {'immediate': 'Logic with immediate refinement', 'logic50': 'Logic, 50-seed study',
             'optics': 'Optics', 'breadth': tasks.get(task, task)}
    return f'{group[family]}, {modes[mode]}'


def defaults(preset, seed, presets):
    record = preset.runs[str(seed)]
    model = None
    if preset.family in ('CRN', 'Paired RPA'):
        fields = {**record, **record['config']}
        values = {k: fields[k] for k in SEARCH_FIELDS if fields.get(k) is not None}
        if preset.name == 'rpa-ga':
            values.pop('optimization_workers', None)
        if preset.family == 'Paired RPA':
            numerical = presets['rpa-numerical'].runs[str(seed)]
            for k in ('search_workers', 'optimization_workers'):
                values['insertion_' + k] = values.pop(k)
                values['numerical_' + k] = numerical[k]
        if record.get('harness'):
            model = record['provider'] + '/' + record['model']
    elif preset.family == 'Additional CRN':
        config, cli = later.parameters(record, preset.name)
        values = {**config, **cli}
        if record['harness']:
            model = 'deepseek-official/deepseek-v4-flash'
    elif preset.family == 'GenAI-Net':
        values = {k: record['rl4crn'][field] for k, field in genainet.PARAMETERS.items()}
    else:
        values = {'target': record['targets'][0]['name'],
                  'evaluation_budget': record['search_budget']['charged_spectrum_ceiling']}
        if preset.method != 'numerical':
            comm = record['communication']
            model = comm['provider'] + '/' + comm['model_called']
            values.update({k: comm[field] for k, field in OPTICAL_FIELDS.items()})
    if model:
        values.update(model=model, dsh_home=str(os.getenv('DSH_HOME') or Path.home() / '.config/genainet-dsh'))
    return {'seed': seed, **values}


def positive_seconds(value):
    result = float(value)
    if result <= 0 or not math.isfinite(result):
        raise argparse.ArgumentTypeError('Expected a positive finite number')
    return result


def options(name, preset, argv, presets, seed, saved):
    saved = dict(saved)
    if saved.get('preset', name) != name:
        raise ValueError('The settings file must contain an object for the selected preset')
    saved.pop('preset', None)
    if type(seed) is not int or str(seed) not in preset.runs:
        raise ValueError(f'Choose a recorded seed for {name}. Available: {", ".join(sorted(preset.runs, key=int))}')
    base = defaults(preset, seed, presets)
    parser = argparse.ArgumentParser(prog=f'python reproduce/launch.py {name}', allow_abbrev=False,
                                     description=f'{describe(name)}. Defaults shown for seed {seed}.')
    parser.add_argument('--seeds', metavar='LIST|all', help='Run recorded seeds sequentially, e.g. 1,3-5 or all')
    parser.add_argument('--output', type=Path, help='New output directory (default: unique directory under results/)')
    parser.add_argument('--settings', type=Path, help='JSON saved by --show-defaults. Command-line flags take precedence.')
    parser.add_argument('--show-defaults', action='store_true', help='Print effective settings as JSON and exit')
    parser.add_argument('--prepare-only', action='store_true', help='Restore the configured run and stop before execution')
    for key, value in base.items():
        choices = None
        if key == 'seed':
            convert = int
            choices = sorted(map(int, preset.runs))
        elif key == 'target':
            convert = str
            choices = [t['name'] for t in preset.runs[str(seed)]['targets']]
        elif key in ('rl_fraction', 'mutation_fraction'):
            convert = float
        elif isinstance(value, (float, int)):
            convert = positive_seconds if key == 'llm_timeout' else search.positive
        else:
            convert = str
        parser.add_argument('--' + key.replace('_', '-'), type=convert, default=value, choices=choices,
                            help=f"{HELP.get(key, key.replace('_', ' ').capitalize())} (default: {value})")
    extra = saved.keys() - base.keys()
    if extra:
        raise ValueError('Unknown settings: ' + ', '.join(sorted(extra)))
    cli_flags = {token.split('=', 1)[0] for token in argv if token.startswith('--')}
    file_argv = []
    for key, value in saved.items():
        flag = '--' + key.replace('_', '-')
        if flag not in cli_flags:
            file_argv.append(f'{flag}={value}')
    args = parser.parse_args(file_argv + argv)
    values = {k: getattr(args, k) for k in base}
    if name in later.POLICY_PRESETS:
        rl, ga = values['rl_fraction'], values['mutation_fraction']
        if not (0 <= rl <= 1 and 0 <= ga <= 1 and rl + ga <= 1):
            parser.error('Proposal fractions must be nonnegative and sum to at most one.')
    return args, values, {k: v for k, v in values.items() if v != base[k]}


def original(name, output, values, changes, prepare_only):
    args = argparse.Namespace(experiment=name, data_root=ROOT, output=output, seeds=[values['seed']],
                              parallel_runs=1, no_compact=False, model=values.get('model'),
                              dsh_home=Path(values['dsh_home']) if 'model' in values else None,
                              **{k: changes.get(k) for k in SEARCH_FIELDS})
    search.prepare(args)
    if not prepare_only:
        search.run(argparse.Namespace(campaign=output, python=sys.executable, parallel_runs=1))


def independent(output, values, changes, prepare_only):
    import search_analysis
    for arm in ('numerical', 'insertion'):
        arm_values = dict(values)
        arm_changes = {k: v for k, v in changes.items() if k in SEARCH_FIELDS}
        for k in ('search_workers', 'optimization_workers'):
            if arm + '_' + k in changes:
                arm_changes[k] = changes[arm + '_' + k]
        if arm == 'numerical':
            arm_values.pop('model')
            arm_changes = {k: v for k, v in arm_changes.items() if not k.startswith('llm_')}
        original('rpa-' + arm, output / arm, arm_values, arm_changes, prepare_only)
    if not prepare_only:
        seed_dir = Path('jobs') / f"seed-{values['seed']:02d}"
        num = output / 'numerical' / seed_dir
        ins = output / 'insertion' / seed_dir
        threshold = search.read(num / 'search.json')['quality_threshold']
        rows = search_analysis.records(num / 'output')
        rows.extend(search_analysis.direct_records(ins / 'output'))
        topologies, _ = search_analysis.summarize(rows, threshold)
        search.write(output / 'independent.json', dict(seed=values['seed'], threshold=threshold,
                     best_loss=min((r['loss'] for r in rows), default=None), qualifying_topologies=len(topologies)))


def launch(preset, output, values, changes, prepare_only):
    seed = values['seed']
    run = output / 'run'
    if preset.family == 'Paired RPA':
        independent(output, values, changes, prepare_only)
    elif preset.family == 'CRN':
        original(preset.name, run, values, changes, prepare_only)
    elif preset.family == 'GenAI-Net':
        cmd = [sys.executable, str(ROOT / 'reproduce/genainet.py'), 'prepare' if prepare_only else 'run',
               '--task', preset.name, '--seed', str(seed), '--output', str(run)]
        for key, value in changes.items():
            if key in genainet.PARAMETERS:
                cmd.extend(['--' + key.replace('_', '-'), str(value)])
        subprocess.run(cmd, check=True)
    elif preset.family == 'Additional CRN':
        args = argparse.Namespace(experiment=preset.name, seed=seed, output=run, model=values.get('model'),
                                  dsh_home=Path(values['dsh_home']) if 'model' in values else None)
        overrides = {k: v for k, v in changes.items() if k not in ('model', 'dsh_home')}
        later.prepare(args, {preset.name: preset.runs}, changes=overrides)
        if not prepare_only:
            subprocess.run([sys.executable, str(run / 'search_worker.py'), str(run / 'job.json')],
                           cwd=run, env=search.environment(run, run / 'source'), check=True)
    else:
        args = argparse.Namespace(variant=preset.name, output=run, model=values.get('model'),
                                  dsh_home=Path(values['dsh_home']) if 'model' in values else None,
                                  evaluations=values['evaluation_budget'], seed=seed, target=values['target'])
        optics.prepare(args, communication={field: values[k] for k, field in OPTICAL_FIELDS.items() if k in values})
        if not prepare_only:
            methods = ['full', 'optogpt'] if preset.method == 'optogpt' else [preset.method]
            for method in methods:
                args.method = method
                args.live = method not in ('numerical', 'optogpt')
                optics.run(args)


def seed_selection(spec, runs):
    available = sorted(map(int, runs))
    if spec == 'all':
        return available
    selected = set()
    for part in spec.split(','):
        bounds = [int(x) for x in part.split('-')]
        if len(bounds) not in (1, 2):
            raise ValueError(f'Invalid seed range {part!r}')
        first, last = bounds[0], bounds[-1]
        subset = [n for n in available if first <= n <= last]
        if not subset or len(subset) != last - first + 1:
            raise ValueError(f'Seed range {part!r} is outside the recorded cohort')
        selected.update(subset)
    return sorted(selected)


def validate(preset, values, prepare_only):
    if 'evaluation_budget' in values and 'epochs' in values and values['epochs'] * values['batch_size'] > values['evaluation_budget']:
        raise ValueError('Evaluation budget must cover epochs × batch size')
    if preset.family == 'Optics' and values['evaluation_budget'] < 404:
        raise ValueError('Provide at least 404 optical evaluations for the four-start reference fit')
    if 'model' in values:
        home = Path(values['dsh_home']).expanduser().resolve()
        if not prepare_only and not home.is_dir():
            raise ValueError(f'Harness profile directory missing: {home}. See the README setup instructions.')
        values.update(dsh_home=str(home), model='/'.join(search.model_route(values['model'], home)))


def main():
    presets = catalog()
    parser = argparse.ArgumentParser(description=__doc__, usage='%(prog)s PRESET [options] | --list',
                                     epilog='Use PRESET --help for its editable parameters and recorded defaults.')
    parser.add_argument('--list', action='store_true', help='List every preset')
    if len(sys.argv) == 1 or sys.argv[1].startswith('-'):
        args = parser.parse_args()
        if args.list:
            for name in presets:
                print(f'{name:38} {describe(name)}')
        else:
            parser.print_help()
        return
    name = sys.argv[1]
    if name not in presets:
        parser.error(f'Unknown preset {name!r}. Use --list.')
    preset = presets[name]
    selection = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    group = selection.add_mutually_exclusive_group()
    group.add_argument('--seed', type=int)
    group.add_argument('--seeds')
    selection.add_argument('--settings', type=Path)
    selected, remaining = selection.parse_known_args(sys.argv[2:])
    saved = search.read(selected.settings) if selected.settings else {}
    per_seed = {}
    if isinstance(saved, list):
        for config in saved:
            if not isinstance(config, dict) or type(config.get('seed')) is not int or config['seed'] in per_seed:
                parser.error('A cohort settings file needs one configuration per distinct recorded seed')
            per_seed[config['seed']] = config
        if not per_seed:
            parser.error('The cohort settings file is empty')
    elif not isinstance(saved, dict):
        parser.error('Expected a settings object or a list of seed settings')
    cohort = selected.seeds is not None or (bool(per_seed) and selected.seed is None)
    if selected.seeds is not None:
        seeds = seed_selection(selected.seeds, preset.runs)
    elif selected.seed is not None:
        seeds = [selected.seed]
    elif per_seed:
        seeds = sorted(per_seed)
    else:
        seeds = [saved.get('seed', min(map(int, preset.runs)))]
    plans = []
    for seed in seeds:
        if per_seed and seed not in per_seed:
            parser.error(f'The cohort settings file has no entry for seed {seed}')
        argv = [*remaining, '--seed', str(seed)]
        args, values, changes = options(name, preset, argv, presets, seed, per_seed[seed] if per_seed else saved)
        plans.append((values, changes))
    if args.show_defaults:
        configs = [{'preset': name, **values} for values, _ in plans]
        print(json.dumps(configs if cohort else configs[0], indent=2))
        return
    for values, _ in plans:
        validate(preset, values, args.prepare_only)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S.%fZ')
    label = 'cohort' if cohort else f"seed-{plans[0][0]['seed']}"
    output = (args.output or Path('results') / name / f'{label}-{stamp}').expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    if cohort:
        search.write(output / 'seeds.json', [values['seed'] for values, _ in plans])
    for values, changes in plans:
        destination = output
        if cohort:
            destination = output / f"seed-{values['seed']}"
            destination.mkdir()
        search.write(destination / 'settings.json', {'preset': name, **values})
        print(f'Output: {destination}', flush=True)
        launch(preset, destination, values, changes, args.prepare_only)


if __name__ == '__main__':
    try:
        main()
    except (KeyError, ValueError, OSError, subprocess.CalledProcessError) as exc:
        sys.exit(f'Error: {exc}')
