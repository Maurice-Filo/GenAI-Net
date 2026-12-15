"""Prepare an individually recorded CRN run from its frozen code and arguments."""
import argparse
import ast
import json
import os
from pathlib import Path
import shutil

import search

ROOT = Path(__file__).resolve().parents[1]


def object_bytes(key):
    path = ROOT / 'references/files' / key
    if search.digest(path) != key:
        raise ValueError(f'Damaged reference file {key}')
    return path.read_bytes()


def install_tree(mapping, directory):
    for name, key in mapping.items():
        path = directory / name
        if not path.resolve().is_relative_to(directory.resolve()):
            raise ValueError(f'Invalid source path {name}')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(object_bytes(key))
        if name in ('tools/dsh_bwrap_resolved_tmp.sh', 'tools/install_harness.sh'):
            path.chmod(0o755)


# These are numerical parameters accepted by the archived runners. Some runners
# keep epochs and budget in a separate exploration config, others use arguments.
RUNNER_PARAMETERS = {
    'epochs', 'batch_size', 'workers', 'search_workers', 'optimization_workers',
    'llm_every', 'llm_candidates', 'llm_timeout', 'numerical_updates', 'llm_updates',
    'embedding_size', 'queue_capacity', 'optimize_per_epoch',
}


POLICY_PRESETS = {'logic50-logic-full', 'logic50-logic-full-no-policy'}


def parameters(record, experiment):
    args = record['args']
    config = {}
    if '--exploration-config' in args:
        template = args[args.index('--exploration-config') + 1].removeprefix('{job}/')
        values = json.loads(object_bytes(record['inputs'][template]))
        keys = ['epochs', 'batch_size', 'evaluation_budget']
        if experiment in POLICY_PRESETS:
            keys.extend(['rl_fraction', 'mutation_fraction'])
        config = {k: values[k] for k in keys}

    # Read literal argparse defaults from the exact per-seed source without
    # importing its scientific dependencies or assuming every runner has the same flags.
    sources = json.loads(object_bytes(record['sources']))
    runner = record['module'].replace('.', '/') + '.py'
    cli = {}
    for node in ast.walk(ast.parse(object_bytes(sources[runner]))):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == 'add_argument' and node.args and isinstance(node.args[0], ast.Constant)):
            continue
        flag = node.args[0].value
        name = flag.removeprefix('--').replace('-', '_')
        if name not in RUNNER_PARAMETERS or (name.startswith('llm_') and not record['harness']):
            continue
        if flag in args:
            value = args[args.index(flag) + 1]
            cli[name] = float(value) if name == 'llm_timeout' else int(value)
        else:
            default = next((kw.value for kw in node.keywords if kw.arg == 'default'), None)
            if isinstance(default, ast.Constant) and type(default.value) in (int, float):
                cli[name] = default.value
    return config, cli


def prepare(a, catalog, *, changes=None):
    rec = catalog[a.experiment][str(a.seed)]
    home = a.dsh_home
    if rec['harness'] and (home is None or a.model is None):
        raise ValueError('This experiment requires --model PROVIDER/MODEL and --dsh-home.')
    output = a.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    source = output / 'source'
    source.mkdir()
    for key in ('RL4CRN', 'comparisons', 'tools', 'numerical_runtime'):
        shutil.copytree(ROOT / key, source / key, ignore=shutil.ignore_patterns('__pycache__'))
    shutil.copy2(ROOT / 'setup.py', source / 'setup.py')
    baseline = ROOT / 'comparisons/search_exploration/baseline'
    archive = baseline / 'scientific_source.tar.gz'
    if search.digest(archive) != search.read(baseline / 'manifest.json')['archive_sha256']:
        raise ValueError('Damaged scientific baseline')
    search.unpack(archive, source)
    install_tree(json.loads(object_bytes(rec['sources'])), source)
    julia = source / 'recorded-julia'
    install_tree(json.loads(object_bytes(rec['julia'])), julia)
    for name, key in rec['inputs'].items():
        install_tree({name:key}, output if name.startswith('config/') else source)
    argv = [arg.format(output=output/'output', source=source, job=output, julia=julia,
                       dsh_home=home.resolve() if home else output/'unused-profile') for arg in rec['args']]
    overrides = {}
    if changes:
        config_defaults, cli_defaults = parameters(rec, a.experiment)
        config_changes = {}
        for name, value in changes.items():
            if name in config_defaults:
                old = config_defaults[name]
                config_changes[name] = value
            else:
                old = cli_defaults[name]
                flag = '--' + name.replace('_', '-')
                if flag in argv:
                    argv[argv.index(flag) + 1] = str(value)
                else:
                    argv.extend([flag, str(value)])
            overrides[name] = {'reference': old, 'effective': value}
        if config_changes:
            path = Path(argv[argv.index('--exploration-config') + 1])
            config = search.read(path)
            config.update(config_changes)
            search.write(path, config)
    provider, model = search.model_route(a.model, home) if rec['harness'] else (None, None)
    sources = {str(p.relative_to(source)): search.digest(p) for p in sorted(source.rglob('*')) if p.is_file()}
    inputs = {str(p.relative_to(output)): search.digest(p) for p in (output/'config').glob('*') if p.is_file()}
    job = dict(seed=a.seed, experiment=a.experiment, module=rec['module'], argv=argv,
               provider=provider, model=model, harness=rec['harness'], overrides=overrides, reference_run=a.experiment,
               source_hashes=sources, input_hashes=inputs)
    search.write(output/'job.json',job)
    for name in ('search_worker.py','search_transport.py'):
        shutil.copy2(ROOT/'reproduce'/name, output/name)
    print(f'Prepared {a.experiment} seed {a.seed}. Launch using python "{output}/search_worker.py" "{output}/job.json".')


def main():
    catalog = search.read(ROOT/'references/later.json')
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list')
    q = sub.add_parser('prepare')
    q.add_argument('--experiment', choices=sorted(catalog), required=True)
    q.add_argument('--seed', required=True, type=int)
    q.add_argument('--output', required=True, type=Path)
    q.add_argument('--model')
    q.add_argument('--dsh-home', type=Path, default=os.getenv('DSH_HOME'))
    a = parser.parse_args()
    if a.command == 'list':
        for name, runs in catalog.items():
            seeds = sorted(map(int,runs))
            print(f'{name:36} seeds {seeds[0]}–{seeds[-1]}')
    else:
        if str(a.seed) not in catalog[a.experiment]:
            parser.error('This seed was not used in the selected cohort.')
        prepare(a,catalog)


if __name__ == '__main__':
    main()
