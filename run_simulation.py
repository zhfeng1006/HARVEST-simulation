"""Run independently seeded HARVEST repetitions with native R candidates."""
from __future__ import annotations

import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '1'

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import shutil
import sys
import time
import traceback

import numpy as np
from threadpoolctl import threadpool_limits
import harvest
import r_backend
from simulation import simulation_configuration
from summarize import summarize_study, write_csv, write_json


ROOT = Path(__file__).resolve().parent
CORE_SHA256 = '032f6835c9bced1ae7c495bb11aabfe45a0b472afd5cdacb39e15edfb1d52e7e'
PACKAGES = ['numpy', 'scipy', 'scikit-learn', 'osqp', 'joblib', 'threadpoolctl']


def source_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def positive_integer(text):
    value = int(text)
    if value < 1:
        raise argparse.ArgumentTypeError('A positive integer is required.')
    return value


def validate_configuration(config, classes):
    if classes not in (3, 5) or config['classes'] != [classes]:
        raise ValueError('Each configuration must declare its matching single J=3 or J=5 setting.')
    for key in ('replications', 'n_train', 'n_validation', 'n_test', 'n_trees'):
        if not isinstance(config[key], int) or isinstance(config[key], bool) or config[key] < 1:
            raise ValueError(key + ' must be a positive integer.')
    if not isinstance(config['master_seed'], int) or config['master_seed'] < 0:
        raise ValueError('master_seed must be a nonnegative integer.')
    if config.get('backend') != 'native_R_randomForest':
        raise ValueError('This code package uses the native_R_randomForest backend.')
    if config.get('forest_probability') != 'hard_vote' or config.get('max_features_mode') != 'sqrt':
        raise ValueError('Native candidates require hard votes and the sqrt mtry rule.')
    if config.get('r_nodesize', 5) != 5:
        raise ValueError('Native randomForest nodesize is fixed at five.')
    if config.get('importance_type', 1) != 1 or config.get('importance_scale', True) is not True:
        raise ValueError('The native ranking uses importance(type=1, scale=TRUE).')
    if not config['candidate_dimensions'] or max(config['candidate_dimensions']) > config['p']:
        raise ValueError('Candidate dimensions must fit the input dimension.')
    if any(not np.isfinite(config[key]) or config[key] <= 0 for key in ('tau', 'epsilon', 'noise_scale')):
        raise ValueError('Temperature, epsilon and noise scale must be positive and finite.')
    harvest.ordinal_cutpoints(config, classes)
    if source_hash(ROOT / 'harvest.py') != CORE_SHA256:
        raise ValueError('The frozen HARVEST method implementation has changed.')


def load_configurations(args):
    requested = [3, 5] if args.classes == 'both' else [int(args.classes)]
    location = Path(args.config) if args.config else None
    if location is not None and not location.is_absolute():
        location = ROOT / location
    configs, sources = {}, {}
    for classes in requested:
        if location is None:
            file = None
            config = simulation_configuration(classes)
        else:
            file = location / f'J{classes}.json' if location.is_dir() else location
            config = json.loads(file.read_text(encoding='utf-8-sig'))
        if args.reps is not None:
            config['replications'] = args.reps
        if args.master_seed is not None:
            config['master_seed'] = args.master_seed
        if args.rscript:
            config['rscript_path'] = args.rscript
        if args.r_libs:
            config['r_libs_user'] = str(Path(args.r_libs).expanduser().resolve())
        validate_configuration(config, classes)
        configs[classes], sources[classes] = config, file
    seeds = [config['master_seed'] + classes * 100000 + rep * 1009
             for classes, config in configs.items() for rep in range(config['replications'])]
    if len(seeds) != len(set(seeds)):
        raise ValueError('Selected configurations produce duplicate repetition seeds.')
    return configs, sources


def one_repetition(task):
    classes, config, repetition, folder, keep_exchange = task
    folder = Path(folder)
    configured = dict(config)
    if keep_exchange:
        configured['r_backend_audit_root'] = str(folder / 'r_libraries' / f'J{classes}_rep{repetition:04d}')
    else:
        configured.pop('r_backend_audit_root', None)
    harvest.candidate_library = r_backend.candidate_library
    started = time.perf_counter()
    try:
        with threadpool_limits(limits=1):
            result = harvest.run_repetition(configured, classes, repetition, folder / 'repetitions')
    except Exception as error:
        result = dict(classes=classes, repetition=repetition,
                      seed=config['master_seed'] + classes * 100000 + repetition * 1009,
                      status='failure', error=repr(error), elapsed_seconds=time.perf_counter() - started)
        write_json(folder / f'failure_J{classes}_{repetition:04d}.json',
                   dict(result=result, traceback=traceback.format_exc()))
    return classes, result


def run_study(configurations, configuration_sources, output, workers, keep_exchange=False):
    output = Path(output)
    if not output.is_absolute():
        output = ROOT / output
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise RuntimeError('Use a new or empty output directory: ' + str(output))
    for config in configurations.values():
        config['rscript_path'] = r_backend.resolve_rscript(config)
        config['r_libs_user'] = config.get('r_libs_user') or os.environ.get('R_LIBS_USER', '')
    output.mkdir(parents=True, exist_ok=True)
    archive = output / 'executed_source'
    archive.mkdir()
    filenames = ['mainFunction.py', 'mainFunction.R', 'simulation.py', 'run_simulation.py',
                 'harvest.py', 'r_backend.py', 'r_forest_library.R', 'summarize.py',
                 'requirements.txt', 'README.md']
    hashes = {}
    for name in filenames:
        shutil.copy2(ROOT / name, archive / name)
        hashes[name] = source_hash(ROOT / name)
    for classes, file in configuration_sources.items():
        if file is None:
            continue
        archived = archive / 'config' / f'J{classes}.json'
        archived.parent.mkdir(exist_ok=True)
        shutil.copy2(file, archived)
        hashes[f'config/J{classes}.json'] = source_hash(file)
    tasks, rows, manifests = [], {classes: [] for classes in configurations}, {}
    package_versions = {name: importlib.metadata.version(name) for name in PACKAGES}
    for classes, config in configurations.items():
        folder = output / f'J{classes}'
        (folder / 'repetitions').mkdir(parents=True)
        write_json(folder / 'frozen_config.json', config)
        frozen = archive / 'effective_config' / f'J{classes}.json'
        frozen.parent.mkdir(exist_ok=True)
        shutil.copy2(folder / 'frozen_config.json', frozen)
        manifest = dict(configuration=config, executed_source_directory='../executed_source',
                        source_sha256=hashes, configuration_sha256=source_hash(folder / 'frozen_config.json'),
                        python=sys.version, platform=platform.platform(), packages=package_versions,
                        numeric_threads=1, workers=workers, keep_r_exchange=keep_exchange,
                        seed_rule='master_seed + classes*100000 + repetition*1009',
                        tasks=[dict(classes=classes, repetition=rep,
                                    seed=config['master_seed'] + classes * 100000 + rep * 1009)
                               for rep in range(config['replications'])])
        manifests[f'J{classes}'] = manifest
        write_json(folder / 'run_manifest.json', manifest)
        tasks += [(classes, config, rep, str(folder), keep_exchange) for rep in range(config['replications'])]
    write_json(output / 'run_manifest.json', dict(started_utc=datetime.now(timezone.utc).isoformat(),
               core_sha256=CORE_SHA256, source_sha256=hashes, configurations=manifests,
               planned=len(tasks), workers=workers))
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        submitted = {pool.submit(one_repetition, task): task for task in tasks}
        for future in as_completed(submitted):
            task = submitted[future]
            try:
                classes, result = future.result()
            except Exception as error:
                classes, config, rep, folder, _ = task
                result = dict(classes=classes, repetition=rep,
                              seed=config['master_seed'] + classes * 100000 + rep * 1009,
                              status='failure', error=repr(error))
                write_json(Path(folder) / f'worker_failure_J{classes}_{rep:04d}.json',
                           dict(result=result, traceback=traceback.format_exc()))
            rows[classes].append(result)
            write_csv(output / f'J{classes}' / 'per_replication.csv', rows[classes])
            write_csv(output / 'per_replication.csv', [row for group in rows.values() for row in group])
            print(json.dumps(dict(completed=sum(map(len, rows.values())), planned=len(tasks),
                                  classes=classes, result=result)), flush=True)
    summarize_study(output)
    completion = dict(completed_utc=datetime.now(timezone.utc).isoformat(),
                      elapsed_seconds=time.perf_counter()-started, planned=len(tasks),
                      attempted=sum(map(len, rows.values())),
                      successful=sum(row['status'] == 'success' for group in rows.values() for row in group),
                      failed=sum(row['status'] != 'success' for group in rows.values() for row in group))
    write_json(output / 'completion_manifest.json', completion)
    print(json.dumps(completion), flush=True)
    return completion


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--classes', choices=['3', '5', 'both'], default='both')
    parser.add_argument('--config', '--config-dir', help='Optional configuration JSON file or directory; defaults to the settings in simulation.py.')
    parser.add_argument('--reps', type=positive_integer, help='Number of repetitions, e.g. 20 or 500; otherwise use each configuration.')
    parser.add_argument('--workers', type=positive_integer, default=4)
    parser.add_argument('--master-seed', type=int)
    parser.add_argument('--rscript', help='Rscript executable; defaults to HARVEST_RSCRIPT or PATH.')
    parser.add_argument('--r-libs', help='Optional R package library directory.')
    parser.add_argument('--output', default='results/replay', help='New or empty output directory.')
    parser.add_argument('--keep-r-exchange', action='store_true', help='Also retain every R input/output CSV and native RNG state archive.')
    parser.add_argument('--check-config', action='store_true', help='Validate and print the selected configurations without fitting or writing output.')
    args = parser.parse_args(argv)
    configs, sources = load_configurations(args)
    if args.check_config:
        print(json.dumps({f'J{j}': config for j, config in configs.items()}, indent=2, allow_nan=False))
        return
    run_study(configs, sources, args.output, args.workers, args.keep_r_exchange)


if __name__ == '__main__':
    main()
