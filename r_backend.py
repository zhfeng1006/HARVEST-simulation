"""Native R randomForest candidate libraries, exchanged through local CSV files."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent


def source_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resolve_rscript(config):
    requested = config.get('rscript_path') or os.environ.get('HARVEST_RSCRIPT') or 'Rscript'
    explicit = Path(str(requested)).expanduser()
    if explicit.is_file():
        return str(explicit.resolve())
    discovered = shutil.which(str(requested))
    if discovered:
        return str(Path(discovered).resolve())
    raise FileNotFoundError('Rscript was not found. Set --rscript or HARVEST_RSCRIPT.')


def _read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def _new_audit_directory(config, seed):
    root = config.get('r_backend_audit_root')
    if not root:
        return None
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    number = 1
    while True:
        path = root / f'call_{number:02d}_seed{seed}'
        try:
            path.mkdir()
            return path
        except FileExistsError:
            number += 1


def _save_matrix(path, value):
    value = np.asarray(value, dtype=float)
    header = ','.join(f'x{index}' for index in range(value.shape[1]))
    np.savetxt(path, value, delimiter=',', fmt='%.17g', header=header, comments='', encoding='utf-8')


def candidate_library(x, y, prediction_sets, classes, config, seed):
    """Signature-compatible replacement for harvest.candidate_library."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=int)
    prediction_sets = [np.asarray(value, dtype=float) for value in prediction_sets]
    dimensions = [int(value) for value in config['candidate_dimensions']]
    if x.ndim != 2 or len(y) != len(x) or not np.all(np.isfinite(x)):
        raise ValueError('Training predictors and outcomes are inconsistent or nonfinite.')
    if not np.array_equal(np.unique(y), np.arange(classes)):
        raise ValueError('Native randomForest requires all declared outcome classes in training.')
    if any(value.ndim != 2 or value.shape[1] != x.shape[1] or not len(value)
           or not np.all(np.isfinite(value)) for value in prediction_sets):
        raise ValueError('Prediction matrices must be nonempty and have the training feature columns.')
    if not dimensions or min(dimensions) < 1 or max(dimensions) > x.shape[1]:
        raise ValueError('Candidate dimensions exceed the available predictors.')
    if config.get('forest_probability') != 'hard_vote':
        raise ValueError('This backend uses native randomForest hard-vote probabilities.')
    if config.get('max_features_mode', 'sqrt') != 'sqrt':
        raise ValueError('This native alignment fixes mtry=floor(sqrt(q)).')
    executable = resolve_rscript(config)
    script = ROOT / 'r_forest_library.R'
    if not script.is_file():
        raise FileNotFoundError(script)
    audit = _new_audit_directory(config, seed)
    status = {'backend': 'R randomForest', 'library_seed': int(seed),
              'rscript_path': executable, 'r_script_sha256': source_hash(script),
              'importance_type': 1, 'importance_scale': True,
              'importance_scale_status': 'Explicit default assumption; original historical scale unverified.',
              'candidate_dimensions': dimensions,
              'r_nodesize': int(config.get('r_nodesize', 5)), 'status': 'pending'}
    # Keep CSV exchange inside the writable project, including in managed sandboxes.
    temporary_root = (ROOT / '_r_exchange_tmp').resolve()
    if temporary_root.parent != ROOT.resolve():
        raise RuntimeError('R exchange directory escaped the project root.')
    temporary_root.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='harvest-r-library-', dir=str(temporary_root)) as temporary:
        exchange = Path(temporary)
        try:
            _save_matrix(exchange / 'train_x.csv', x)
            np.savetxt(exchange / 'train_y.csv', y, delimiter=',', fmt='%d', header='y',
                       comments='', encoding='utf-8')
            with (exchange / 'prediction_manifest.csv').open('w', newline='', encoding='utf-8') as handle:
                writer = csv.DictWriter(handle, fieldnames=['set_id', 'file', 'nrow', 'p'])
                writer.writeheader()
                for index, value in enumerate(prediction_sets):
                    filename = f'input_prediction_{index}.csv'
                    _save_matrix(exchange / filename, value)
                    writer.writerow(dict(set_id=index, file=filename, nrow=len(value), p=value.shape[1]))
            command = [executable, '--vanilla', str(script), str(exchange), str(int(seed)),
                       str(int(classes)), str(int(config['n_trees'])),
                       str(int(config.get('r_nodesize', 5))), ','.join(map(str, dimensions))]
            environment = os.environ.copy()
            if config.get('r_libs_user'):
                environment['R_LIBS_USER'] = str(config['r_libs_user'])
            # Use the Windows/R installation's native locale rather than inherited C.UTF-8.
            environment['LC_ALL'] = ''
            environment['LANG'] = ''
            status['r_libs_user'] = environment.get('R_LIBS_USER', '')
            status['command_arguments'] = command
            process = subprocess.run(command, cwd=str(exchange), env=environment,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                     text=True, encoding='utf-8', errors='replace',
                                     timeout=float(config.get('r_timeout_seconds', 900)),
                                     check=False, shell=False)
            (exchange / 'R_stdout.txt').write_text(process.stdout, encoding='utf-8')
            (exchange / 'R_stderr.txt').write_text(process.stderr, encoding='utf-8')
            status.update(returncode=process.returncode, stdout=process.stdout, stderr=process.stderr)
            if process.returncode:
                raise RuntimeError(f'Native randomForest library failed with exit {process.returncode}: '
                                   + process.stderr[-2000:])
            importance_rows = _read_csv(exchange / 'importance.csv')
            order_rows = _read_csv(exchange / 'order.csv')
            importance = np.empty(x.shape[1])
            for row in importance_rows:
                importance[int(row['feature_index0'])] = float(row['importance'])
            order = np.asarray([int(row['feature_index0']) for row in order_rows], dtype=int)
            if not np.array_equal(np.sort(order), np.arange(x.shape[1])):
                raise RuntimeError('R returned an invalid feature permutation.')
            if not np.all(np.isfinite(importance)):
                raise RuntimeError('R returned nonfinite permutation importance values.')
            if not np.array_equal(order, np.lexsort((np.arange(len(importance)), -importance))):
                raise RuntimeError('R feature order does not match stable descending importance.')
            predictions = []
            for index, value in enumerate(prediction_sets):
                path = exchange / f'prediction_{index}.csv'
                flattened = np.loadtxt(path, delimiter=',', skiprows=1, ndmin=2, encoding='utf-8')
                if flattened.shape != (len(value), len(dimensions) * classes):
                    raise RuntimeError('R returned a prediction matrix with an unexpected shape.')
                probability = flattened.reshape(len(value), len(dimensions), classes)
                if not np.all(np.isfinite(probability)) or np.min(probability) < -1e-12:
                    raise RuntimeError('R returned invalid vote probabilities.')
                if np.max(np.abs(probability.sum(axis=2) - 1.)) > 1e-9:
                    raise RuntimeError('R vote probabilities do not sum to one.')
                predictions.append(probability)
            metadata = {row['key']: row['value'] for row in _read_csv(exchange / 'metadata.csv')}
            status.update(status='success', runtime_metadata=metadata,
                          session_info=(exchange / 'sessionInfo.txt').read_text(encoding='utf-8-sig'),
                          rng_states=_read_csv(exchange / 'rng_states.csv'),
                          order=order.tolist(), importance=importance.tolist())
            if audit:
                status['exchange_archive'] = str(audit.resolve())
            return predictions, status
        except Exception as error:
            status.update(status='failure', error=repr(error))
            raise
        finally:
            (exchange / 'exchange_manifest.json').write_text(
                json.dumps(status, indent=2, allow_nan=False), encoding='utf-8')
            if audit:
                for path in exchange.iterdir():
                    if path.is_file():
                        shutil.copy2(path, audit / path.name)
