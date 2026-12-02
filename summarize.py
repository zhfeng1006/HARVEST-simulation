"""Summarize saved three-/five-category runs; never generate or refit data."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import numpy as np
from harvest import metrics, predict_class

PREDICTION_METRICS = ['accuracy', 'ordinal_accuracy', 'mae', 'ordinal_risk', 'cbs']
COMPLEXITY_METRICS = ['effective_dimension', 'union_dimension', 'active_candidates']


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf-8')


def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    fields = list(dict.fromkeys(key for row in rows for key in row))
    rows.sort(key=lambda row: (int(row.get('classes', 0)), int(row.get('repetition', 0))))
    with Path(path).open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_csv(path):
    with Path(path).open(newline='', encoding='utf-8-sig') as handle:
        return list(csv.DictReader(handle))


def summarize_run(folder):
    folder = Path(folder)
    manifest = json.loads((folder / 'run_manifest.json').read_text(encoding='utf-8'))
    config = manifest['configuration']
    rows = read_csv(folder / 'per_replication.csv')
    identifiers = [(int(row['classes']), int(row['repetition'])) for row in rows]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError('Repeated task identifiers in ' + str(folder))
    successful = [row for row in rows if row['status'] == 'success']
    summary, errors = [], []
    for classes in config['classes']:
        selected = [row for row in successful if int(row['classes']) == classes]
        attempted = [row for row in rows if int(row['classes']) == classes]
        for stage, prefix, names in [('before_vest', 'before_', PREDICTION_METRICS),
                                     ('after_vest', '', PREDICTION_METRICS),
                                     ('fitted_weights', '', COMPLEXITY_METRICS)]:
            for metric in names:
                values = np.asarray([float(row[prefix + metric]) for row in selected])
                sd = float(values.std(ddof=1)) if len(values) > 1 else None
                summary.append(dict(classes=classes, stage=stage, metric=metric,
                                    planned=config['replications'], attempted=len(attempted),
                                    successful=len(values), failed=len(attempted)-len(values),
                                    mean=float(values.mean()) if len(values) else None,
                                    sd=sd, mcse=sd/np.sqrt(len(values)) if sd is not None else None))
        for row in selected:
            repetition = int(row['repetition'])
            file = folder / 'repetitions' / f'J{classes}_rep{repetition:04d}_test_predictions.npz'
            with np.load(file, allow_pickle=False) as saved:
                y = saved['y']
                if len(y) != config['n_test']:
                    raise ValueError('Unexpected test sample size: ' + str(file))
                for array, stage, prefix in [('probability_before', 'before_vest', 'before_'),
                                              ('probability_after', 'after_vest', '')]:
                    probability = saved[array]
                    recalculated = metrics(probability, y, config['gamma'], config.get('prediction_rule', 'argmax'))
                    for metric, value in recalculated.items():
                        if abs(value - float(row[prefix + metric])) > 1e-12:
                            raise ValueError('Saved predictions disagree with ' + metric)
                    prediction = predict_class(probability, config.get('prediction_rule', 'argmax'))
                    distance = np.abs(prediction-y)
                    fractions = [float(np.mean(distance == k)) for k in range(classes)]
                    extra = sum((k-2)*fractions[k] for k in range(3, classes))
                    identity = 2-recalculated['accuracy']-recalculated['ordinal_accuracy']+extra
                    tail_identity = sum(float(np.mean(distance >= k)) for k in range(1, classes))
                    residual = recalculated['mae']-identity
                    if abs(residual) > 1e-12 or abs(tail_identity-recalculated['mae']) > 1e-12:
                        raise ValueError('Ordinal error-distance identity failed.')
                    errors.append(dict(classes=classes, repetition=repetition, seed=int(row['seed']),
                                       stage=stage, prediction_rule=config.get('prediction_rule', 'argmax'),
                                       **{f'error_distance_{k}': value for k, value in enumerate(fractions)},
                                       **{f'class_fraction_{k}': float(np.mean(y == k)) for k in range(classes)},
                                       accuracy=recalculated['accuracy'], ordinal_accuracy=recalculated['ordinal_accuracy'],
                                       mae=recalculated['mae'], far_distance_extra=extra,
                                       mae_from_identity=identity, mae_identity_residual=residual))
    error_summary = []
    for classes in config['classes']:
        for stage in ('before_vest', 'after_vest'):
            group = [row for row in errors if row['classes'] == classes and row['stage'] == stage]
            if not group:
                continue
            columns = [*[f'error_distance_{k}' for k in range(classes)],
                       *[f'class_fraction_{k}' for k in range(classes)],
                       'accuracy', 'ordinal_accuracy', 'mae', 'far_distance_extra']
            error_summary.append(dict(classes=classes, stage=stage, successful=len(group),
                                      **{key: float(np.mean([row[key] for row in group])) for key in columns}))
    write_csv(folder / 'summary.csv', summary)
    write_json(folder / 'summary.json', summary)
    write_csv(folder / 'error_histogram.csv', errors)
    write_csv(folder / 'error_histogram_summary.csv', error_summary)
    write_json(folder / 'completion_manifest.json',
               dict(planned=config['replications']*len(config['classes']), attempted=len(rows),
                    successful=len(successful), failed=len(rows)-len(successful)))
    return summary, errors, error_summary


def summarize_study(folder):
    folder = Path(folder)
    summary, errors, error_summary = [], [], []
    for destination in sorted(path.parent for path in folder.glob('J*/run_manifest.json')):
        one_summary, one_errors, one_histogram = summarize_run(destination)
        summary.extend(one_summary); errors.extend(one_errors); error_summary.extend(one_histogram)
    if not summary:
        raise ValueError('No J3/J5 run directories found under ' + str(folder))
    write_csv(folder / 'summary.csv', summary)
    write_json(folder / 'summary.json', summary)
    write_csv(folder / 'error_histogram.csv', errors)
    write_csv(folder / 'error_histogram_summary.csv', error_summary)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', required=True, help='Study output directory or one J3/J5 run directory.')
    args = parser.parse_args()
    folder = Path(args.input)
    if not folder.is_absolute():
        folder = Path(__file__).resolve().parent / folder
    if (folder / 'frozen_config.json').exists():
        result = summarize_run(folder)[0]
    else:
        result = summarize_study(folder)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
