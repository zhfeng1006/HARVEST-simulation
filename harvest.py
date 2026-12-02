"""HARVEST single-block simulation: training-only forests, simplex averaging, VEST."""
from __future__ import annotations

import json
import time
from pathlib import Path
import numpy as np
from scipy import sparse
from scipy.special import expit
import osqp
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split


def seed_int(rng):
    return int(rng.integers(0, 2**31 - 1))


def ordinal_cutpoints(config, classes):
    """Ordered latent cutpoints; the default preserves the prior reconstruction."""
    specified = config.get('cutpoints_by_classes', {})
    explicit = specified.get(str(classes), specified.get(classes))
    if explicit is None:
        scale = float(config.get('cutpoint_scale', 1.))
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError('cutpoint_scale must be finite and positive.')
        index = np.arange(1, classes)
        cutpoints = scale * np.log(index / (classes - index))
    else:
        cutpoints = np.asarray(explicit, dtype=float)
    if cutpoints.shape != (classes - 1,) or not np.all(np.isfinite(cutpoints)) or not np.all(np.diff(cutpoints) > 0):
        raise ValueError('The cutpoints must contain J-1 finite, strictly increasing values.')
    return cutpoints


def generate(config, classes, seed):
    """One coefficient vector, three independent samples sharing that vector."""
    rng = np.random.default_rng(seed)
    p, rho, s = config['p'], config['rho'], config['sparsity']
    covariance = rho ** np.abs(np.arange(p)[:, None] - np.arange(p)[None, :])
    beta = config['signal_scale'] * rng.uniform(.5, 1.5, p)
    beta[rng.random(p) < s] = 0
    cutpoints = ordinal_cutpoints(config, classes)
    samples = []
    for n in (config['n_train'], config['n_validation'], config['n_test']):
        x = rng.multivariate_normal(np.zeros(p), covariance, size=n)
        latent = x @ beta + rng.logistic(0, config['noise_scale'], n)
        y = np.searchsorted(cutpoints, latent, side='left')
        samples.append((x, y))
    return samples, beta


def forest(config, q, seed):
    mode = config.get('max_features_mode', 'sqrt')
    if mode == 'sqrt':
        max_features = max(1, int(np.sqrt(q)))
    elif mode == 'fraction':
        max_features = float(config.get('max_features_fraction', .5))
        if not 0 < max_features <= 1:
            raise ValueError('max_features_fraction must be in (0, 1].')
    elif mode == 'all':
        max_features = 1.
    else:
        raise ValueError('max_features_mode must be sqrt, fraction, or all.')
    return RandomForestClassifier(
        n_estimators=config['n_trees'], max_features=max_features,
        min_samples_leaf=config['min_leaf'], bootstrap=True, criterion='gini',
        random_state=seed, n_jobs=config['forest_jobs'])


def _tree_aligned_probability(tree, forest_classes, x, classes, mode):
    """Map sklearn tree's encoded class positions back to the global class labels."""
    probability = np.zeros((len(x), classes))
    forest_classes = np.asarray(forest_classes).astype(int)
    if mode == 'hard_vote':
        encoded = np.asarray(tree.predict(x)).astype(int)
        probability[np.arange(len(x)), forest_classes[encoded]] = 1.
    elif mode == 'leaf_probability':
        encoded = np.asarray(tree.classes_).astype(int)
        probability[:, forest_classes[encoded]] = tree.predict_proba(x)
    else:
        raise ValueError('forest_probability must be hard_vote or leaf_probability.')
    return probability


def aligned_probability(model, x, classes, mode='leaf_probability'):
    probability = np.zeros((len(x), classes))
    if mode == 'leaf_probability':
        probability[:, model.classes_.astype(int)] = model.predict_proba(x)
    elif mode == 'hard_vote':
        for tree in model.estimators_:
            probability += _tree_aligned_probability(tree, model.classes_, x, classes, mode)
        probability /= len(model.estimators_)
    else:
        raise ValueError('forest_probability must be hard_vote or leaf_probability.')
    return probability


def oob_permutation_importance(model, x, y, classes, seed, mode='leaf_probability'):
    """Decrease in ensemble OOB accuracy; one tree-specific permutation per feature."""
    rng = np.random.default_rng(seed)
    n, p = x.shape
    counts = np.zeros(n, dtype=int)
    baseline = np.zeros((n, classes))
    oob_sets = []
    for tree, sampled in zip(model.estimators_, model.estimators_samples_):
        inbag = np.zeros(n, dtype=bool)
        inbag[sampled] = True
        indices = np.flatnonzero(~inbag)
        oob_sets.append(indices)
        counts[indices] += 1
        if len(indices):
            baseline[indices] += _tree_aligned_probability(tree, model.classes_, x[indices], classes, mode)
    eligible = counts > 0
    baseline_accuracy = np.mean(np.argmax(baseline[eligible], axis=1) == y[eligible])
    importance = np.empty(p)
    for feature in range(p):
        votes = np.zeros((n, classes))
        for tree, indices in zip(model.estimators_, oob_sets):
            if not len(indices):
                continue
            permuted = x[indices].copy()
            permuted[:, feature] = rng.permutation(permuted[:, feature])
            votes[indices] += _tree_aligned_probability(tree, model.classes_, permuted, classes, mode)
        importance[feature] = baseline_accuracy - np.mean(np.argmax(votes[eligible], axis=1) == y[eligible])
    return importance


def candidate_library(x, y, prediction_sets, classes, config, seed):
    rng = np.random.default_rng(seed)
    pilot = forest(config, x.shape[1], seed_int(rng)).fit(x, y)
    mode = config.get('forest_probability', 'leaf_probability')
    importance = oob_permutation_importance(pilot, x, y, classes, seed_int(rng), mode)
    order = np.lexsort((np.arange(x.shape[1]), -importance))
    predictions = [np.empty((len(xx), len(config['candidate_dimensions']), classes)) for xx in prediction_sets]
    for m, q in enumerate(config['candidate_dimensions']):
        selected = order[:q]
        fitted = forest(config, q, seed_int(rng)).fit(x[:, selected], y)
        for output, xx in zip(predictions, prediction_sets):
            output[:, m] = aligned_probability(fitted, xx[:, selected], classes, mode)
    return predictions, {'order': order.tolist(), 'importance': importance.tolist()}


def costs(y, classes, gamma=1.):
    distance = np.abs(y[:, None] - np.arange(classes)[None, :]).astype(float) ** gamma
    return distance / distance.sum(axis=1, keepdims=True)


def objective_components(probability, y, gamma):
    n, m, classes = probability.shape
    truth_probability = probability[np.arange(n), :, y]
    margins = truth_probability[:, None, :] - probability.transpose(0, 2, 1)
    return margins.reshape(n * classes, m), costs(y, classes, gamma).reshape(-1) / n


def project_simplex(weight):
    """Euclidean simplex projection, rowwise for two-dimensional input."""
    value = np.atleast_2d(weight)
    ordered = -np.sort(-value, axis=1)
    cumulative = np.cumsum(ordered, axis=1) - 1
    rank = np.arange(1, value.shape[1] + 1)
    count = np.sum(ordered - cumulative / rank > 0, axis=1)
    threshold = cumulative[np.arange(len(value)), count - 1] / count
    result = np.maximum(value - threshold[:, None], 0)
    return result[0] if weight.ndim == 1 else result


def objective_gradient(weights, margins, cost, dimensions, lambdas, kappas, config, offset=True):
    """Independent objectives in rows; singletons implement model bridge penalty."""
    probability = expit(-(margins @ weights.T) / config['tau'])
    loss = cost @ probability
    derivative = ((-cost[:, None] / config['tau']) * probability * (1 - probability)).T @ margins
    a = config['bridge_offset'] if offset else 0.
    r, epsilon = config['bridge_exponent'], config['epsilon']
    bridge = ((weights + a) ** r - a ** r).sum(axis=1)
    dimension = (dimensions * weights / (weights + epsilon)).sum(axis=1)
    objective = loss + lambdas * bridge + kappas * dimension
    if offset:
        derivative += lambdas[:, None] * r * (weights + a) ** (r - 1)
        derivative += kappas[:, None] * dimensions * epsilon / (weights + epsilon) ** 2
    return objective, derivative


def solve_weight_grid(probability, y, config, seed, pairs=None):
    """Batched exact projected-gradient starts, with individual Armijo searches."""
    rng = np.random.default_rng(seed)
    m = probability.shape[1]
    dimensions = np.asarray(config['candidate_dimensions'], dtype=float)
    pairs = pairs or [(a, b) for a in config['lambda_grid'] for b in config['kappa_grid']]
    initial = np.vstack([np.full(m, 1 / m), np.eye(m), rng.dirichlet(np.ones(m), config['dirichlet_starts'])])
    starts_per_pair = len(initial)
    weights = np.tile(initial, (len(pairs), 1))
    lambdas = np.repeat([v[0] for v in pairs], starts_per_pair)
    kappas = np.repeat([v[1] for v in pairs], starts_per_pair)
    margins, cost = objective_components(probability, y, config['gamma'])
    count = len(weights)
    converged = np.zeros(count, dtype=bool)
    failed = np.zeros(count, dtype=bool)
    iterations = np.zeros(count, dtype=int)
    last_change = np.full(count, np.inf)
    residual = np.full(count, np.inf)
    for iteration in range(config['max_iterations']):
        active = np.flatnonzero(~(converged | failed))
        if not len(active):
            break
        current = weights[active]
        value, gradient = objective_gradient(current, margins, cost, dimensions, lambdas[active], kappas[active], config)
        residual[active] = np.max(np.abs(current - project_simplex(current - gradient)), axis=1)
        done = (residual[active] <= config['gradient_tolerance']) & (last_change[active] <= config['objective_tolerance'])
        converged[active[done]] = True
        active, current, value, gradient = active[~done], current[~done], value[~done], gradient[~done]
        if not len(active):
            continue
        step = np.ones(len(active))
        accepted = np.zeros(len(active), dtype=bool)
        candidate = current.copy()
        next_value = value.copy()
        for backtrack in range(config['max_backtracks']):
            pending = np.flatnonzero(~accepted)
            if not len(pending):
                break
            trial = project_simplex(current[pending] - step[pending, None] * gradient[pending])
            trial_value, _ = objective_gradient(trial, margins, cost, dimensions, lambdas[active[pending]], kappas[active[pending]], config)
            direction = trial - current[pending]
            sufficient = trial_value <= value[pending] + config['armijo'] * np.sum(gradient[pending] * direction, axis=1) + 1e-15
            accepted_now = pending[sufficient]
            candidate[accepted_now] = trial[sufficient]
            next_value[accepted_now] = trial_value[sufficient]
            accepted[accepted_now] = True
            step[pending[~sufficient]] *= .5
        failed[active[~accepted]] = True
        weights[active[accepted]] = candidate[accepted]
        iterations[active] = iteration + 1
        last_change[active] = np.abs(next_value - value) / np.maximum(1., np.abs(value))
    _, final_gradient = objective_gradient(weights, margins, cost, dimensions, lambdas, kappas, config)
    residual = np.max(np.abs(weights - project_simplex(weights - final_gradient)), axis=1)
    original, _ = objective_gradient(weights, margins, cost, dimensions, lambdas, kappas, config, offset=False)
    answers, diagnostics = [], []
    for number, (lam, kap) in enumerate(pairs):
        section = slice(number * starts_per_pair, (number + 1) * starts_per_pair)
        admissible = converged[section] & (np.min(weights[section], axis=1) >= -1e-12) & (np.abs(weights[section].sum(axis=1) - 1) < 1e-10)
        local = np.flatnonzero(admissible)
        # Unoptimized vertices are specified benchmarks, included only when a converged start exists.
        vertices = np.eye(m)
        vertex_value, _ = objective_gradient(vertices, margins, cost, dimensions, np.full(m, lam), np.full(m, kap), config, offset=False)
        if len(local):
            candidates = np.vstack([weights[section][local], vertices])
            values = np.r_[original[section][local], vertex_value]
            winner = int(np.argmin(values))
            answers.append(candidates[winner])
            best = float(values[winner])
        else:
            answers.append(None)
            best = None
        diagnostics.append({
            'lambda': lam, 'kappa': kap, 'converged_starts': int(admissible.sum()),
            'best_original_objective': best, 'vertex_objectives': vertex_value.tolist(),
            'start_objectives': original[section].tolist(), 'start_converged': admissible.tolist(),
            'start_line_search_failure': failed[section].tolist(), 'start_iterations': iterations[section].tolist(),
            'start_projected_residual': residual[section].tolist(),
            'start_relative_change': last_change[section].tolist(),
            'start_weights': weights[section].tolist(), 'global_gap': None,
        })
    return answers, diagnostics


def predict_class(probability, rule='argmax'):
    """Ordinal class decisions, choosing the lower class when the rule ties."""
    probability = np.asarray(probability)
    if probability.ndim != 2 or probability.shape[1] == 0:
        raise ValueError('probability must have shape (observations, classes).')
    if rule == 'argmax':
        return np.argmax(probability, axis=1)
    if rule == 'median':
        return np.argmax(np.cumsum(probability, axis=1) >= .5, axis=1)
    if rule == 'rounded_mean':
        mean = probability @ np.arange(probability.shape[1])
        return np.clip(np.ceil(mean - .5), 0, probability.shape[1] - 1).astype(int)
    raise ValueError('prediction_rule must be argmax, median, or rounded_mean.')


def metrics(probability, y, gamma=1., prediction_rule='argmax'):
    classes = probability.shape[1]
    prediction = predict_class(probability, prediction_rule)
    error = np.abs(prediction - y)
    truth = probability[np.arange(len(y)), y]
    risk = np.sum(costs(y, classes, gamma) * (truth[:, None] <= probability), axis=1).mean()
    cumulative = np.cumsum(probability, axis=1)[:, :-1]
    indicator = y[:, None] <= np.arange(classes - 1)[None, :]
    return {'accuracy': float(np.mean(error == 0)), 'ordinal_accuracy': float(np.mean(error <= 1)),
            'mae': float(error.mean()), 'ordinal_risk': float(risk), 'cbs': float(np.mean((cumulative - indicator) ** 2))}


def pava(vector):
    levels, counts = [], []
    for value in vector:
        levels.append(float(value)); counts.append(1)
        while len(levels) > 1 and levels[-2] > levels[-1]:
            total = counts[-2] + counts[-1]
            pooled = (levels[-2] * counts[-2] + levels[-1] * counts[-1]) / total
            levels[-2:] = [pooled]; counts[-2:] = [total]
    return np.repeat(levels, counts)


def fit_vest(probability, y, delta):
    """Exact knot-based convex QP, global trust bounds, sample cross-threshold order."""
    cumulative = np.cumsum(probability, axis=1)[:, :-1]
    n, thresholds = cumulative.shape
    knots, locations, offsets = [], [], [0]
    for ell in range(thresholds):
        knot = np.unique(np.r_[0., cumulative[:, ell], 1.])
        knots.append(knot)
        locations.append(np.searchsorted(knot, cumulative[:, ell]))
        offsets.append(offsets[-1] + len(knot))
    size = offsets[-1]
    diagonal = np.zeros(size); linear = np.zeros(size)
    lower, upper = np.zeros(size), np.ones(size)
    rows, columns, values, lbound, ubound = [], [], [], [], []
    def constraint(indices, coefficients, lo, hi):
        row = len(lbound)
        rows.extend([row] * len(indices)); columns.extend(indices); values.extend(coefficients)
        lbound.append(lo); ubound.append(hi)
    for ell, knot in enumerate(knots):
        base = offsets[ell]
        global_locations = base + locations[ell]
        np.add.at(diagonal, global_locations, 2. / (n * thresholds))
        np.add.at(linear, global_locations, -2. * (y <= ell) / (n * thresholds))
        lower[base:offsets[ell + 1]] = np.maximum(0., knot - delta)
        upper[base:offsets[ell + 1]] = np.minimum(1., knot + delta)
        for j in range(len(knot)):
            constraint([base + j], [1.], lower[base + j], upper[base + j])
        for j in range(len(knot) - 1):
            constraint([base + j, base + j + 1], [1., -1.], -np.inf, 0.)
    for ell in range(thresholds - 1):
        for i in range(n):
            constraint([offsets[ell] + locations[ell][i], offsets[ell + 1] + locations[ell + 1][i]], [1., -1.], -np.inf, 0.)
    matrix = sparse.csc_matrix((values, (rows, columns)), shape=(len(lbound), size))
    qp = osqp.OSQP()
    qp.setup(P=sparse.diags(diagonal, format='csc'), q=linear, A=matrix,
             l=np.asarray(lbound), u=np.asarray(ubound), eps_abs=1e-9, eps_rel=1e-9,
             max_iter=100000, polishing=True, verbose=False)
    result = qp.solve(raise_error=False)
    if result.info.status_val not in (1, 2):
        raise RuntimeError('VEST QP status: ' + result.info.status)
    prediction = matrix @ result.x
    violation = max(float(np.max(np.maximum(np.asarray(lbound) - prediction, 0))), float(np.max(np.maximum(prediction - np.asarray(ubound), 0))))
    if violation > 1e-7:
        raise RuntimeError(f'VEST constraint residual {violation}')
    maps = [(knot, result.x[offsets[ell]:offsets[ell + 1]]) for ell, knot in enumerate(knots)]
    return maps, {'status': result.info.status, 'iterations': result.info.iter, 'primal_residual': result.info.prim_res,
                  'dual_residual': result.info.dual_res, 'constraint_violation': violation,
                  'knots': [v.tolist() for v in knots], 'values': [v[1].tolist() for v in maps]}


def apply_vest(probability, maps):
    original = np.cumsum(probability, axis=1)[:, :-1]
    mapped = np.column_stack([np.interp(original[:, ell], knot, value) for ell, (knot, value) in enumerate(maps)])
    calibrated = np.clip(np.array([pava(row) for row in mapped]), 0, 1)
    output = np.diff(np.column_stack([np.zeros(len(probability)), calibrated, np.ones(len(probability))]), axis=1)
    return output


def run_repetition(config, classes, repetition, output):
    started = time.perf_counter()
    output = Path(output); output.mkdir(parents=True, exist_ok=True)
    seed = config['master_seed'] + classes * 100000 + repetition * 1009
    rng = np.random.default_rng(seed)
    prediction_rule = config.get('prediction_rule', 'argmax')
    samples, beta = generate(config, classes, seed_int(rng))
    (x, y), (x_validation, y_validation), (x_test, y_test) = samples
    if min(np.bincount(y, minlength=classes)) < 6:
        raise RuntimeError('Insufficient training observations in at least one class.')
    pairs = [(a, b) for a in config['lambda_grid'] for b in config['kappa_grid']]
    scores = np.zeros((len(pairs), 3)); available = np.ones(len(pairs), dtype=bool)
    diagnostics = {'classes': classes, 'repetition': repetition, 'seed': seed, 'beta': beta.tolist(), 'folds': []}
    folds = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed_int(rng))
    for fold, (inner_train, inner_test) in enumerate(folds.split(x, y)):
        base, weight = train_test_split(inner_train, test_size=.2, stratify=y[inner_train], random_state=seed_int(rng))
        prediction, screening = candidate_library(x[base], y[base], [x[weight], x[inner_test]], classes, config, seed_int(rng))
        fitted, solutions = solve_weight_grid(prediction[0], y[weight], config, seed_int(rng))
        for k, weights in enumerate(fitted):
            if weights is None:
                available[k] = False; continue
            evaluation = metrics(np.einsum('nmj,m->nj', prediction[1], weights), y[inner_test], config['gamma'], prediction_rule)
            scores[k, 0] += len(inner_test) * evaluation['ordinal_risk'] / len(y)
            scores[k, 1] += len(inner_test) * evaluation['cbs'] / len(y)
            scores[k, 2] += np.sum(np.asarray(config['candidate_dimensions']) * weights / (weights + config['epsilon'])) / 3
        diagnostics['folds'].append({'fold': fold, 'base_indices': base.tolist(), 'weight_indices': weight.tolist(), 'evaluation_indices': inner_test.tolist(), 'screening': screening, 'solutions': solutions})
        print(f'J={classes} rep={repetition} inner_fold={fold + 1} elapsed={time.perf_counter() - started:.1f}s', flush=True)
    eligible = np.flatnonzero(available)
    if not len(eligible):
        raise RuntimeError('No penalty pair has converged fits on all three folds.')
    chosen = min(eligible, key=lambda k: tuple(scores[k]) + pairs[k])
    selected_pair = pairs[chosen]
    val_indices = np.arange(len(y_validation))
    weight_indices, calibration_indices = train_test_split(val_indices, test_size=.5, stratify=y_validation, random_state=seed_int(rng))
    prediction, screening = candidate_library(x, y, [x_validation[weight_indices], x_validation[calibration_indices], x_test], classes, config, seed_int(rng))
    weights, solution = solve_weight_grid(prediction[0], y_validation[weight_indices], config, seed_int(rng), pairs=[selected_pair])
    if weights[0] is None:
        raise RuntimeError('Selected outer weight fit failed to converge.')
    weights = weights[0]
    calibration_probability = np.einsum('nmj,m->nj', prediction[1], weights)
    test_probability = np.einsum('nmj,m->nj', prediction[2], weights)
    maps, calibration_diagnostics = fit_vest(calibration_probability, y_validation[calibration_indices], config['delta'])
    calibrated = apply_vest(test_probability, maps)
    maximum_change = np.max(np.abs(np.cumsum(calibrated, axis=1) - np.cumsum(test_probability, axis=1)))
    if maximum_change > config['delta'] + 1e-7:
        raise RuntimeError('Calibration violates uniform trust bound.')
    diagnostics.update({'tuning_scores': scores.tolist(), 'tuning_eligible': available.tolist(), 'selected_pair': selected_pair,
                        'outer_screening': screening, 'outer_solution': solution[0], 'weight_indices': weight_indices.tolist(),
                        'calibration_indices': calibration_indices.tolist(), 'vest': calibration_diagnostics,
                        'test_maximum_cumulative_change': float(maximum_change)})
    result = {'classes': classes, 'repetition': repetition, 'seed': seed, 'status': 'success',
              'lambda': selected_pair[0], 'kappa': selected_pair[1],
              'effective_dimension': float(np.sum(np.asarray(config['candidate_dimensions']) * weights / (weights + config['epsilon']))),
              'union_dimension': int(max([q for q, w in zip(config['candidate_dimensions'], weights) if w > .01], default=0)),
              'active_candidates': int(np.sum(weights > .01)),
              'elapsed_seconds': time.perf_counter() - started, **metrics(calibrated, y_test, config['gamma'], prediction_rule)}
    result.update({'before_' + name: value for name, value in metrics(test_probability, y_test, config['gamma'], prediction_rule).items()})
    diagnostics['result'] = result
    stem = f'J{classes}_rep{repetition:04d}'
    (output / (stem + '.json')).write_text(json.dumps(diagnostics, indent=2, allow_nan=False), encoding='utf-8')
    np.savez_compressed(output / (stem + '_test_predictions.npz'), y=y_test, probability_before=test_probability, probability_after=calibrated, weights=weights, beta=beta)
    return result
