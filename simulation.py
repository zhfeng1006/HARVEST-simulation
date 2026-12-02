"""HARVEST data generator and simulation settings.

X is centered Gaussian with Sigma[u,v] = rho**abs(u-v). In each repetition,
beta[k] is signal_scale*Uniform(.5,1.5), independently set to zero with
probability sparsity. One beta vector is shared by independent training,
validation and test samples. A logistic latent error with noise_scale and
the configured ordered cutpoints determine the ordinal outcome.

Configurations use either cutpoints_by_classes[str(J)] or cutpoint_scale
times log(j/(J-j)), for j=1,...,J-1. Outcomes are encoded 0,...,J-1.
The three- and five-category settings are defined below.
"""
from copy import deepcopy
from harvest import generate, ordinal_cutpoints, seed_int

__all__ = ['generate', 'ordinal_cutpoints', 'seed_int', 'simulation_configuration']

_COMMON_SETTINGS = {'master_seed': 20270221,
 'replications': 20,
 'p': 20,
 'rho': 0.3,
 'sparsity': 0.5,
 'noise_scale': 1.0,
 'n_train': 500,
 'n_validation': 200,
 'n_test': 1000,
 'n_trees': 500,
 'min_leaf': 5,
 'forest_jobs': 1,
 'candidate_dimensions': [1, 2, 3, 4, 5, 7, 9, 12, 16, 20],
 'gamma': 1.0,
 'bridge_exponent': 0.5,
 'tau': 0.1,
 'epsilon': 0.01,
 'delta': 0.05,
 'bridge_offset': 1e-08,
 'lambda_grid': [0, 0.001, 0.003, 0.01, 0.03],
 'kappa_grid': [0, 0.0003, 0.001, 0.003, 0.01],
 'dirichlet_starts': 20,
 'max_iterations': 10000,
 'gradient_tolerance': 1e-07,
 'objective_tolerance': 1e-09,
 'armijo': 0.0001,
 'max_backtracks': 60,
 'forest_probability': 'hard_vote',
 'max_features_mode': 'sqrt',
 'prediction_rule': 'median',
 'backend': 'native_R_randomForest',
 'r_nodesize': 5,
 'r_timeout_seconds': 900,
 'importance_type': 1,
 'importance_scale': True,
 'reconstruction_stage': 'verification',
 'rscript_path': '',
 'r_libs_user': ''}

_CATEGORY_SETTINGS = {3: {'classes': [3],
     'signal_scale': 2.2,
     'cutpoints_by_classes': {'3': [-0.8169234628027927, 0.8169234628027927]},
     'reconstruction_setting': 'J3_a2.2_symmetric',
     'metadata': {'configuration_status': 'locked_for_independent_verification',
                  'reconstruction_setting': 'J3_a2.2_symmetric',
                  'selected_configuration_sha256': '40e8322b04aa8f57d7f00d24f6306165595dadd3841ee43aef51e52b140ab0dd',
                  'DGP_parameters_reconstructed': ['signal_scale', 'cutpoints_by_classes'],
                  'importance_scaling': 'randomForest package default scale=TRUE; historical value '
                                        'unconfirmed'}},
 5: {'classes': [5],
     'signal_scale': 1.4,
     'cutpoints_by_classes': {'5': [2.8, 4.199999999999999, 5.6, 7.0]},
     'reconstruction_setting': 'J5_a1.4_original',
     'metadata': {'configuration_status': 'locked_for_independent_verification',
                  'reconstruction_setting': 'J5_a1.4_original',
                  'selected_configuration_sha256': '1794166d62de2efba7d63ac932120071e1fc3c5268e2ae46ee9aa18129ef4827',
                  'DGP_parameters_reconstructed': ['signal_scale', 'cutpoints_by_classes'],
                  'importance_scaling': 'randomForest package default scale=TRUE; historical value '
                                        'unconfirmed'}}}


def simulation_configuration(classes):
    """Return an independent copy of the settings for three or five categories."""
    if classes not in _CATEGORY_SETTINGS:
        raise ValueError('The number of categories must be three or five.')
    settings = deepcopy(_COMMON_SETTINGS)
    settings.update(deepcopy(_CATEGORY_SETTINGS[classes]))
    return settings
