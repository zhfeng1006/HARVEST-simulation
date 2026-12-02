"""HARVEST data generator, using the unchanged method implementation.

X is centered Gaussian with Sigma[u,v] = rho**abs(u-v). In each repetition,
beta[k] is signal_scale*Uniform(.5,1.5), independently set to zero with
probability sparsity. One beta vector is shared by independent training,
validation and test samples. A logistic latent error with noise_scale and
the configured ordered cutpoints determine the ordinal outcome.

Configurations use either cutpoints_by_classes[str(J)] or cutpoint_scale
times log(j/(J-j)), for j=1,...,J-1. Outcomes are encoded 0,...,J-1.
No method or generating settings are duplicated here.
"""
from harvest import generate, ordinal_cutpoints, seed_int

__all__ = ['generate', 'ordinal_cutpoints', 'seed_int']
