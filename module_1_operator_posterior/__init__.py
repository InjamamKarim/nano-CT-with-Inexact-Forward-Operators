"""Module 1: Operator learning — inferring a posterior distribution over forward-operator error."""

from module_1_operator_posterior.operator_data import (
    MotionOperatorFamily,
    OperatorErrorSample,
    generate_operator_error_dataset,
)
from module_1_operator_posterior.operator_posterior import (
    ConditionalAffineCouplingFlow,
    DeepONetDeltaA,
    DeepONetEnsemble,
    OperatorPosteriorModel,
    compute_operator_norm_diff,
    evaluate_operator_posterior_calibration,
    posterior_eta_post,
    train_operator_posterior,
)

__all__ = [
    "ConditionalAffineCouplingFlow",
    "DeepONetDeltaA",
    "DeepONetEnsemble",
    "MotionOperatorFamily",
    "OperatorErrorSample",
    "OperatorPosteriorModel",
    "compute_operator_norm_diff",
    "evaluate_operator_posterior_calibration",
    "generate_operator_error_dataset",
    "posterior_eta_post",
    "train_operator_posterior",
]
