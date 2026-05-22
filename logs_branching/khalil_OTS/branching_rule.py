# logs_branching/20260501_173335/samples/samples_1~200.json
import numpy as np
import math

import numpy as np
import math
def candidate_variable_score(variable_features) -> float:
    """
    Assign a score to this candidate variable reflecting the potential dual bound improvement resulting from branching on it.


    Args:
    variable_features: Feature vector of the candidate variable, 72 dimensions.

    Return:
    A score indicating how much the dual bound would improve if this variable were chosen as the branching variable.
    """
    frac = variable_features[18]  # Fractionality
    up_pc = variable_features[20]  # Up pseudocost
    down_pc = variable_features[21]  # Down pseudocost
    prod_pc = variable_features[24]  # Product of pseudocosts
    up_cutoff = variable_features[27]  # Up cutoff ratio
    down_cutoff = variable_features[28]  # Down cutoff ratio
    dual_weighted_mean = variable_features[68]  # Mean of absolute coeffs weighted by dual cost
    dual_weighted_std = variable_features[69]  # Std dev of weighted absolute coeffs

    eps = 1e-10

    # Quadratic fractionality penalty (sharpens near 0.5)
    frac_penalty = 4.0 * frac * (1.0 - frac) + eps

    # Pseudocost product as a measure of dual bound improvement potential
    pc_product = prod_pc if prod_pc > eps else (up_pc + eps) * (down_pc + eps)

    # Cutoff consistency: use max of the two cutoff ratios to favor variables with strong pruning on at least one side
    cutoff_max = max(up_cutoff, down_cutoff) + eps

    # Dynamic dual-weighted involvement: combine mean and std to capture both density and variability
    dual_involvement = dual_weighted_mean + 0.5 * dual_weighted_std + eps

    # Combine via a sigmoid-normalized product to bound score between 0 and ~1
    raw = frac_penalty * pc_product * cutoff_max * dual_involvement
    score = 2.0 / (1.0 + (eps / raw)) - 1.0

    return float(score)

