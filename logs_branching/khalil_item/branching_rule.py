# logs_branching/20260427_221444/samples/samples_1~200.json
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
    frac = variable_features[18]
    up_pc = variable_features[20]
    down_pc = variable_features[21]
    up_cutoff = variable_features[27]
    down_cutoff = variable_features[28]
    active_cons = variable_features[48]
    sum_abs_active = variable_features[49]
    mean_abs_active = variable_features[50] if variable_features[50] > 0 else 1e-10
    static_max_deg = variable_features[7]
    dynamic_max_deg = variable_features[32] if variable_features[32] > 0 else 1e-10
    weighted_active_dual = variable_features[66]
    sum_abs_weighted_dual = variable_features[67]

    eps = 1e-10

    # 1. Fractionality penalty: linear with a sigmoid-like scaling
    frac_penalty = 1.0 / (1.0 + math.exp(-5.0 * (frac - 0.5)))

    # 2. Pseudocost sum log reward
    pc_sum = up_pc + down_pc
    pc_log = math.log1p(pc_sum)

    # 3. Active constraint magnitude scaled by mean absolute coeff
    active_magnitude = sum_abs_active / (active_cons + eps)
    active_term = active_magnitude * mean_abs_active

    # 4. Dual-weighted activity per active constraint
    dual_term = sum_abs_weighted_dual / (weighted_active_dual + eps + 1)

    # 5. Cutoff ratio incentive
    cutoff_sum = up_cutoff + down_cutoff
    cutoff_term = 1.0 + 2.0 * cutoff_sum

    # 6. Degree ratio (static max / dynamic max)
    degree_ratio = static_max_deg / dynamic_max_deg

    # Combine multiplicatively
    score = frac_penalty * pc_log * active_term * dual_term * cutoff_term * degree_ratio

    # Clamp extreme values
    score = max(score, 0.0)
    score = min(score, 1e8)

    return float(score)

