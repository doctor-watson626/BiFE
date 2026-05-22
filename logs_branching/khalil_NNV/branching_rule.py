# logs_branching/20260501_094435/samples/samples_1~200.json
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
    frac = variable_features[18]        # Fractionality
    up_pc = variable_features[20]       # Up pseudocost
    down_pc = variable_features[21]     # Down pseudocost
    static_cons = variable_features[3]  # Number of constraints containing variable
    active_dual = variable_features[67] # Active constraint count weighted by dual cost
    max_pos_rhs = variable_features[37] # Max (coeff / RHS) for RHS > 0

    eps = 1e-10

    # Weighted geometric mean of pseudocosts (weighted toward stronger side)
    if up_pc <= eps or down_pc <= eps:
        geo_pc = eps
    else:
        w_up = 0.4
        w_down = 0.6
        geo_pc = (up_pc ** w_up) * (down_pc ** w_down)

    # Ratio of dual-weighted activity to static constraint count
    activity_ratio = (active_dual + eps) / (static_cons + eps)

    score = frac * geo_pc * activity_ratio * max_pos_rhs
    return score

