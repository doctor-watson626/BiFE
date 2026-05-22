# logs_branching/20260426_094917/samples/samples_1~200.json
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
    min_constr_deg = variable_features[6]
    max_constr_deg = variable_features[7]
    
    # Dynamic features
    frac = variable_features[18]
    sum_pseudo = variable_features[23]  # up pseudocost + down pseudocost
    ratio_mean_deg = variable_features[33]
    ratio_min_deg = variable_features[34]
    ratio_max_deg = variable_features[35]
    active_constr_count = variable_features[48]
    
    eps = 1e-10
    
    # 1. Fractionality score (sigmoid scaling)
    frac_score = 1.0 / (1.0 + math.exp(-5.0 * (frac - 0.5)))  # sigmoid centered at 0.5
    
    # 2. Pseudocost sum (log scale, capped)
    pseudo_score = math.log1p(max(sum_pseudo, 0.0))
    pseudo_score = min(pseudo_score, 4.0)
    
    # 3. Dynamic constraint degree ratios (clamped to [0.5, 1.5])
    deg_ratio = (ratio_mean_deg + ratio_min_deg + ratio_max_deg) / 3.0
    deg_ratio = max(0.5, min(deg_ratio, 1.5))
    deg_score = deg_ratio  # linear
    
    # 4. Active constraint count (sigmoid normalization)
    active_norm = 1.0 / (1.0 + math.exp(-0.2 * (active_constr_count - 8.0)))
    
    # 5. Penalty for extreme constraint degrees
    if min_constr_deg == max_constr_deg and min_constr_deg <= 2:
        penalty = 0.5
    else:
        penalty = 1.0
    
    # Combine scores
    total = (2.0 * frac_score + 1.5 * pseudo_score + 1.0 * deg_score) * active_norm * penalty
    
    return total

