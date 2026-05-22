# logs_branching/20260425_215334/samples/samples_1~200.json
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
    import math
    
    fractionality = variable_features[18]  # feature 19
    up_pseudocost = variable_features[20]  # feature 21
    down_pseudocost = variable_features[21]  # feature 22
    weighted_active_count = variable_features[66]  # feature 67
    unweighted_active_count = variable_features[48]  # feature 49
    
    # Geometric mean of pseudocosts
    if up_pseudocost <= 0 or down_pseudocost <= 0:
        pseudocost_geom = 0.0
    else:
        pseudocost_geom = math.sqrt(up_pseudocost * down_pseudocost)
    
    # Weighted harmonic mean of active constraint counts (avoid division by zero)
    if weighted_active_count > 0 and unweighted_active_count > 0:
        harmonic_mean = 2.0 / (1.0 / weighted_active_count + 1.0 / unweighted_active_count)
    else:
        harmonic_mean = max(weighted_active_count, unweighted_active_count)
    
    # Product with fractionality, then log-scale clamp
    raw_score = fractionality * pseudocost_geom * (1.0 + harmonic_mean)
    
    # Normalize via log transformation and clamp to [0, 1]
    if raw_score <= 0:
        return 0.0
    normalized = math.log(1.0 + raw_score) / math.log(1.0 + 100.0)
    return min(1.0, normalized)

