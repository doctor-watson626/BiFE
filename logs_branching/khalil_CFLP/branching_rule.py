# logs_branching/20260426_115955/samples/samples_1~200.json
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
    fractionality = variable_features[18]          # Feature 19
    up_pc = variable_features[20]                 # Feature 21
    down_pc = variable_features[21]               # Feature 22
    count_pos = variable_features[8]              # Feature 9: count of positive coefficients in constraints
    count_neg = variable_features[13]             # Feature 14: count of negative coefficients in constraints
    
    # Avoid division by zero and extreme values
    pos = max(count_pos, 1e-8)
    neg = max(count_neg, 1e-8)
    
    # Balance ratio: closer to 1 means balanced positive/negative presence
    ratio = min(pos, neg) / max(pos, neg)
    
    # Pseudocost product (feature 25)
    pc_product = max(up_pc * down_pc, 1e-8)
    
    # Score: fractionality * sqrt(pseudocost product) * balance ratio
    score = fractionality * (pc_product ** 0.5) * ratio
    
    return max(score, 0.0)

