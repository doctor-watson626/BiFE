# logs_branching/20260426_115942/samples/samples_1~200.json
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
    f = variable_features
    frac = max(f[18], 1e-10)
    up_pc = max(f[20], 1e-10)
    down_pc = max(f[21], 1e-10)
    harmonic_pc = 2.0 / (1.0/up_pc + 1.0/down_pc)
    weighted_active_sum = max(f[67], 1e-10)
    
    geom_part = (frac * harmonic_pc) ** 0.5
    logit_input = geom_part * weighted_active_sum
    # Inverse logistic to center and spread scores
    raw = logit_input / (logit_input + 1.0)
    return 1.0 / (1.0 + np.exp(-5.0 * (raw - 0.5)))

