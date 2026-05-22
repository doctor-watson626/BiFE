"""
variable features 和 khalil features
"""
# template_program = '''
# import numpy as np
# import math
# def candidate_variable_score(variable_features) -> float: 
#     """
#     Assign a score to this candidate variable reflecting the potential dual bound improvement resulting from branching on it.


#     Args:
#     variable_features: Feature vector of the candidate variable, 91 dimensions.

#     Return:
#     A score indicating how much the dual bound would improve if this variable were chosen as the branching variable.
#     """
#     return 0.0

# '''

# # *Features 1-18 are normalized across the current candidate set (mapped to [-1, 1]).*

# task_description = """
# Now, I will provide you with the features of a candidate variable, which has 91 dimensions. 
# Design a novel algorithm to assign a score to this candidate variable reflecting the potential dual bound improvement resulting from branching on it.

# Note: You need to select features that you consider truly useful based on their meanings, the scoring function does not necessarily need to be complex, and ensure that the algorithm code is runnable.

# The features are as follows:

# ### **Variable Features (19)**

# 1. **objective**: Objective coefficient of the variable, normalized.
# 2. **is_type_binary**: One-hot indicator for binary variable type.
# 3. **is_type_integer**: One-hot indicator for integer variable type.
# 4. **is_type_implicit_integer**: One-hot indicator for implicit integer variable type.
# 5. **is_type_continuous**: One-hot indicator for continuous variable type.
# 6. **has_lower_bound**: Indicator for whether the variable has a lower bound.
# 7. **has_upper_bound**: Indicator for whether the variable has an upper bound.
# 8. **normed_reduced_cost**: Reduced cost of the variable, normalized.
# 9. **solution_value**: Current solution value of the variable in the LP.
# 10. **solution_frac**: Fractionality of the solution value (distance to nearest integer).
# 11. **is_solution_at_lower_bound**: Indicator if the solution equals the lower bound.
# 12. **is_solution_at_upper_bound**: Indicator if the solution equals the upper bound.
# 13. **scaled_age**: LP age of the variable, normalized.
# 14. **incumbent_value**: Value of the variable in the current incumbent solution.
# 15. **average_incumbent_value**: Average value of the variable across historical incumbents.
# 16. **is_basis_lower**: One-hot indicator for simplex basis status "lower".
# 17. **is_basis_basic**: One-hot indicator for simplex basis status "basic".
# 18. **is_basis_upper**: One-hot indicator for simplex basis status "upper".
# 19. **is_basis_zero**: One-hot indicator for simplex basis status "zero".

# ### **Static Features (18)**

# 20. Objective coefficient (original value).
# 21. Positive part of objective coefficient (0 if negative).
# 22. Negative part of objective coefficient (0 if positive).
# 23. Number of constraints containing the variable.
# 24. Mean degree of those constraints.
# 25. Std. dev. of those constraint degrees.
# 26. Min degree of those constraints.
# 27. Max degree of those constraints.
# 28. Count of positive coefficients in constraints.
# 29. Mean of positive coefficients.
# 30. Std. dev. of positive coefficients.
# 31. Min positive coefficient.
# 32. Max positive coefficient.
# 33. Count of negative coefficients in constraints.
# 34. Mean of negative coefficients.
# 35. Std. dev. of negative coefficients.
# 36. Min negative coefficient.
# 37. Max negative coefficient.

# ### **Dynamic Features (54)**

# 38. Fractionality (distance to nearest integer).
# 39. Distance to ceiling (upper integer).
# 40. Up pseudocost (avg. obj. deterioration per unit fractionality, ceil).
# 41. Down pseudocost (avg. obj. deterioration per unit fractionality, floor).
# 42. Ratio: up pseudocost / down pseudocost.
# 43. Sum: up pseudocost + down pseudocost.
# 44. Product: up pseudocost * down pseudocost.
# 45. Count: times branching up led to infeasible/pruned node.
# 46. Count: times branching down led to infeasible/pruned node.
# 47. Ratio: up cutoffs / total branches on this variable.
# 48. Ratio: down cutoffs / total branches on this variable.
# 49. Mean constraint degree (current LP).
# 50. Std. dev. of constraint degrees (current LP).
# 51. Min constraint degree (current LP).
# 52. Max constraint degree (current LP).
# 53. Ratio: static mean degree / dynamic mean degree.
# 54. Ratio: static min degree / dynamic min degree.
# 55. Ratio: static max degree / dynamic max degree.
# 56. Min (coeff / RHS) for RHS > 0.
# 57. Max (coeff / RHS) for RHS > 0.
# 58. Min (coeff / RHS) for RHS < 0.
# 59. Max (coeff / RHS) for RHS < 0.
# 60. Min (positive coeff / sum of positive coeffs in constraint).
# 61. Max (positive coeff / sum of positive coeffs in constraint).
# 62. Min (positive coeff / sum of negative coeffs in constraint).
# 63. Max (positive coeff / sum of negative coeffs in constraint).
# 64. Min (negative coeff / sum of positive coeffs in constraint).
# 65. Max (negative coeff / sum of positive coeffs in constraint).
# 66. Min (negative coeff / sum of negative coeffs in constraint).
# 67. Max (negative coeff / sum of negative coeffs in constraint).
# 68. Count of active constraints containing the variable.
# 69. Sum of absolute coefficients in active constraints.
# 70. Mean of absolute coefficients in active constraints.
# 71. Std. dev. of absolute coefficients in active constraints.
# 72. Min absolute coefficient in active constraints.
# 73. Max absolute coefficient in active constraints.
# 74. Active constraint count, weighted by 1 / (sum of all coeffs in constraint).
# 75. Sum of absolute coeffs, weighted by 1 / (sum of all coeffs in constraint).
# 76. Mean of weighted absolute coeffs.
# 77. Std. dev. of weighted absolute coeffs.
# 78. Min of weighted absolute coeffs.
# 79. Max of weighted absolute coeffs.
# 80. Active constraint count, weighted by 1 / (sum of candidate coeffs in constraint).
# 81. Sum of absolute coeffs, weighted by 1 / (sum of candidate coeffs in constraint).
# 82. Mean of weighted absolute coeffs.
# 83. Std. dev. of weighted absolute coeffs.
# 84. Min of weighted absolute coeffs.
# 85. Max of weighted absolute coeffs.
# 86. Active constraint count, weighted by dual cost.
# 87. Sum of absolute coeffs, weighted by dual cost.
# 88. Mean of weighted absolute coeffs.
# 89. Std. dev. of weighted absolute coeffs.
# 90. Min of weighted absolute coeffs.
# 91. Max of weighted absolute coeffs.
# """

 



"""
每个变量只考虑自己的feature，不考虑其他变量的feature。
"""
template_program = '''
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
    return 0.0

'''


# 几种prompt的备份

# Note: You need to select features that you consider truly useful based on their meanings, the scoring function does not necessarily need to be complex, and ensure that the algorithm code is runnable.

# *Features 1-18 are normalized across the current candidate set (mapped to [-1, 1]).*
# Note:
# 1. Select features that you consider truly useful based on their meanings.
# 2. the scoring function does not necessarily need to be complex.
# 3. Ensure that the algorithm code is runnable.
# 4. Pay attention to the generalization capability of the algorithm, especially when the Static Features change.

notes = """
Note: You need to select features that you consider truly useful based on their meanings, the scoring function does not necessarily need to be complex, and ensure that the algorithm code is runnable.
"""

# notes = """
# Note:
# 1. Select features that you consider truly useful based on their meanings.
# 2. the scoring function does not necessarily need to be complex.
# 3. Ensure that the algorithm code is runnable.
# 4. Pay attention to the generalization capability of the algorithm, especially when the Static Features change.
# """

task_description = f"""
Now, I will provide you with the features of a candidate variable, which has 72 dimensions. 
Design a novel algorithm to assign a score to this candidate variable reflecting the potential dual bound improvement resulting from branching on it.
{notes}
The features are as follows:

### **Static Features (18)**

1. Objective coefficient (original value).
2. Positive part of objective coefficient (0 if negative).
3. Negative part of objective coefficient (0 if positive).
4. Number of constraints containing the variable.
5. Mean degree of those constraints.
6. Std. dev. of those constraint degrees.
7. Min degree of those constraints.
8. Max degree of those constraints.
9. Count of positive coefficients in constraints.
10. Mean of positive coefficients.
11. Std. dev. of positive coefficients.
12. Min positive coefficient.
13. Max positive coefficient.
14. Count of negative coefficients in constraints.
15. Mean of negative coefficients.
16. Std. dev. of negative coefficients.
17. Min negative coefficient.
18. Max negative coefficient.

### **Dynamic Features (54)**

19. Fractionality (distance to nearest integer).
20. Distance to ceiling (upper integer).
21. Up pseudocost (avg. obj. deterioration per unit fractionality, ceil).
22. Down pseudocost (avg. obj. deterioration per unit fractionality, floor).
23. Ratio: up pseudocost / down pseudocost.
24. Sum: up pseudocost + down pseudocost.
25. Product: up pseudocost * down pseudocost.
26. Count: times branching up led to infeasible/pruned node.
27. Count: times branching down led to infeasible/pruned node.
28. Ratio: up cutoffs / total branches on this variable.
29. Ratio: down cutoffs / total branches on this variable.
30. Mean constraint degree (current LP).
31. Std. dev. of constraint degrees (current LP).
32. Min constraint degree (current LP).
33. Max constraint degree (current LP).
34. Ratio: static mean degree / dynamic mean degree.
35. Ratio: static min degree / dynamic min degree.
36. Ratio: static max degree / dynamic max degree.
37. Min (coeff / RHS) for RHS > 0.
38. Max (coeff / RHS) for RHS > 0.
39. Min (coeff / RHS) for RHS < 0.
40. Max (coeff / RHS) for RHS < 0.
41. Min (positive coeff / sum of positive coeffs in constraint).
42. Max (positive coeff / sum of positive coeffs in constraint).
43. Min (positive coeff / sum of negative coeffs in constraint).
44. Max (positive coeff / sum of negative coeffs in constraint).
45. Min (negative coeff / sum of positive coeffs in constraint).
46. Max (negative coeff / sum of positive coeffs in constraint).
47. Min (negative coeff / sum of negative coeffs in constraint).
48. Max (negative coeff / sum of negative coeffs in constraint).
49. Count of active constraints containing the variable.
50. Sum of absolute coefficients in active constraints.
51. Mean of absolute coefficients in active constraints.
52. Std. dev. of absolute coefficients in active constraints.
53. Min absolute coefficient in active constraints.
54. Max absolute coefficient in active constraints.
55. Active constraint count, weighted by 1 / (sum of all coeffs in constraint).
56. Sum of absolute coeffs, weighted by 1 / (sum of all coeffs in constraint).
57. Mean of weighted absolute coeffs.
58. Std. dev. of weighted absolute coeffs.
59. Min of weighted absolute coeffs.
60. Max of weighted absolute coeffs.
61. Active constraint count, weighted by 1 / (sum of candidate coeffs in constraint).
62. Sum of absolute coeffs, weighted by 1 / (sum of candidate coeffs in constraint).
63. Mean of weighted absolute coeffs.
64. Std. dev. of weighted absolute coeffs.
65. Min of weighted absolute coeffs.
66. Max of weighted absolute coeffs.
67. Active constraint count, weighted by dual cost.
68. Sum of absolute coeffs, weighted by dual cost.
69. Mean of weighted absolute coeffs.
70. Std. dev. of weighted absolute coeffs.
71. Min of weighted absolute coeffs.
72. Max of weighted absolute coeffs.
"""

 




"""
all candidate 一起输入
"""

# template_program = '''
# import numpy as np
# import math

# def score_all_candidates(candidate_pool_features: np.ndarray) -> np.ndarray:
#     """
#     Design a novel algorithm to score ALL candidate variables in the pool.
#     The score should reflect the potential dual bound improvement resulting from branching on each variable.

#     The algorithm must consider not only each variable's own features, but also compare it with the
#     rest of the pool to identify structural uniqueness.

#     Args:
#     candidate_pool_features: A matrix of shape (N, 72), where N is the number of candidate variables.
#     Each row is a 72-dimensional feature vector for one candidate variable.

#     Return:
#     A numpy array of shape (N,) containing the score for each candidate variable.
#     Higher score indicates greater expected dual bound improvement.
#     """
#     N = candidate_pool_features.shape[0]
#     scores = np.zeros(N)
#     return scores

# '''

# task_description = """
# Now I will provide you with the features of N candidate variables (each is a 72-dimensional vector).
# Task: Design a novel algorithm to assign a score to ALL candidate variables in the pool. The score for each variable should reflect the potential dual bound improvement resulting from branching on it.
# Constraint: The algorithm design must consider not only each variable's own features, but also compare it with the rest of the pool to identify structural uniqueness.  (e.g., a variable that looks very different from others might provide stronger branching decisions).

# Note:
# 1.Select features that you consider truly useful based on their meanings
# 2. A lightweight scoring method that is computationally cheap is preferred. High-complexity operations are strictly prohibited.
# 3. Ensure that the algorithm code is runnable.
# 4. The function should return an array of scores, one per candidate variable.

# The features are as follows:
# ### **Static Features (18)**

# 1. Objective coefficient (original value).
# 2. Positive part of objective coefficient (0 if negative).
# 3. Negative part of objective coefficient (0 if positive).
# 4. Number of constraints containing the variable.
# 5. Mean degree of those constraints.
# 6. Std. dev. of those constraint degrees.
# 7. Min degree of those constraints.
# 8. Max degree of those constraints.
# 9. Count of positive coefficients in constraints.
# 10. Mean of positive coefficients.
# 11. Std. dev. of positive coefficients.
# 12. Min positive coefficient.
# 13. Max positive coefficient.
# 14. Count of negative coefficients in constraints.
# 15. Mean of negative coefficients.
# 16. Std. dev. of negative coefficients.
# 17. Min negative coefficient.
# 18. Max negative coefficient.

# ### **Dynamic Features (54)**

# 19. Fractionality (distance to nearest integer).
# 20. Distance to ceiling (upper integer).
# 21. Up pseudocost (avg. obj. deterioration per unit fractionality, ceil).
# 22. Down pseudocost (avg. obj. deterioration per unit fractionality, floor).
# 23. Ratio: up pseudocost / down pseudocost.
# 24. Sum: up pseudocost + down pseudocost.
# 25. Product: up pseudocost * down pseudocost.
# 26. Count: times branching up led to infeasible/pruned node.
# 27. Count: times branching down led to infeasible/pruned node.
# 28. Ratio: up cutoffs / total branches on this variable.
# 29. Ratio: down cutoffs / total branches on this variable.
# 30. Mean constraint degree (current LP).
# 31. Std. dev. of constraint degrees (current LP).
# 32. Min constraint degree (current LP).
# 33. Max constraint degree (current LP).
# 34. Ratio: static mean degree / dynamic mean degree.
# 35. Ratio: static min degree / dynamic min degree.
# 36. Ratio: static max degree / dynamic max degree.
# 37. Min (coeff / RHS) for RHS > 0.
# 38. Max (coeff / RHS) for RHS > 0.
# 39. Min (coeff / RHS) for RHS < 0.
# 40. Max (coeff / RHS) for RHS < 0.
# 41. Min (positive coeff / sum of positive coeffs in constraint).
# 42. Max (positive coeff / sum of positive coeffs in constraint).
# 43. Min (positive coeff / sum of negative coeffs in constraint).
# 44. Max (positive coeff / sum of negative coeffs in constraint).
# 45. Min (negative coeff / sum of positive coeffs in constraint).
# 46. Max (negative coeff / sum of positive coeffs in constraint).
# 47. Min (negative coeff / sum of negative coeffs in constraint).
# 48. Max (negative coeff / sum of negative coeffs in constraint).
# 49. Count of active constraints containing the variable.
# 50. Sum of absolute coefficients in active constraints.
# 51. Mean of absolute coefficients in active constraints.
# 52. Std. dev. of absolute coefficients in active constraints.
# 53. Min absolute coefficient in active constraints.
# 54. Max absolute coefficient in active constraints.
# 55. Active constraint count, weighted by 1 / (sum of all coeffs in constraint).
# 56. Sum of absolute coeffs, weighted by 1 / (sum of all coeffs in constraint).
# 57. Mean of weighted absolute coeffs.
# 58. Std. dev. of weighted absolute coeffs.
# 59. Min of weighted absolute coeffs.
# 60. Max of weighted absolute coeffs.
# 61. Active constraint count, weighted by 1 / (sum of candidate coeffs in constraint).
# 62. Sum of absolute coeffs, weighted by 1 / (sum of candidate coeffs in constraint).
# 63. Mean of weighted absolute coeffs.
# 64. Std. dev. of weighted absolute coeffs.
# 65. Min of weighted absolute coeffs.
# 66. Max of weighted absolute coeffs.
# 67. Active constraint count, weighted by dual cost.
# 68. Sum of absolute coeffs, weighted by dual cost.
# 69. Mean of weighted absolute coeffs.
# 70. Std. dev. of weighted absolute coeffs.
# 71. Min of weighted absolute coeffs.
# 72. Max of weighted absolute coeffs.
# """















"""
长介绍
"""
# ### **Static Features (18)**

# 1. The original coefficient of the variable in the objective function.
# 2. The positive part of the objective function coefficient (0 if the coefficient is negative).
# 3. The negative part of the objective function coefficient (0 if the coefficient is positive).
# 4. The number of constraints that the variable participates in with a non-zero coefficient.
# 5. The mean "degree" (number of variables) of the constraints that the variable participates in.
# 6. The standard deviation of the degrees of the constraints that the variable participates in.
# 7. The minimum degree of the constraints that the variable participates in.
# 8. The maximum degree of the constraints that the variable participates in.
# 9. The count of the variable's positive coefficients across all constraints it participates in.
# 10. The mean value of the variable's positive coefficients in its constraints.
# 11. The standard deviation of the variable's positive coefficients.
# 12. The minimum value of the variable's positive coefficients.
# 13. The maximum value of the variable's positive coefficients.
# 14. The count of the variable's negative coefficients across all constraints it participates in.
# 15. The mean value of the variable's negative coefficients in its constraints.
# 16. The standard deviation of the variable's negative coefficients.
# 17. The minimum value of the variable's negative coefficients.
# 18. The maximum value of the variable's negative coefficients.

# ### **Dynamic Features (54)**

# 19. The fractional part of the variable in the current node's LP solution; the distance to the nearest integer.
# 20. The distance from the variable's current LP value to its ceiling (upper integer).
# 21. The historical average objective function deterioration per unit fractionality when branching upwards (ceil).
# 22. The historical average objective function deterioration per unit fractionality when branching downwards (floor).
# 23. The ratio of the up pseudocost to the down pseudocost.
# 24. The sum of the up and down pseudocosts.
# 25. The product of the up and down pseudocosts.
# 26. The number of times branching up on this variable led to an infeasible or pruned child node during data collection.
# 27. The number of times branching down on this variable led to an infeasible or pruned child node during data collection.
# 28. The ratio of up-cutoffs to the total number of times the variable was branched on.
# 29. The ratio of down-cutoffs to the total number of times the variable was branched on.
# 30. The mean degree of the constraints the variable participates in, computed on the current node's LP.
# 31. The standard deviation of the constraint degrees in the current node's LP.
# 32. The minimum constraint degree in the current node's LP.
# 33. The maximum constraint degree in the current node's LP.
# 34. The ratio of the static mean constraint degree to the dynamic mean constraint degree.
# 35. The ratio of the static minimum constraint degree to the dynamic minimum constraint degree.
# 36. The ratio of the static maximum constraint degree to the dynamic maximum constraint degree.
# 37. The minimum value of the ratio of the variable's coefficient to the constraint's right-hand side (RHS), calculated over constraints with a positive RHS.
# 38. The maximum value of the ratio of the variable's coefficient to the RHS, for constraints with a positive RHS.
# 39. The minimum value of the ratio of the variable's coefficient to the RHS, for constraints with a negative RHS.
# 40. The maximum value of the ratio of the variable's coefficient to the RHS, for constraints with a negative RHS.
# 41. The minimum ratio of the variable's positive coefficient to the sum of all positive coefficients in the same constraint.
# 42. The maximum ratio of the variable's positive coefficient to the sum of all positive coefficients in the same constraint.
# 43. The minimum ratio of the variable's positive coefficient to the sum of all negative coefficients in the same constraint.
# 44. The maximum ratio of the variable's positive coefficient to the sum of all negative coefficients in the same constraint.
# 45. The minimum ratio of the variable's negative coefficient to the sum of all positive coefficients in the same constraint.
# 46. The maximum ratio of the variable's negative coefficient to the sum of all positive coefficients in the same constraint.
# 47. The minimum ratio of the variable's negative coefficient to the sum of all negative coefficients in the same constraint.
# 48. The maximum ratio of the variable's negative coefficient to the sum of all negative coefficients in the same constraint.
# 49. The (unweighted) count of active constraints that the variable participates in.
# 50. The sum of the absolute values of the variable's coefficients in active constraints.
# 51. The mean of the absolute values of the variable's coefficients in active constraints.
# 52. The standard deviation of the absolute values of the variable's coefficients in active constraints.
# 53. The minimum absolute value of the variable's coefficients in active constraints.
# 54. The maximum absolute value of the variable's coefficients in active constraints.
# 55. The number of active constraints the variable is in, weighted by the inverse of the sum of all variable coefficients in the constraint.
# 56. The sum of the variable's absolute coefficients in active constraints, weighted by the inverse of the sum of all variable coefficients in the constraint.
# 57. The mean of the weighted absolute coefficients (using weighting scheme 2).
# 58. The standard deviation of the weighted absolute coefficients (using weighting scheme 2).
# 59. The minimum of the weighted absolute coefficients (using weighting scheme 2).
# 60. The maximum of the weighted absolute coefficients (using weighting scheme 2).
# 61. The number of active constraints the variable is in, weighted by the inverse of the sum of all *candidate variable* coefficients in the constraint.
# 62. The sum of the variable's absolute coefficients in active constraints, weighted by the inverse of the sum of all *candidate variable* coefficients in the constraint.
# 63. The mean of the weighted absolute coefficients (using weighting scheme 3).
# 64. The standard deviation of the weighted absolute coefficients (using weighting scheme 3).
# 65. The minimum of the weighted absolute coefficients (using weighting scheme 3).
# 66. The maximum of the weighted absolute coefficients (using weighting scheme 3).
# 67. The number of active constraints the variable is in, weighted by the dual cost of the constraint.
# 68. The sum of the variable's absolute coefficients in active constraints, weighted by the dual cost of the constraint.
# 69. The mean of the weighted absolute coefficients (using weighting scheme 4).
# 70. The standard deviation of the weighted absolute coefficients (using weighting scheme 4).
# 71. The minimum of the weighted absolute coefficients (using weighting scheme 4).
# 72. The maximum of the weighted absolute coefficients (using weighting scheme 4).