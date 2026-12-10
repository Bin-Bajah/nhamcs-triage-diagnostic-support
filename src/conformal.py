"""Split conformal prediction with the LAC score (Section 3, Objective 1)."""
import numpy as np

def conformal_threshold(cal_proba, cal_y, alpha=0.10):
    """cal_y must be integer labels 0..K-1 in the same order as model.classes_."""
    n = len(cal_y)
    scores = 1.0 - cal_proba[np.arange(n), cal_y]
    level = min(np.ceil((n + 1) * (1 - alpha)) / n, 1.0)
    return np.quantile(scores, level, method="higher")

def prediction_sets(test_proba, q_hat):
    return (1.0 - test_proba) <= q_hat          # True = group is in the set

def referral_decision(sets):
    return np.where(sets.sum(axis=1) == 1, "Suggest", "Refer to clinician")
