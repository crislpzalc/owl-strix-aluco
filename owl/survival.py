import numpy as np
from lifelines.utils import concordance_index
from sklearn.model_selection import StratifiedKFold


def make_folds(events, k=5, seed=0):
    """Fold number per case, keeping the share of recurrences the same in every fold."""
    events = np.asarray(events)
    folds = np.zeros(len(events), dtype=int)
    skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for i, (_, test) in enumerate(skf.split(np.zeros(len(events)), events)):
        folds[test] = i
    return folds


def cindex(times, events, risk):
    """C-index of a risk score (higher risk = earlier recurrence)."""
    return concordance_index(times, -np.asarray(risk, dtype=float), events)
