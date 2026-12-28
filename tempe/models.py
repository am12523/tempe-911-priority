"""Six-way classifier plus a separate priority 6 detector.

Balanced accuracy weights every priority equally, so the best guess isn't the most likely
priority. It's the one with the largest P(priority | call) / P(priority). Every model below
is turned into log ratios like that, which puts them on one scale and lets them be averaged.
"""

import os

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .data import CLASSES, RARE
from .features import CATEGORICAL

K = len(CLASSES)
COMMON = np.array([k for k in range(K) if k != RARE])
SHARED = dict(bagging_freq=1, num_threads=os.cpu_count(), verbosity=-1)


def log_ratio(p, prior):
    return np.log(np.clip(p, 1e-9, 1)) - np.log(prior)


def log_odds_ratio(p, prior):
    """Same idea for a yes/no model."""
    p = np.clip(p, 1e-7, 1 - 1e-7)
    return np.log(p / (1 - p)) - np.log(prior / (1 - prior))


def many_way_trees(X, y, X_new, classes, rounds, seed=0):
    params = dict(SHARED, objective="multiclass", num_class=classes, learning_rate=.04, num_leaves=31, min_child_samples=40,
                  feature_fraction=.5, bagging_fraction=.8, lambda_l2=10, cat_smooth=30, cat_l2=20, path_smooth=20, seed=seed)
    data = lgb.Dataset(X, y, categorical_feature=[c for c in CATEGORICAL if c in X])
    return lgb.train(params, data, rounds).predict(X_new)


def rare_class_trees(X, y, X_new, rounds, seed=0):
    """Small, heavily regularized trees: there are only a few hundred positives."""
    params = dict(SHARED, objective="binary", learning_rate=.02, num_leaves=15, min_child_samples=36, feature_fraction=.3,
                  bagging_fraction=.7, lambda_l2=20, path_smooth=10, extra_trees=True, seed=seed)
    model = lgb.train(params, lgb.Dataset(X, y), rounds)
    return model.predict(X_new), pd.Series(model.feature_importance("gain"), X.columns)


def logistic(X, y, X_new):
    """Logistic regression on one-hot context, averaged with the trees.

    Returns probabilities and the class mix they were trained on (classes are partly rebalanced).
    """
    numeric = [c for c in X if c not in CATEGORICAL and not c.startswith("te_") and c not in ("code_num", "days", "minute")]
    middle = X[numeric].median().fillna(0)
    onehot, scale = OneHotEncoder(handle_unknown="ignore", min_frequency=20), StandardScaler()

    def categories(X):
        z = X[["code", "suffix", "code_group", "how", "zone", "area", "tract"]].astype("int64").copy()
        part_of_day = (X.hour // 3).fillna(0).astype("int64")
        km = X[["km_police", "km_hospital", "km_high", "km_middle", "km_elem"]].to_numpy()
        z["site"] = np.where(km.min(axis=1) < .15, km.argmin(axis=1) + 1, 0) * 100 + X.how.to_numpy()
        z["timing"] = X.en_early.round().astype("int64") * 10 + X.en_late.round().astype("int64")
        z["timing_how"] = z.timing * 100 + X.how
        z["since_family"] = (X.fu_fam_since * 2).round().astype("int64")
        z["since_spot"] = (X.spot_since * 2).round().astype("int64")
        z["since_family_how"] = z.since_family * 100 + X.how
        z["since_spot_same"] = X.prev_same_code * 100 + z.since_spot
        z["part_of_day"] = part_of_day
        z["how_part"] = X.how * 10 + part_of_day
        z["group_how"] = X.code_group * 100 + X.how
        z["suffix_how"] = X.suffix * 100 + X.how
        z["code_how"] = X.code * 100 + X.how
        return z

    def matrix(X, fit=False):
        step = "fit_transform" if fit else "transform"
        dense = getattr(scale, step)(X[numeric].fillna(middle)) * .3
        return sparse.hstack([getattr(onehot, step)(categories(X)), sparse.csr_matrix(dense)]).tocsr()

    weight = (len(y) / np.bincount(y))[y] ** .5
    weight /= weight.mean()
    mix = np.bincount(y, weight) / weight.sum()
    model = LogisticRegression(C=.3, max_iter=200, tol=1e-3).fit(matrix(X, fit=True), y, sample_weight=weight)
    return model.predict_proba(matrix(X_new)), mix


def fit_predict(X, y, X_new, seeds=1, grow=1.0):
    """Train on (X, y) and return a log-ratio score for every priority, plus what the detector used.

    `grow` adds boosting rounds in proportion when there's more training data.
    """
    numeric = [c for c in X if c not in CATEGORICAL]
    scores = np.zeros((len(X_new), K))

    # Six-way model, trained as if priority 6 didn't exist
    common = y != RARE
    y6 = np.searchsorted(COMMON, y[common])
    prior = np.bincount(y6) / len(y6)
    trees = np.mean([log_ratio(many_way_trees(X[common], y6, X_new, K - 1, int(110 * grow), s), prior) for s in range(seeds)], axis=0)
    scores[:, COMMON] = (trees + log_ratio(*logistic(X[common], y6, X_new))) / 2

    # Priority 6 against everything else
    is_rare = (y == RARE).astype(int)
    runs = [rare_class_trees(X[numeric], is_rare, X_new[numeric], int(1000 * grow), s) for s in range(seeds + 3)]
    trees = np.mean([log_odds_ratio(p, is_rare.mean()) for p, _ in runs], axis=0)
    p, mix = logistic(X, is_rare, X_new)
    scores[:, RARE] = (2 * trees + log_odds_ratio(p[:, 1], mix[1])) / 3
    return scores, sum(gain for _, gain in runs).sort_values(ascending=False)


def one_model_for_all(X, y, X_new):
    """Two baselines: plain seven-way LightGBM probabilities, and a seven-way blend scored like the final model."""
    prior = np.bincount(y, minlength=K) / len(y)
    p = many_way_trees(X, y, X_new, K, 160)
    return p, (log_ratio(p, prior) + log_ratio(*logistic(X, y, X_new))) / 2
