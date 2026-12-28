"""Target encoding: for each key, how much more common is each priority than usual?"""

import numpy as np
import pandas as pd

from .data import CLASSES

K = len(CLASSES)
SMOOTH = 30  # pretend every key has 30 extra calls with the overall mix
FOLDS = 5


def lift_table(key, y, size):
    """log P(priority | key) / P(priority), pulled toward 0 for keys with few calls."""
    counts = np.zeros((size, K))
    np.add.at(counts, (key, y), 1)
    prior = counts.sum(axis=0) + 1e-9
    prior /= prior.sum()
    smoothed = (counts + SMOOTH * prior) / (counts.sum(axis=1, keepdims=True) + SMOOTH)
    return np.log(smoothed / prior).astype("float32")


def add_encodings(X, keys, y, train, target, seed=42):
    """Feature matrices for the train and target rows.

    Training rows are encoded from the other four folds, so no call sees its own label.
    """
    fold = np.random.RandomState(seed).randint(0, FOLDS, len(train))
    for_train, for_target = [], []
    for name, key in keys.items():
        size, columns = key.max() + 1, [f"te_{name}_p{c}" for c in CLASSES]
        encoded = np.zeros((len(train), K), "float32")
        for f in range(FOLDS):
            rest = train[fold != f]
            encoded[fold == f] = lift_table(key[rest], y[rest], size)[key[train[fold == f]]]
        for_train.append(pd.DataFrame(encoded, columns=columns))
        for_target.append(pd.DataFrame(lift_table(key[train], y[train], size)[key[target]], columns=columns))
    glue = lambda rows, parts: pd.concat([X.iloc[rows].reset_index(drop=True), *parts], axis=1)
    return glue(train, for_train), glue(target, for_target)
