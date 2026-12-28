"""Validate the model, write a submission, or measure what each feature group adds.

    python -m tempe.run validate     # train on earlier calls, test on 2024 (about 15 minutes on 2 cores)
    python -m tempe.run predict      # fit on everything, write submission.csv for 2025
    python -m tempe.run ablation     # drop one feature group at a time
"""

import argparse

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, recall_score, roc_auc_score

from .data import CLASSES, CLEAN_FROM, RARE, ROOT, load
from .encoding import add_encodings, lift_table
from .features import CATEGORICAL, build
from .models import (COMMON, K, fit_predict, log_odds_ratio, log_ratio, many_way_trees, one_model_for_all, rare_class_trees)

RESULTS = ROOT / "results"
PERIODS = {"2024": "2024-01-01", "Jul-Dec 2024": "2024-07-01"}  # each trains on everything before it


class Calls:
    def __init__(self):
        self.calls, self.y = load()
        self.groups, self.keys = build(self.calls)
        self.X = pd.DataFrame({name: np.asarray(v) for group in self.groups.values() for name, v in group.items()})
        self.labeled = np.arange(len(self.y))
        self.time = self.calls.time.to_numpy()
        self.usable = self.labeled[self.time[: len(self.y)] >= np.datetime64(CLEAN_FROM)]
        print(f"{len(self.y):,} labeled calls, {len(self.calls) - len(self.y):,} to predict, {self.X.shape[1]} features")

    def split(self, start):
        """Rows to train on (before `start`) and rows to test on (after it)."""
        start = np.datetime64(start)
        return self.usable[self.time[self.usable] < start], self.labeled[self.time[: len(self.y)] >= start]

    def matrices(self, train, target):
        return add_encodings(self.X, self.keys, self.y, train, target)


def score(y, s):
    return balanced_accuracy_score(y, s.argmax(axis=1))


def validate(data):
    rows, recalls = [], {}
    for period, start in PERIODS.items():
        train, test = data.split(start)
        y, truth = data.y[train], data.y[test]
        X, X_new = data.matrices(train, test)

        code = data.keys["code"]
        by_code = lift_table(code[train], y, code.max() + 1)[code[test]]
        final, gain = fit_predict(X, y, X_new)
        plain, blend = one_model_for_all(X, y, X_new)
        for model, s in [("LightGBM, most likely priority", plain), ("call code only", by_code),
                         ("one model for all seven", blend), ("six-way + priority 6 detector", final)]:
            rows.append(dict(period=period, model=model, balanced_accuracy=score(truth, s)))
        recalls[period] = recall_score(truth, final.argmax(axis=1), average=None)
        print(f"{period}: {len(test):,} calls, {(truth == RARE).sum()} priority 6, "
              f"detector AUC {roc_auc_score(truth == RARE, final[:, RARE]):.3f}")
        if period == "2024":
            table = confusion_matrix(truth, final.argmax(axis=1), labels=range(K))
            pd.DataFrame(table, CLASSES, CLASSES).rename_axis("true").to_csv(RESULTS / "confusion_2024.csv")
            gain.round(0).rename_axis("feature").rename("gain").to_csv(RESULTS / "priority6_importance.csv")
    table = pd.DataFrame(rows).round(4)
    table.to_csv(RESULTS / "validation.csv", index=False)
    pd.DataFrame(recalls, CLASSES).round(3).rename_axis("priority").to_csv(RESULTS / "recall.csv")
    print(table.to_string(index=False), "\n", pd.DataFrame(recalls, CLASSES).round(3).to_string())


def predict(data):
    test = np.arange(len(data.y), len(data.calls))
    X, X_new = data.matrices(data.usable, test)
    s, _ = fit_predict(X, data.y[data.usable], X_new, seeds=3, grow=1.15)
    out = pd.DataFrame({"PrimaryKey": data.calls.PrimaryKey[test], "Priority": CLASSES[s.argmax(axis=1)]})
    out.to_csv(ROOT / "submission.csv", index=False)
    print(out.Priority.value_counts().sort_index().to_string())


def ablation(data):
    """A lighter version of the model on 2024, with one group of features removed at a time."""
    train, test = data.split(PERIODS["2024"])
    y, truth = data.y[train], data.y[test]
    X, X_new = data.matrices(train, test)
    encodings = {"entry": ["te_entry"], "followup": ["te_fu"], "sites": ["te_how_site", "te_site", "te_code_site"], "calendar": ["te_how_school"]}
    common, is_rare = y != RARE, (y == RARE).astype(int)
    y6 = np.searchsorted(COMMON, y[common])
    rows = []
    for removed in ["nothing", "calendar", "activity", "followup", "entry", "sites", "followup + activity"]:
        gone = [g for g in removed.split(" + ") if g != "nothing"]
        drop = {c for g in gone for c in data.groups[g]}
        prefixes = tuple(p for g in gone for p in encodings.get(g, []))
        cols = [c for c in X if c not in drop and not (prefixes and c.startswith(prefixes))]
        numeric = [c for c in cols if c not in CATEGORICAL]
        s = np.zeros((len(test), K))
        s[:, COMMON] = log_ratio(many_way_trees(X.loc[common, cols], y6, X_new[cols], K - 1, 110), np.bincount(y6) / len(y6))
        s[:, RARE] = np.mean([log_odds_ratio(rare_class_trees(X[numeric], is_rare, X_new[numeric], 500, seed)[0], is_rare.mean())
                              for seed in range(2)], axis=0)
        rows.append(dict(removed=removed, balanced_accuracy=score(truth, s),
                         priority6_recall=recall_score(truth, s.argmax(axis=1), labels=[RARE], average=None)[0]))
        print(rows[-1], flush=True)
    table = pd.DataFrame(rows)
    table["change"] = table.balanced_accuracy - table.balanced_accuracy[0]
    table.round(4).to_csv(RESULTS / "ablation.csv", index=False)


if __name__ == "__main__":
    steps = {"validate": validate, "predict": predict, "ablation": ablation}
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=steps)
    step = steps[p.parse_args().step]
    RESULTS.mkdir(exist_ok=True)
    step(Calls())
