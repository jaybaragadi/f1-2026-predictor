"""
Time-aware model selection helpers.

``RaceTimeSeriesSplit`` is ``TimeSeriesSplit`` over *races* (groups) instead of
rows, so a race is never split between train and validation folds.

``TemporalStackingRegressor`` is a stacking ensemble whose meta-learner is fitted
on out-of-fold predictions produced with forward-chaining (past -> future)
folds. sklearn's ``StackingRegressor`` requires a partitioning CV (KFold), which
would train base models on future races to predict past ones.
"""

import numpy as np
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.model_selection import TimeSeriesSplit


class RaceTimeSeriesSplit:
    """Forward-chaining CV over chronologically ordered groups (races)."""

    def __init__(self, n_splits=5):
        self.n_splits = n_splits

    def get_n_splits(self, X=None, y=None, groups=None):
        return self.n_splits

    def split(self, X, y=None, groups=None):
        n = len(X)
        if groups is None:
            yield from TimeSeriesSplit(n_splits=self.n_splits).split(np.arange(n))
            return
        groups = np.asarray(groups)
        # Order of first appearance == chronological order (data is pre-sorted).
        _, first_idx = np.unique(groups, return_index=True)
        ordered = groups[np.sort(first_idx)]
        for tr_g, te_g in TimeSeriesSplit(n_splits=self.n_splits).split(ordered):
            train_mask = np.isin(groups, ordered[tr_g])
            test_mask = np.isin(groups, ordered[te_g])
            yield np.flatnonzero(train_mask), np.flatnonzero(test_mask)


class TemporalStackingRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, estimators, final_estimator, n_splits=5):
        self.estimators = estimators
        self.final_estimator = final_estimator
        self.n_splits = n_splits

    def _take(self, X, idx):
        return X.iloc[idx] if hasattr(X, 'iloc') else X[idx]

    def fit(self, X, y, groups=None):
        y = np.asarray(y, dtype=float)
        n_models = len(self.estimators)
        oof = np.full((len(y), n_models), np.nan)
        n_units = len(np.unique(groups)) if groups is not None else len(y)
        n_splits = min(self.n_splits, n_units - 1)
        if n_splits < 1:
            raise ValueError("TemporalStackingRegressor needs at least 2 races to fit")
        for tr, te in RaceTimeSeriesSplit(n_splits).split(X, y, groups):
            for j, (_, est) in enumerate(self.estimators):
                fitted = clone(est).fit(self._take(X, tr), y[tr])
                oof[te, j] = fitted.predict(self._take(X, te))
        mask = ~np.isnan(oof).any(axis=1)
        self.final_estimator_ = clone(self.final_estimator).fit(oof[mask], y[mask])
        self.estimators_ = [clone(est).fit(X, y) for _, est in self.estimators]
        self.named_estimators_ = {name: est for (name, _), est in zip(self.estimators, self.estimators_)}
        if hasattr(X, 'columns'):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X):
        base = np.column_stack([est.predict(X) for est in self.estimators_])
        return self.final_estimator_.predict(base)
