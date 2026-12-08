"""
F1 race model training (leak-free, temporal validation).

* Rows are sorted chronologically; the hold-out test set is the most recent
  ``Config.TEST_SIZE`` fraction of *races* (never a random split).
* Imputation (training medians) and scaling live inside a sklearn ``Pipeline``
  fitted on the training split only and serialized with the model.
* Hyperparameter search, stacking and cross-validation all use forward-chaining
  folds over races (``RaceTimeSeriesSplit``, a grouped ``TimeSeriesSplit``).

Usage: python model/train_model.py
Env:   F1_FAST_TRAIN=1 (small/fast models), F1_TUNE_HYPERPARAMETERS=0 (skip search)
"""

import json
import math
import sys
import warnings
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Config  # noqa: E402
from feature_engineering.build_features import RACE_KEY, feature_columns  # noqa: E402
from model.ensemble import RaceTimeSeriesSplit, TemporalStackingRegressor  # noqa: E402

warnings.filterwarnings('ignore', category=UserWarning)

TARGET = 'Position'
MODEL_FILE = 'f1_race_predictor_model.pkl'
FEATURES_FILE = 'feature_columns.pkl'
METADATA_FILE = 'model_metadata.json'


def _cv_folds():
    return 3 if Config.FAST_TRAIN else Config.CV_FOLDS


# ==================== DATA ====================
def load_data(path=None):
    path = Path(path or Config.FEATURES_FILE)
    if not path.exists():
        sys.exit(f"❌ Training data not found: {path}\nRun: python feature_engineering/build_features.py")
    df = pd.read_csv(path)
    print(f"✓ Loaded {len(df)} rows from {path.name}")
    return df


def prepare_features(df):
    """Sort chronologically; return X (NaNs kept), y, feature names, race groups, sorted df."""
    df = df.copy()
    df[RACE_KEY] = pd.to_datetime(df[RACE_KEY])
    df = df.sort_values([RACE_KEY, 'DriverCode']).reset_index(drop=True)
    cols = feature_columns(df)
    X = df[cols].astype(float)
    y = df[TARGET].astype(float)
    groups = df[RACE_KEY].astype('int64').to_numpy()
    return X, y, cols, groups, df


def temporal_train_test_split(groups, test_size=None):
    """Hold out the most recent races. Returns (train_idx, test_idx)."""
    test_size = Config.TEST_SIZE if test_size is None else test_size
    races = pd.unique(groups)  # already chronological
    n_test = max(1, math.ceil(len(races) * test_size))
    test_races = set(races[-n_test:])
    is_test = np.isin(groups, list(test_races))
    return np.flatnonzero(~is_test), np.flatnonzero(is_test)


# ==================== MODELS ====================
def _preprocess_steps():
    return [
        ('imputer', SimpleImputer(strategy='median', keep_empty_features=True)),
        ('scaler', StandardScaler()),
    ]


def _tune(estimator, grid, X, y, groups, name):
    pipe = Pipeline(_preprocess_steps() + [('est', estimator)])
    search = GridSearchCV(
        pipe, {f'est__{k}': v for k, v in grid.items()},
        cv=list(RaceTimeSeriesSplit(_cv_folds()).split(X, y, groups)),
        scoring='r2', n_jobs=-1,
    )
    search.fit(X, y)
    print(f"  ✓ {name}: best temporal-CV R² {search.best_score_:.4f} {search.best_params_}")
    return search.best_estimator_.named_steps['est']


def get_models(tune=False, X_train=None, y_train=None, groups=None):
    rs = Config.RANDOM_STATE
    n_trees = 50 if Config.FAST_TRAIN else 200
    xgb = XGBRegressor(n_estimators=n_trees, max_depth=5, learning_rate=0.05, random_state=rs, n_jobs=1)
    rf = RandomForestRegressor(n_estimators=n_trees, max_depth=20, random_state=rs, n_jobs=1)
    if tune and X_train is not None:
        print("\nHyperparameter tuning (temporal CV)...")
        xgb = _tune(xgb, {'max_depth': [3, 5, 7], 'learning_rate': [0.01, 0.05, 0.1],
                          'n_estimators': [100, 200]}, X_train, y_train, groups, 'XGBoost')
        rf = _tune(rf, {'n_estimators': [100, 200], 'max_depth': [10, 20, None],
                        'min_samples_split': [2, 5]}, X_train, y_train, groups, 'RandomForest')
    return {
        'ridge': Ridge(alpha=10.0),
        'lasso': Lasso(alpha=1.0),
        'xgboost': xgb,
        'gb': GradientBoostingRegressor(n_estimators=n_trees, max_depth=5, learning_rate=0.05, random_state=rs),
        'rf': rf,
    }


def build_pipeline(models):
    stack = TemporalStackingRegressor(
        estimators=list(models.items()), final_estimator=Ridge(alpha=10.0), n_splits=_cv_folds()
    )
    pipe = Pipeline(_preprocess_steps() + [('model', stack)])
    pipe.set_output(transform='pandas')
    return pipe


def train_model(X_train, y_train, groups_train, feature_names, tune=None):
    tune = (Config.TUNE_HYPERPARAMETERS and not Config.FAST_TRAIN) if tune is None else tune
    models = get_models(tune, X_train, y_train, groups_train)
    pipeline = build_pipeline(models)
    print("\nTraining stacking ensemble (Ridge, Lasso, XGBoost, GB, RF -> Ridge)...")
    pipeline.fit(X_train, y_train, model__groups=groups_train)
    xgb = pipeline.named_steps['model'].named_estimators_['xgboost']
    importance = dict(zip(feature_names, map(float, xgb.feature_importances_)))
    return pipeline, importance


# ==================== EVALUATION ====================
def accuracy_within_n(y_true, y_pred, n):
    return float(np.mean(np.abs(np.asarray(y_true) - np.asarray(y_pred)) <= n) * 100)


def temporal_cv_scores(pipeline, X, y, groups, n_splits=None):
    scores = []
    for tr, te in RaceTimeSeriesSplit(n_splits or _cv_folds()).split(X, y, groups):
        fold = clone(pipeline).fit(X.iloc[tr], y.iloc[tr], model__groups=groups[tr])
        scores.append(r2_score(y.iloc[te], fold.predict(X.iloc[te])))
    return np.array(scores)


def evaluate_model(model, X_train, y_train, X_test, y_test, groups_train=None, feature_importance=None,
                   run_cv=True):
    train_pred = model.predict(X_train)
    test_pred = model.predict(X_test)
    metrics = {
        'train': {'mae': mean_absolute_error(y_train, train_pred),
                  'rmse': float(np.sqrt(mean_squared_error(y_train, train_pred))),
                  'r2': r2_score(y_train, train_pred)},
        'test': {'mae': mean_absolute_error(y_test, test_pred),
                 'rmse': float(np.sqrt(mean_squared_error(y_test, test_pred))),
                 'r2': r2_score(y_test, test_pred)},
        'train_accuracy_2pos': accuracy_within_n(y_train, train_pred, 2),
        'accuracy_2pos': accuracy_within_n(y_test, test_pred, 2),
    }
    if run_cv and groups_train is not None:
        cv = temporal_cv_scores(model, X_train, y_train, groups_train)
        metrics['cv'] = {'mean_r2': float(cv.mean()), 'std_r2': float(cv.std()), 'method': 'RaceTimeSeriesSplit'}
    else:
        metrics['cv'] = {'mean_r2': None, 'std_r2': None, 'method': None}

    print("\nMODEL EVALUATION")
    for split in ('train', 'test'):
        m = metrics[split]
        print(f"  {split:5s} MAE {m['mae']:.3f} | RMSE {m['rmse']:.3f} | R² {m['r2']:.3f}")
    print(f"  ±2 accuracy: train {metrics['train_accuracy_2pos']:.1f}% | test {metrics['accuracy_2pos']:.1f}%")
    if metrics['cv']['mean_r2'] is not None:
        print(f"  Temporal CV R²: {metrics['cv']['mean_r2']:.3f} ± {metrics['cv']['std_r2']:.3f}")
    gap = metrics['train']['r2'] - metrics['test']['r2']
    if Config.CHECK_OVERFITTING and gap > Config.MAX_TRAIN_TEST_GAP:
        print(f"  ⚠ Train/test R² gap {gap:.3f} > {Config.MAX_TRAIN_TEST_GAP}")
    if feature_importance:
        print("  Top features: " + ", ".join(
            f"{k} ({v:.3f})" for k, v in sorted(feature_importance.items(), key=lambda x: -x[1])[:8]))
    return metrics


# ==================== SAVE ====================
def save_model(model, feature_cols, metrics, feature_importance, model_dir=None, extra_metadata=None):
    model_dir = Path(model_dir or Config.MODEL_DIR)
    model_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_dir / MODEL_FILE, compress=3)
    joblib.dump(list(feature_cols), model_dir / FEATURES_FILE)
    stale_scaler = model_dir / 'scaler.pkl'  # scaler now lives inside the pipeline
    if stale_scaler.exists():
        stale_scaler.unlink()

    metadata = {
        'training_date': datetime.now().isoformat(),
        'season': Config.SEASON,
        'n_features': len(feature_cols),
        'test_accuracy': f"{metrics['accuracy_2pos']:.1f}%",
        'train_accuracy': f"{metrics['train_accuracy_2pos']:.1f}%",
        'test_r2': metrics['test']['r2'],
        'test_mae': metrics['test']['mae'],
        'cv_r2_mean': metrics['cv']['mean_r2'],
        'cv_r2_std': metrics['cv']['std_r2'],
        'cv_method': metrics['cv']['method'],
        'overfitting_gap': metrics['train']['r2'] - metrics['test']['r2'],
        'feature_importance': {k: float(v) for k, v in
                               sorted(feature_importance.items(), key=lambda x: -x[1])[:20]},
    }
    metadata.update(extra_metadata or {})
    with open(model_dir / METADATA_FILE, 'w') as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"✓ Saved model artifacts to {model_dir}")
    return metadata


# ==================== ENTRY POINTS ====================
def run_training(features_df, model_dir=None, save=True, tune=None, run_cv=True):
    """Full temporal train/evaluate/save cycle. Returns a dict of artifacts + metrics."""
    X, y, cols, groups, df = prepare_features(features_df)
    train_idx, test_idx = temporal_train_test_split(groups)
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    g_train = groups[train_idx]
    test_period = (df[RACE_KEY].iloc[test_idx].min(), df[RACE_KEY].iloc[test_idx].max())
    print(f"✓ {len(cols)} features | train {len(train_idx)} rows | test {len(test_idx)} rows "
          f"(most recent races, {test_period[0].date()} → {test_period[1].date()})")

    model, importance = train_model(X_train, y_train, g_train, cols, tune=tune)
    metrics = evaluate_model(model, X_train, y_train, X_test, y_test, g_train, importance, run_cv=run_cv)
    if save:
        save_model(model, cols, metrics, importance, model_dir, extra_metadata={
            'n_train': int(len(train_idx)), 'n_test': int(len(test_idx)),
            'test_period': [str(test_period[0].date()), str(test_period[1].date())],
        })
    return {
        'model': model, 'feature_cols': cols, 'metrics': metrics, 'feature_importance': importance,
        'X_train': X_train, 'y_train': y_train, 'X_test': X_test, 'y_test': y_test,
        'groups_train': g_train,
    }


def main():
    print(f"F1 RACE PREDICTOR - TRAINING (target season {Config.SEASON})")
    result = run_training(load_data())
    print(f"\n✅ Done. Test ±2 accuracy {result['metrics']['accuracy_2pos']:.1f}%, "
          f"test R² {result['metrics']['test']['r2']:.3f}")


if __name__ == "__main__":
    main()
