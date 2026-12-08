import numpy as np
import pandas as pd

from config import Config
from feature_engineering.build_features import build_features
from model.ensemble import RaceTimeSeriesSplit
from model.train_model import prepare_features, run_training, temporal_train_test_split


def test_race_time_series_split_is_forward_chaining():
    groups = np.repeat(np.arange(10), 3)
    X = np.zeros((30, 1))
    for tr, te in RaceTimeSeriesSplit(4).split(X, groups=groups):
        assert groups[tr].max() < groups[te].min()
        assert not set(groups[tr]) & set(groups[te])


def test_temporal_holdout_is_most_recent_races(raw_results):
    X, y, cols, groups, df = prepare_features(build_features(raw_results, team_aliases={}))
    tr, te = temporal_train_test_split(groups, test_size=0.2)
    assert df['Date'].iloc[tr].max() < df['Date'].iloc[te].min()
    assert df['Date'].iloc[te].nunique() == 3  # 20% of 15 races


def test_train_predict_round_trip_with_train_only_imputation(sandbox, raw_results):
    feats = build_features(raw_results, team_aliases={})
    result = run_training(feats, run_cv=True)
    model = result['model']
    assert set(model.named_steps) == {'imputer', 'scaler', 'model'}

    # Imputer medians come from the training rows only.
    train_medians = result['X_train'].median().to_numpy()
    fitted = model.named_steps['imputer'].statistics_
    assert np.allclose(np.nan_to_num(fitted), np.nan_to_num(train_medians))

    m = result['metrics']
    assert 0 < m['train_accuracy_2pos'] <= 100 and m['cv']['method'] == 'RaceTimeSeriesSplit'
    preds = model.predict(result['X_test'])
    assert len(preds) == len(result['X_test']) and np.isfinite(preds).all()

    for name in ('f1_race_predictor_model.pkl', 'feature_columns.pkl', 'model_metadata.json'):
        assert (Config.MODEL_DIR / name).exists()
    meta = pd.read_json(Config.MODEL_DIR / 'model_metadata.json', typ='series')
    assert meta['season'] == 2026 and meta['cv_method'] == 'RaceTimeSeriesSplit'
