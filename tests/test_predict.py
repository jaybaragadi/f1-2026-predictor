import numpy as np
import pytest

from config import Config
from feature_engineering.build_features import build_features
from model.predict import F1RacePredictor, GridValidationError
from model.train_model import run_training


@pytest.fixture
def predictor(sandbox, raw_results):
    feats = build_features(raw_results, team_aliases={})
    feats.to_csv(Config.FEATURES_FILE, index=False)
    run_training(feats, run_cv=False)
    p = F1RacePredictor()
    assert p.load_model()
    return p


GRID = {1: 1, 2: 2, 3: 3, 4: 4, 5: 5, 6: 6, 7: 7}
RACE = {'name': 'Alpha Grand Prix', 'circuit_key': 'Alpha GP'}


def test_predictions_are_unique_ranks(predictor):
    out = predictor.predict(GRID, RACE)
    assert sorted(r['position'] for r in out) == list(range(1, 8))
    assert all(1 <= r['predicted_position'] <= 7 for r in out)


class _ConstantModel:
    named_steps = {'imputer': None}

    def predict(self, X):
        return np.full(len(X), 4.0)


def test_ties_are_broken_deterministically_by_grid_then_number(predictor):
    predictor.model = _ConstantModel()
    grid = {7: 1, 1: 2, 2: 3, 3: 4, 4: 5, 5: 6, 6: 7}
    out = predictor.predict(grid, RACE)
    assert [r['driver_number'] for r in out] == [7, 1, 2, 3, 4, 5, 6]
    assert [r['position'] for r in out] == list(range(1, 8))
    assert out == predictor.predict(grid, RACE)


def test_circuit_mapping_is_explicit(predictor, caplog):
    assert predictor._find_circuit_name({'name': 'Alpha Grand Prix', 'circuit_key': 'Alpha GP'}) == 'Alpha GP'
    assert predictor._find_circuit_name({'name': 'Brand New GP', 'circuit_key': ''}) is None
    with caplog.at_level('WARNING'):
        assert predictor._find_circuit_name({'name': 'beta gp'}) == 'Beta GP'
    assert 'Fuzzy circuit match' in caplog.text


def test_track_feature_miss_does_not_fall_back_to_other_track(predictor):
    feats = predictor.prepare_features(GRID, {'name': 'Brand New GP', 'circuit_key': ''})
    assert feats['DriverTrackAvg'].isna().all()      # -> training median via imputer
    assert (feats['CircuitRacesCount'] == 0).all()
    assert feats['Position_Rolling_3'].notna().all()  # generic driver form still used


def test_unknown_driver_number_rejected(predictor):
    with pytest.raises(GridValidationError):
        predictor.prepare_features({99: 1}, RACE)
