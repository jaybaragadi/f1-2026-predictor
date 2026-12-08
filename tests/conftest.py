import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import config  # noqa: E402
import season_data  # noqa: E402
from config import Config  # noqa: E402

DRIVERS = [  # code, number, team
    ('AAA', 1, 'Alpha'), ('AAB', 2, 'Alpha'),
    ('BBA', 3, 'Beta'), ('BBB', 4, 'Beta'),
    ('CCA', 5, 'Gamma'), ('CCB', 6, 'Gamma'), ('CCC', 7, 'Gamma'),  # 3-car team
]
CIRCUITS = ['Alpha GP', 'Beta GP', 'Gamma GP', 'Delta GP', 'Epsilon GP']
POINTS = {1: 25, 2: 18, 3: 15, 4: 12, 5: 10, 6: 8, 7: 6}


def make_raw_results(seasons=(2023, 2024, 2025), seed=0):
    """Synthetic raw results: one retirement (NaN position) per race."""
    rng = np.random.default_rng(seed)
    rows = []
    for year in seasons:
        for rnd, circuit in enumerate(CIRCUITS, 1):
            grid = rng.permutation(len(DRIVERS)) + 1
            finish = rng.permutation(len(DRIVERS)) + 1
            dnf_idx = int(rng.integers(len(DRIVERS)))
            for i, (code, num, team) in enumerate(DRIVERS):
                dnf = i == dnf_idx
                rows.append({
                    'Year': year, 'RaceName': circuit, 'Round': rnd, 'DriverNumber': num,
                    'DriverCode': code, 'DriverName': code.title(), 'Team': team,
                    'GridPosition': int(grid[i]),
                    'Position': np.nan if dnf else int(finish[i]),
                    'Points': 0 if dnf else POINTS.get(int(finish[i]), 0),
                    'Status': 'Retired' if dnf else 'Finished',
                })
    return pd.DataFrame(rows)


def write_reference(ref_dir, season=2026):
    ref_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{
        'DriverNumber': num, 'DriverCode': code, 'DriverName': code.title(), 'Team': team,
        'PreviousChampionships': 1 if code == 'AAA' else 0, 'RookieYear': 2020,
        'IsDefendingChampion': int(code == 'AAA'),
    } for code, num, team in DRIVERS]).to_csv(config.get_reference_path(season, 'drivers', ref_dir), index=False)
    pd.DataFrame([{'Team': t, 'FullName': t, 'PowerUnit': 'X', 'HistoricalNames': '',
                   'ChampionshipsWon': 0, 'YearsInF1': 5, 'TeamTier': 'Mid', 'Notes': ''}
                  for t in ('Alpha', 'Beta', 'Gamma')]).to_csv(
        config.get_reference_path(season, 'teams', ref_dir), index=False)
    pd.DataFrame([
        {'Round': 1, 'RaceName': 'Alpha Grand Prix', 'Location': 'A', 'Date': f'{season}-03-01',
         'Format': 'Conventional', 'CircuitKey': 'Alpha GP'},
        {'Round': 2, 'RaceName': 'Beta GP', 'Location': 'B', 'Date': f'{season}-03-15',
         'Format': 'Sprint', 'CircuitKey': 'Beta GP'},
        {'Round': 3, 'RaceName': 'Brand New GP', 'Location': 'N', 'Date': f'{season}-04-01',
         'Format': 'Conventional', 'CircuitKey': ''},
    ]).to_csv(config.get_reference_path(season, 'calendar', ref_dir), index=False)


@pytest.fixture
def raw_results():
    return make_raw_results()


@pytest.fixture
def sandbox(tmp_path, monkeypatch):
    """Isolated reference/raw/model dirs with a synthetic 2026 season."""
    ref_dir, model_dir = tmp_path / 'reference', tmp_path / 'models'
    raw_file, feat_file = tmp_path / 'raw.csv', tmp_path / 'features.csv'
    write_reference(ref_dir)
    make_raw_results().to_csv(raw_file, index=False)
    monkeypatch.setattr(config, 'REFERENCE_DATA_DIR', ref_dir)
    for attr, val in [('REFERENCE_DATA_DIR', ref_dir), ('MODEL_DIR', model_dir), ('SEASON', 2026),
                      ('RAW_RESULTS_FILE', raw_file), ('FEATURES_FILE', feat_file),
                      ('FAST_TRAIN', True), ('TUNE_HYPERPARAMETERS', False)]:
        monkeypatch.setattr(Config, attr, val)
    season_data.clear_cache()
    yield tmp_path
    season_data.clear_cache()
