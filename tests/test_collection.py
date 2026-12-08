import json

import numpy as np
import pandas as pd

import auto_retrain
import grid_manager


def _fastf1_results():
    """Shape of fastf1 session.results for a race with two retirements and a DSQ."""
    return pd.DataFrame({
        'Abbreviation': ['AAA', 'BBA', 'CCA', 'AAB', 'CCC'],
        'DriverNumber': ['1', '3', '5', '2', '7'],
        'FullName': ['Aaa', 'Bba', 'Cca', 'Aab', 'Ccc'],
        'TeamName': ['Alpha', 'Beta', 'Gamma', 'Alpha', 'Gamma'],
        'Position': [1.0, 2.0, 3.0, np.nan, 5.0],
        'ClassifiedPosition': ['1', '2', 'D', 'R', 'R'],
        'GridPosition': [2.0, 1.0, 3.0, 0.0, 5.0],
        'Points': [25.0, 18.0, 0.0, 0.0, 0.0],
        'Status': ['Finished', '+1 Lap', 'Disqualified', 'Engine', 'Accident'],
    })


def test_collected_results_encode_dnfs(sandbox):
    import season_data
    out = auto_retrain.normalize_session_results(
        _fastf1_results(), 2026, 1, 'Alpha Grand Prix', drivers_df=season_data.load_drivers(2026))
    by_code = out.set_index('DriverCode')
    assert by_code['IsDNF'].to_dict() == {'AAA': 0, 'BBA': 0, 'CCA': 1, 'AAB': 1, 'CCC': 1}
    assert by_code.loc[['AAA', 'BBA'], 'Position'].tolist() == [1, 2]
    assert set(by_code.loc[['CCA', 'AAB', 'CCC'], 'Position']) == {3}
    assert by_code.loc['AAB', 'GridPosition'] == 5  # pit-lane start -> back of grid
    assert list(out.columns) == auto_retrain.RAW_COLUMNS


def test_append_is_idempotent(sandbox):
    from config import Config
    import season_data
    rows = auto_retrain.normalize_session_results(
        _fastf1_results(), 2026, 1, 'Alpha Grand Prix', drivers_df=season_data.load_drivers(2026))
    assert auto_retrain.append_raw_results(rows) is True
    assert auto_retrain.append_raw_results(rows) is False
    raw = pd.read_csv(Config.RAW_RESULTS_FILE)
    assert (raw['Year'] == 2026).sum() == len(rows)
    assert auto_retrain.stored_rounds(2026) == {1}


def test_grid_manager_fallback_uses_local_results(sandbox, tmp_path):
    grid = grid_manager.create_fallback_grid(2026)
    assert grid['source'] == 'fallback_2025_standings'
    assert sorted(grid['positions'].values()) == list(range(1, 8))
    assert grid_manager.fetch_championship_grid(2026) is None  # no 2026 results yet
    path = tmp_path / 'grid.json'
    grid_manager.save_default_grid(grid, path)
    assert json.loads(path.read_text())['positions'] == grid['positions']


def test_no_ergast_anywhere():
    import re
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    usage = re.compile(r'fastf1\.ergast|import\s+Ergast|Ergast\(')
    offenders = [p for p in root.rglob('*.py')
                 if '.venv' not in p.parts and p.name != 'test_collection.py'
                 and usage.search(p.read_text(encoding='utf-8', errors='ignore'))]
    assert not offenders, offenders
