import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

import config
import season_data
from config import get_reference_path

ROOT = Path(__file__).resolve().parent.parent


def test_reference_paths_and_season_detection(tmp_path, monkeypatch):
    assert get_reference_path(2027, 'drivers', tmp_path).name == '2027_drivers.csv'
    for kind in ('drivers', 'teams', 'calendar'):
        get_reference_path(2026, kind, tmp_path).write_text('x\n')
    get_reference_path(2027, 'drivers', tmp_path).write_text('x\n')  # incomplete
    assert config.available_seasons(tmp_path) == [2026]
    monkeypatch.delenv('TARGET_SEASON', raising=False)
    assert config.resolve_season(tmp_path) == 2026
    monkeypatch.setenv('TARGET_SEASON', '2028')
    assert config.resolve_season(tmp_path) == 2028


def test_target_season_env_drives_config():
    code = "from config import Config; print(Config.SEASON, Config.YEARS_TO_COLLECT)"
    out = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, check=True,
                         env={**os.environ, 'TARGET_SEASON': '2027'}).stdout.strip()
    assert out == '2027 [2024, 2025, 2026]'


def test_loaders_and_records(sandbox):
    assert len(season_data.drivers_as_records(2026)) == 7
    assert season_data.defending_champion(2026)['code'] == 'AAA'
    assert season_data.races_as_records(2026)[1]['format'] == 'Sprint'
    assert season_data.driver_numbers(2026)[7] == 'CCC'


def test_offline_rollover_creates_next_season(sandbox):
    paths = season_data.rollover(2027, use_fastf1=False)
    assert all(p.exists() for p in paths.values())
    cal = season_data.load_calendar(2027)
    assert cal['Date'].iloc[0] == '2027-03-01' and len(cal) == 3
    # 2026 not collected -> champion flag copied from template.
    assert season_data.defending_champion(2027)['code'] == 'AAA'
    assert config.available_seasons() == [2026, 2027]


def test_rollover_sets_champion_from_completed_season(sandbox):
    from config import Config
    raw = pd.read_csv(Config.RAW_RESULTS_FILE)
    season_2026 = raw[(raw['Year'] == 2025) & (raw['Round'] <= 3)].assign(Year=2026)
    season_2026.loc[season_2026['DriverCode'] == 'CCC', 'Points'] = 100
    pd.concat([raw, season_2026]).to_csv(Config.RAW_RESULTS_FILE, index=False)
    season_data.rollover(2027, use_fastf1=False)
    champ = season_data.defending_champion(2027)
    assert champ['code'] == 'CCC'
    assert season_data.load_drivers(2027).set_index('DriverCode').loc['CCC', 'PreviousChampionships'] == 1
