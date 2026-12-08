"""
Central configuration for the F1 Race Predictor.

Everything season-specific lives in per-season reference CSVs under
``data/reference`` (``{season}_drivers.csv``, ``{season}_teams.csv``,
``{season}_calendar.csv``). Pointing the project at a new season only requires
creating those files (see ``python season_data.py rollover --season YYYY``)
and, optionally, setting the ``TARGET_SEASON`` environment variable.

Season resolution order:
  1. ``TARGET_SEASON`` env var, if set.
  2. The latest season that has a complete set of reference files.
  3. The current calendar year + 1 (no reference data yet -> run rollover).
"""

import os
import re
from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / 'data'
RAW_DATA_DIR = DATA_DIR / 'raw'
PROCESSED_DATA_DIR = DATA_DIR / 'processed'
REFERENCE_DATA_DIR = Path(os.getenv('F1_REFERENCE_DIR', DATA_DIR / 'reference'))
MODEL_DIR = Path(os.getenv('F1_MODEL_DIR', PROJECT_ROOT / 'model' / 'saved_models'))
RESULTS_DIR = PROJECT_ROOT / 'results'

REFERENCE_KINDS = ('drivers', 'teams', 'calendar')
_REFERENCE_FILE_RE = re.compile(r'^(\d{4})_(drivers|teams|calendar)\.csv$')


def get_reference_path(season, kind, reference_dir=None):
    """Canonical path of a season reference file, e.g. data/reference/2027_drivers.csv."""
    if kind not in REFERENCE_KINDS:
        raise ValueError(f"Unknown reference kind {kind!r}; expected one of {REFERENCE_KINDS}")
    return Path(reference_dir or REFERENCE_DATA_DIR) / f'{int(season)}_{kind}.csv'


def available_seasons(reference_dir=None):
    """Seasons that have all reference files (drivers, teams, calendar)."""
    ref_dir = Path(reference_dir or REFERENCE_DATA_DIR)
    if not ref_dir.exists():
        return []
    found = {}
    for path in ref_dir.iterdir():
        m = _REFERENCE_FILE_RE.match(path.name)
        if m:
            found.setdefault(int(m.group(1)), set()).add(m.group(2))
    return sorted(s for s, kinds in found.items() if kinds >= set(REFERENCE_KINDS))


def resolve_season(reference_dir=None):
    env_value = os.getenv('TARGET_SEASON')
    if env_value:
        return int(env_value)
    seasons = available_seasons(reference_dir)
    if seasons:
        return seasons[-1]
    return date.today().year + 1


def _parse_origins(value):
    return [o.strip() for o in value.split(',') if o.strip()]


class Config:
    PROJECT_ROOT = PROJECT_ROOT
    DATA_DIR = DATA_DIR
    RAW_DATA_DIR = RAW_DATA_DIR
    PROCESSED_DATA_DIR = PROCESSED_DATA_DIR
    REFERENCE_DATA_DIR = REFERENCE_DATA_DIR
    MODEL_DIR = MODEL_DIR
    RESULTS_DIR = RESULTS_DIR

    RAW_RESULTS_FILE = RAW_DATA_DIR / 'historical_race_results.csv'
    FEATURES_FILE = PROCESSED_DATA_DIR / 'f1_race_features.csv'

    SEASON = resolve_season()
    HISTORY_SEASONS = int(os.getenv('HISTORY_SEASONS', 3))
    YEARS_TO_COLLECT = list(range(SEASON - HISTORY_SEASONS, SEASON))
    # Most recent completed season weighted highest.
    YEAR_WEIGHTS = {SEASON - 1: 2.5, SEASON - 2: 1.5, SEASON - 3: 0.5}

    MIN_RACES_FOR_AVG = 3
    RETRAIN_AFTER_RACES = 1

    SECRET_KEY = os.getenv('SECRET_KEY', 'f1-predictor-dev')
    HOST = os.getenv('HOST', '0.0.0.0')
    PORT = int(os.getenv('PORT', 5001))
    # The frontend is served by the same Flask app (same-origin), so only local
    # dev origins are allowed cross-origin by default. Override with a
    # comma-separated CORS_ORIGINS env var (e.g. your Render URL).
    CORS_ORIGINS = _parse_origins(
        os.getenv('CORS_ORIGINS', 'http://localhost:5001,http://127.0.0.1:5001')
    )

    RANDOM_STATE = 42
    TEST_SIZE = 0.2
    CV_FOLDS = 5
    TUNE_HYPERPARAMETERS = os.getenv('F1_TUNE_HYPERPARAMETERS', '1') == '1'
    # Smaller/faster models for CI smoke runs.
    FAST_TRAIN = os.getenv('F1_FAST_TRAIN', '0') == '1'
    CHECK_OVERFITTING = True
    MAX_TRAIN_TEST_GAP = 0.15

    AUTO_RETRAIN_ENABLED = True


# Module-level aliases for scripts that import names directly.
SEASON = CURRENT_SEASON = Config.SEASON
YEARS_TO_COLLECT = Config.YEARS_TO_COLLECT
YEAR_WEIGHTS = Config.YEAR_WEIGHTS
MIN_RACES_FOR_AVG = Config.MIN_RACES_FOR_AVG
RETRAIN_AFTER_RACES = Config.RETRAIN_AFTER_RACES
SECRET_KEY = Config.SECRET_KEY
HOST = Config.HOST
PORT = Config.PORT
CORS_ORIGINS = Config.CORS_ORIGINS
RANDOM_STATE = Config.RANDOM_STATE
TEST_SIZE = Config.TEST_SIZE
CV_FOLDS = Config.CV_FOLDS
AUTO_RETRAIN_ENABLED = Config.AUTO_RETRAIN_ENABLED
