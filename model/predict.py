"""
Race prediction for any season.

``F1RacePredictor`` loads the trained pipeline (imputer -> scaler -> ensemble),
the season's reference data (``Config.SEASON`` by default) and a per-driver /
team / circuit cache of the latest leak-free features, and returns a unique,
deterministically ordered finishing order.

    from model.predict import F1RacePredictor
    p = F1RacePredictor(); p.load_model()
    p.predict({1: 1, 81: 2, ...}, {"name": "Monaco Grand Prix", "circuit_key": "Monaco Grand Prix"})
"""

import difflib
import logging
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Config  # noqa: E402
import season_data  # noqa: E402

logger = logging.getLogger('f1_predictor')

# Feature groups used to route lookups to the right cache
_TRACK_DRIVER_FEATS = {'DriverTrackAvg', 'DriverTrackBest', 'CircuitBestPosition', 'CircuitRacesCount'}
_TRACK_TEAM_FEATS = {'TeamTrackAvg', 'TeamCircuitBest'}
_CIRCUIT_FEATS = {'CircuitAvgPosition'}
_TEAM_FEATS = {'TeamYearPoints', 'TeamYearAvgPosition', 'TeamRaceAvgPosition',
               'TeamYearReliability', 'TeamYearBest', 'TeamRecentForm'}

# Exact defaults where "no history" has a well-defined value. Anything else that
# is missing is passed as NaN and filled by the pipeline's training-set medians.
_FEATURE_DEFAULTS = {
    'CircuitRacesCount': 0.0,
    'CareerRaceCount': 0.0,
    'RacesWithTeam': 0.0,
    'CareerPodiums': 0.0,
    'CareerWins': 0.0,
    'CareerPoints': 0.0,
    'ChampionshipPoints': 0.0,
    'GapToLeader': 0.0,
    'FightingForTitle': 0.0,
}


class GridValidationError(ValueError):
    """Invalid user-supplied grid (-> HTTP 400)."""


# -------------------- Predictor --------------------
class F1RacePredictor:
    """Race predictor — builds features from the historical feature dataset."""

    def __init__(self, season=None, model_dir=None, features_file=None):
        self.season = int(season or Config.SEASON)
        self.model_dir = Path(model_dir or Config.MODEL_DIR)
        self.features_file = Path(features_file or Config.FEATURES_FILE)
        self.model = None
        self.feature_columns = None
        self.drivers = None
        self.teams = None
        self.calendar = None
        self.team_aliases = {}
        self.feature_cache = None

    # ------------------------------------------------------------------
    def load_model(self):
        try:
            self.model = joblib.load(self.model_dir / "f1_race_predictor_model.pkl")
            self.feature_columns = list(joblib.load(self.model_dir / "feature_columns.pkl"))
            if not hasattr(self.model, 'named_steps') or 'imputer' not in self.model.named_steps:
                raise RuntimeError("Model artifact is not an imputer/scaler/model Pipeline; "
                                   "retrain with model/train_model.py")

            self.drivers = season_data.load_drivers(self.season)
            self.teams = season_data.load_teams(self.season)
            self.calendar = season_data.load_calendar(self.season)
            self.team_aliases = season_data.team_aliases(self.season)
            self.feature_cache = self._build_feature_cache()

            logger.info("Model loaded: %d features, season %d, %d drivers, %d cached circuits",
                        len(self.feature_columns), self.season, len(self.drivers),
                        len(self.feature_cache['circuit']))
            return True
        except Exception:
            logger.exception("Error loading model from %s", self.model_dir)
            return False

    # ------------------------------------------------------------------
    def _build_feature_cache(self):
        features_df = None
        if self.features_file.exists():
            features_df = pd.read_csv(self.features_file)
        elif Config.RAW_RESULTS_FILE.exists():
            from feature_engineering.build_features import build_features
            features_df = build_features(pd.read_csv(Config.RAW_RESULTS_FILE))

        empty = {'driver': {}, 'team': {}, 'track_driver': {}, 'track_team': {}, 'circuit': {}}
        if features_df is None or features_df.empty:
            logger.warning("No feature data found — using neutral defaults for all drivers")
            return empty

        if 'Date' in features_df.columns:
            features_df['Date'] = pd.to_datetime(features_df['Date'])
            features_df = features_df.sort_values('Date')

        circuit_col = 'Circuit' if 'Circuit' in features_df.columns else 'RaceName'
        team_col = 'TeamKey' if 'TeamKey' in features_df.columns else 'Team'
        features_df = features_df.assign(_TeamKey=features_df[team_col].map(
            lambda t: self.team_aliases.get(t, t)))

        def latest(keys):
            return {k: g.iloc[-1].to_dict() for k, g in features_df.groupby(keys)}

        return {
            'driver': latest('DriverCode'),
            'team': latest('_TeamKey'),
            'track_driver': latest(['DriverCode', circuit_col]),
            'track_team': latest(['_TeamKey', circuit_col]),
            'circuit': latest(circuit_col),
        }

    # ------------------------------------------------------------------
    def _find_circuit_name(self, race_info):
        """
        Map a race to the circuit key used in historical data.

        1. Explicit ``circuit_key`` from the season calendar (blank = new venue,
           no history -> None).
        2. Logged fallback: exact / case-insensitive / close fuzzy match on the race name.
        """
        known = set(self.feature_cache['circuit']) if self.feature_cache else set()
        race_name = race_info.get('name', '')
        if 'circuit_key' in race_info:
            key = (race_info.get('circuit_key') or '').strip()
            if not key:
                logger.info("'%s' has no historical circuit mapping (new venue) — "
                            "track features use training medians", race_name)
                return None
            if key in known:
                return key
            logger.warning("Calendar circuit_key '%s' for '%s' not found in historical data; "
                           "trying fuzzy match", key, race_name)
            race_name = key

        if not known or not race_name:
            return None
        lowered = {c.lower(): c for c in known}
        match = lowered.get(race_name.lower())
        if match is None:
            close = difflib.get_close_matches(race_name.lower(), list(lowered), n=1, cutoff=0.85)
            match = lowered[close[0]] if close else None
        if match:
            logger.warning("Fuzzy circuit match: '%s' -> '%s' (add CircuitKey to the calendar CSV)",
                           race_name, match)
        else:
            logger.warning("No circuit match for '%s' — track features use training medians", race_name)
        return match

    @staticmethod
    def _get_cached(cache_dict, key, feature):
        val = cache_dict.get(key, {}).get(feature)
        if val is None or (isinstance(val, float) and np.isnan(val)):
            return None
        return float(val)

    def _feature_value(self, feat, grid_pos, driver_code, team_key, circuit):
        cache = self.feature_cache
        if feat == 'GridPosition':
            return float(grid_pos)
        if feat in _TRACK_DRIVER_FEATS:
            val = self._get_cached(cache['track_driver'], (driver_code, circuit), feat) if circuit else None
        elif feat in _TRACK_TEAM_FEATS:
            val = self._get_cached(cache['track_team'], (team_key, circuit), feat) if circuit else None
        elif feat in _CIRCUIT_FEATS:
            val = self._get_cached(cache['circuit'], circuit, feat) if circuit else None
        elif feat in _TEAM_FEATS:
            val = self._get_cached(cache['team'], team_key, feat)
        else:
            val = self._get_cached(cache['driver'], driver_code, feat)
        # Track/team/circuit cache misses never fall through to the driver's
        # latest (different-track) row: use an exact default or NaN, which the
        # pipeline imputes with the training median.
        if val is None:
            val = _FEATURE_DEFAULTS.get(feat, np.nan)
        return val

    def prepare_features(self, grid_positions_by_number, race_info):
        circuit = self._find_circuit_name(race_info)
        by_number = self.drivers.set_index('DriverNumber')
        rows = []
        for driver_num, grid_pos in grid_positions_by_number.items():
            num = int(driver_num)
            if num not in by_number.index:
                raise GridValidationError(f"Driver number {num} not found in {self.season} drivers")
            driver = by_number.loc[num]
            team_key = self.team_aliases.get(driver['Team'], driver['Team'])
            row = {feat: self._feature_value(feat, grid_pos, driver['DriverCode'], team_key, circuit)
                   for feat in self.feature_columns}
            row.update({'DriverNumber': num, 'DriverName': driver['DriverName'],
                        'DriverCode': driver['DriverCode'], 'Team': driver['Team']})
            rows.append(row)
        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    def predict(self, grid_positions_by_number, race_info):
        features_df = self.prepare_features(grid_positions_by_number, race_info)
        n = len(features_df)
        raw = np.asarray(self.model.predict(features_df[self.feature_columns]), dtype=float)
        raw = np.clip(raw, 1, n)

        # Unique finishing order: rank by prediction; ties broken by grid
        # position, then driver number (deterministic).
        order = np.lexsort((features_df['DriverNumber'].to_numpy(),
                            features_df['GridPosition'].to_numpy(), raw))
        results = []
        for position, i in enumerate(order, 1):
            row = features_df.iloc[i]
            grid = int(row['GridPosition'])
            results.append({
                "position": position,
                "predicted_position": float(raw[i]),
                "driver_number": int(row['DriverNumber']),
                "driver_code": row['DriverCode'],
                "driver_name": row['DriverName'],
                "team": row['Team'],
                "grid_position": grid,
                "position_change": grid - position,
            })
        return results
