"""
Feature Engineering for F1 Race Predictor
=========================================

Every feature for a race uses only information available *before* that race:

* Driver features: per-driver rolling/expanding stats followed by ``shift(1)``.
* Team / circuit features: aggregated per race first, then accumulated over
  *previous races only*, so a teammate's (or any other driver's) result in the
  same race never leaks into the row.
* Missing values (e.g. a driver's debut) are left as NaN; imputation is fitted
  on the training split only inside the model pipeline (model/train_model.py).

DNFs are encoded explicitly before any feature is built (see
``utils.data_utils.encode_dnf_positions``).
"""

import sys
import warnings
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Config  # noqa: E402
from utils.data_utils import encode_dnf_positions, encode_grid_positions  # noqa: E402

warnings.filterwarnings('ignore', category=FutureWarning)

RACE_KEY = 'Date'  # one unique Date per race (synthesised from Year+Round when absent)

# Columns that describe the race outcome or identify rows; never model inputs.
NON_FEATURE_COLUMNS = [
    'Position', 'Points', 'PositionsGained', 'Status', 'IsDNF', 'ClassifiedPosition',
    'DriverNumber', 'DriverCode', 'DriverName', 'Driver', 'Team', 'TeamName', 'TeamKey',
    'Circuit', 'RaceName', 'Date', 'Year', 'Round', 'Season', 'RacePaceVsQuali',
]


def _team_alias_map():
    try:
        from season_data import team_aliases
        return team_aliases(Config.SEASON)
    except Exception:
        return {}


# ==================== HELPERS ====================
def _prior_race_stat(df, group_cols, value_col, how, window=None):
    """
    Per-group statistic of ``value_col`` over races strictly before the current
    race. ``how`` is 'mean', 'sum' or 'min'; ``window`` limits to the last N races.
    Returns an array aligned with ``df``.
    """
    keys = list(group_cols) + [RACE_KEY]
    g = df.groupby(keys, sort=True)[value_col]
    per_race = pd.DataFrame({'sum': g.sum(), 'count': g.count(), 'min': g.min()}).reset_index()
    per_race = per_race.sort_values(keys)
    grouped = per_race.groupby(list(group_cols), sort=False)

    def acc(col, func):
        if window:
            return grouped[col].transform(lambda x: getattr(x.rolling(window, min_periods=1), func)().shift(1))
        return grouped[col].transform(lambda x: getattr(x, 'cum' + func)().shift(1))

    if how == 'mean':
        per_race['stat'] = acc('sum', 'sum') / acc('count', 'sum')
    elif how == 'sum':
        per_race['stat'] = acc('sum', 'sum')
    elif how == 'min':
        per_race['stat'] = acc('min', 'min')
    else:
        raise ValueError(how)

    merged = df[keys].merge(per_race[keys + ['stat']], on=keys, how='left')
    return merged['stat'].to_numpy()


def _driver_shifted(df, col, func):
    """Apply ``func`` to each driver's chronological series, then shift(1)."""
    return df.groupby('DriverCode')[col].transform(lambda x: func(x).shift(1))


# ==================== ROLLING FEATURES ====================
def add_rolling_features(df, windows=(3, 5, 10)):
    df = df.sort_values(['DriverCode', RACE_KEY])
    for w in windows:
        roll_mean = lambda x, w=w: x.rolling(w, min_periods=1).mean()  # noqa: E731
        roll_sum = lambda x, w=w: x.rolling(w, min_periods=1).sum()  # noqa: E731
        df[f'Position_Rolling_{w}'] = _driver_shifted(df, 'Position', roll_mean)
        df[f'Points_Rolling_{w}'] = _driver_shifted(df, 'Points', roll_mean)
        df[f'PositionsGained_Rolling_{w}'] = _driver_shifted(df, 'PositionsGained', roll_mean)
        df[f'Podiums_Rolling_{w}'] = _driver_shifted(df, '_Podium', roll_sum)
        df[f'DNF_Rolling_{w}'] = _driver_shifted(df, 'IsDNF', roll_sum)
    return df


# ==================== TRACK-SPECIFIC FEATURES ====================
def add_track_features(df):
    df = df.sort_values(['DriverCode', RACE_KEY])
    by_driver_circuit = df.groupby(['DriverCode', 'Circuit'])['Position']
    df['DriverTrackAvg'] = by_driver_circuit.transform(lambda x: x.expanding().mean().shift(1))
    df['DriverTrackBest'] = by_driver_circuit.transform(lambda x: x.expanding().min().shift(1))
    df['CircuitBestPosition'] = df['DriverTrackBest']
    df['CircuitRacesCount'] = df.groupby(['DriverCode', 'Circuit']).cumcount()

    df['TeamTrackAvg'] = _prior_race_stat(df, ['TeamKey', 'Circuit'], 'Position', 'mean')
    df['TeamCircuitBest'] = _prior_race_stat(df, ['TeamKey', 'Circuit'], 'Position', 'min')
    df['CircuitAvgPosition'] = _prior_race_stat(df, ['Circuit'], 'Position', 'mean')
    return df


# ==================== MOMENTUM FEATURES ====================
def add_momentum_features(df):
    df = df.sort_values(['DriverCode', RACE_KEY])

    def slope(y):
        return np.polyfit(np.arange(len(y)), y, 1)[0] if len(y) >= 2 else 0.0

    df['PositionTrend_3'] = _driver_shifted(
        df, 'Position', lambda x: x.rolling(3, min_periods=2).apply(slope, raw=True))
    df['PointsMomentum'] = df.groupby('DriverCode')['Points'].transform(
        lambda x: x.rolling(3, min_periods=1).mean().shift(1)
        / x.expanding().mean().shift(1).replace(0, np.nan)
    )
    df['WinStreak'] = _driver_shifted(df, '_Win', lambda x: x.rolling(5, min_periods=1).sum())
    df['PodiumStreak'] = _driver_shifted(df, '_Podium', lambda x: x.rolling(5, min_periods=1).sum())
    df['PointsFinishStreak'] = _driver_shifted(df, '_PointsFinish', lambda x: x.rolling(5, min_periods=1).sum())
    df['RecentReliability'] = _driver_shifted(df, '_Finished', lambda x: x.rolling(5, min_periods=1).sum())
    return df


# ==================== TEAM FEATURES ====================
def add_team_features(df):
    df['TeamYearAvgPosition'] = _prior_race_stat(df, ['TeamKey', 'Year'], 'Position', 'mean')
    df['TeamYearPoints'] = np.nan_to_num(_prior_race_stat(df, ['TeamKey', 'Year'], 'Points', 'sum'), nan=0.0)
    df['TeamYearReliability'] = _prior_race_stat(df, ['TeamKey', 'Year'], '_Finished', 'mean')
    df['TeamYearBest'] = _prior_race_stat(df, ['TeamKey', 'Year'], 'Position', 'min')
    df['TeamRecentForm'] = _prior_race_stat(df, ['TeamKey'], 'Position', 'mean', window=3)
    df['TeamRaceAvgPosition'] = _prior_race_stat(df, ['TeamKey'], 'Position', 'mean')
    return df


# ==================== QUALIFYING VS RACE FEATURES ====================
def add_quali_race_features(df):
    df = df.sort_values(['DriverCode', RACE_KEY])
    df['AvgPositionsGained'] = _driver_shifted(df, 'PositionsGained', lambda x: x.expanding().mean())
    df['PositionsGainedStd'] = _driver_shifted(df, 'PositionsGained', lambda x: x.expanding().std())
    df['_RacePaceVsQuali'] = df['Position'] / (df['GridPosition'] + 1)
    df['AvgRacePaceVsQuali'] = _driver_shifted(df, '_RacePaceVsQuali', lambda x: x.expanding().mean())
    return df.drop(columns=['_RacePaceVsQuali'])


# ==================== CHAMPIONSHIP FEATURES ====================
def add_championship_features(df):
    df = df.sort_values(['DriverCode', RACE_KEY])
    # Points scored in the season before this race.
    df['ChampionshipPoints'] = df.groupby(['DriverCode', 'Year'])['Points'].transform(
        lambda x: x.cumsum().shift(1).fillna(0)
    )
    race_group = df.groupby(['Year', RACE_KEY])['ChampionshipPoints']
    df['ChampionshipPosition'] = race_group.rank(ascending=False, method='min')
    df['GapToLeader'] = (race_group.transform('max') - df['ChampionshipPoints']).clip(lower=0)
    df['FightingForTitle'] = (df['ChampionshipPosition'] <= 3).astype(int)
    return df


# ==================== DRIVER EXPERIENCE FEATURES ====================
def add_experience_features(df):
    df = df.sort_values(['DriverCode', RACE_KEY])
    df['CareerRaceCount'] = df.groupby('DriverCode').cumcount()
    df['RacesWithTeam'] = df.groupby(['DriverCode', 'TeamKey']).cumcount()
    df['CareerPodiums'] = df.groupby('DriverCode')['_Podium'].transform(lambda x: x.cumsum().shift(1).fillna(0))
    df['CareerWins'] = df.groupby('DriverCode')['_Win'].transform(lambda x: x.cumsum().shift(1).fillna(0))
    df['CareerPoints'] = df.groupby('DriverCode')['Points'].transform(lambda x: x.cumsum().shift(1).fillna(0))
    return df


# ==================== QUALIFYING FORM FEATURES ====================
def teammate_grid_position(df):
    """
    Grid position of the driver's teammate(s) in the same race, excluding the
    driver's own row. With more than one teammate the mean of the *other* cars
    is used; a team with a single entry yields NaN.
    """
    keys = ['TeamKey', RACE_KEY]
    team_sum = df.groupby(keys)['GridPosition'].transform('sum')
    team_cnt = df.groupby(keys)['GridPosition'].transform('count')
    others = team_cnt - 1
    return ((team_sum - df['GridPosition']) / others.where(others > 0)).astype(float)


def add_qualifying_form_features(df):
    df = df.sort_values(['DriverCode', RACE_KEY])
    for w in (3, 5):
        df[f'GridPosition_Rolling_{w}'] = _driver_shifted(
            df, 'GridPosition', lambda x, w=w: x.rolling(w, min_periods=1).mean())
    # Positive = driver started behind teammate. Previous race's gap is the feature.
    df['_TeamMateGridGap'] = df['GridPosition'] - teammate_grid_position(df)
    df['TeamMateGridGap'] = df.groupby('DriverCode')['_TeamMateGridGap'].shift(1)
    return df.drop(columns=['_TeamMateGridGap'])


# ==================== PIPELINE ====================
def prepare_raw_results(df, team_aliases=None):
    """Normalise raw results: Circuit/Date columns, DNF + grid encoding, team keys."""
    df = df.copy()
    if 'Circuit' not in df.columns and 'RaceName' in df.columns:
        df = df.rename(columns={'RaceName': 'Circuit'})
    if 'Date' not in df.columns:
        if not {'Year', 'Round'} <= set(df.columns):
            raise ValueError("Need a 'Date' column or both 'Year' and 'Round'")
        base = pd.to_datetime(df['Year'].astype(int).astype(str) + '-01-01')
        df['Date'] = base + pd.to_timedelta((df['Round'].astype(int) - 1) * 14, unit='D')
    df['Date'] = pd.to_datetime(df['Date'])
    if 'Round' not in df.columns:
        df['Round'] = df.groupby('Year')['Date'].rank(method='dense').astype(int)

    df = encode_dnf_positions(df, race_keys=('Year', 'Round'))
    df = encode_grid_positions(df, race_keys=('Year', 'Round'))
    df['Points'] = pd.to_numeric(df['Points'], errors='coerce').fillna(0.0)
    df['PositionsGained'] = df['GridPosition'] - df['Position']

    aliases = _team_alias_map() if team_aliases is None else team_aliases
    df['TeamKey'] = df['Team'].map(lambda t: aliases.get(t, t))
    return df


def build_features(df, team_aliases=None):
    """Main feature engineering pipeline. Returns one row per driver/race."""
    required = ['DriverCode', 'Team', 'Position', 'GridPosition', 'Points', 'Year']
    missing = [c for c in required if c not in df.columns]
    if missing or ('Circuit' not in df.columns and 'RaceName' not in df.columns):
        print(f"❌ Missing required columns: {missing or ['Circuit/RaceName']}")
        return None

    df = prepare_raw_results(df, team_aliases=team_aliases)
    df = df.sort_values([RACE_KEY, 'DriverCode']).reset_index(drop=True)

    df['_Finished'] = 1 - df['IsDNF']
    df['_Podium'] = (df['Position'] <= 3).astype(int)
    df['_Win'] = (df['Position'] == 1).astype(int)
    df['_PointsFinish'] = (df['Position'] <= 10).astype(int)

    for step in (add_rolling_features, add_track_features, add_momentum_features,
                 add_team_features, add_quali_race_features, add_championship_features,
                 add_experience_features, add_qualifying_form_features):
        df = step(df)

    df = df.drop(columns=[c for c in df.columns if c.startswith('_')])
    df = df.sort_values([RACE_KEY, 'DriverCode']).reset_index(drop=True)
    print(f"✓ Built {len(df)} rows × {len(feature_columns(df))} features (NaNs left for train-only imputation)")
    return df


def feature_columns(df):
    """Numeric model-input columns of a feature frame."""
    cols = [c for c in df.columns if c not in NON_FEATURE_COLUMNS]
    return df[cols].select_dtypes(include=[np.number]).columns.tolist()


def main():
    print(f"F1 RACE PREDICTOR - FEATURE ENGINEERING ({datetime.now():%Y-%m-%d %H:%M})")
    if not Config.RAW_RESULTS_FILE.exists():
        print(f"❌ Input file not found: {Config.RAW_RESULTS_FILE}")
        return None
    df = pd.read_csv(Config.RAW_RESULTS_FILE)
    features = build_features(df)
    if features is None:
        return None
    Config.FEATURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    features.to_csv(Config.FEATURES_FILE, index=False)
    print(f"✓ Features saved to: {Config.FEATURES_FILE}")
    return features


if __name__ == "__main__":
    main()
