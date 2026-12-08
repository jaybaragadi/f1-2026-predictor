import numpy as np
import pandas as pd

from feature_engineering.build_features import build_features, feature_columns, teammate_grid_position


def _race(team_grids):
    rows = []
    for team, grids in team_grids.items():
        for i, g in enumerate(grids):
            rows.append({'TeamKey': team, 'Date': pd.Timestamp('2025-01-01'), 'GridPosition': float(g),
                         'DriverCode': f'{team}{i}'})
    return pd.DataFrame(rows)


def test_teammate_grid_excludes_self_and_handles_three_car_teams():
    df = _race({'A': [1, 5], 'B': [2, 4, 9], 'C': [3]})
    tm = teammate_grid_position(df)
    assert tm.tolist()[:2] == [5.0, 1.0]
    assert tm.tolist()[2:5] == [6.5, 5.5, 3.0]
    assert np.isnan(tm.iloc[5])


def test_build_features_shapes_and_no_global_fill(raw_results):
    feats = build_features(raw_results, team_aliases={})
    assert len(feats) == len(raw_results)
    cols = feature_columns(feats)
    assert 'IsDNF' not in cols and 'Position' not in cols and 'Points' not in cols
    # Debut rows keep NaN (imputed later on the training split only).
    first = feats.sort_values('Date').groupby('DriverCode').head(1)
    assert first['Position_Rolling_3'].isna().all()
    assert feats['IsDNF'].sum() == raw_results['Position'].isna().sum()


def test_teammate_gap_is_previous_race_value(raw_results):
    feats = build_features(raw_results, team_aliases={}).sort_values(['DriverCode', 'Date'])
    row = feats[feats['DriverCode'] == 'AAA'].iloc[1]
    prev = raw_results[(raw_results['Year'] == 2023) & (raw_results['Round'] == 1)].set_index('DriverCode')
    assert row['TeamMateGridGap'] == prev.loc['AAA', 'GridPosition'] - prev.loc['AAB', 'GridPosition']


def test_features_do_not_depend_on_same_race_outcomes(raw_results):
    """Changing every result of the last race must not change that race's features."""
    base = build_features(raw_results, team_aliases={})
    altered_raw = raw_results.copy()
    last = (altered_raw['Year'] == 2025) & (altered_raw['Round'] == 5)
    altered_raw.loc[last, 'Position'] = altered_raw.loc[last, 'Position'].iloc[::-1].to_numpy()
    altered_raw.loc[last, 'Points'] = 0
    altered = build_features(altered_raw, team_aliases={})
    mask = base['Date'] == base['Date'].max()
    cols = feature_columns(base)
    pd.testing.assert_frame_equal(base.loc[mask, cols].reset_index(drop=True),
                                  altered.loc[mask, cols].reset_index(drop=True))


def test_championship_position_rank(raw_results):
    feats = build_features(raw_results, team_aliases={})
    race = feats[feats['Date'] == feats['Date'].max()]
    expected = race['ChampionshipPoints'].rank(ascending=False, method='min')
    assert (race['ChampionshipPosition'] == expected).all()


def test_team_aliases_merge_renamed_teams(raw_results):
    renamed = raw_results.copy()
    renamed.loc[renamed['Year'] == 2023, 'Team'] = renamed.loc[renamed['Year'] == 2023, 'Team'].replace('Alpha', 'OldAlpha')
    feats = build_features(renamed, team_aliases={'OldAlpha': 'Alpha'})
    assert set(feats['TeamKey']) == {'Alpha', 'Beta', 'Gamma'}
