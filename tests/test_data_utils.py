import numpy as np
import pandas as pd

from utils.data_utils import encode_dnf_positions, encode_grid_positions, is_finished_status


def test_finished_status_classification():
    assert is_finished_status('Finished')
    assert is_finished_status('+1 Lap') and is_finished_status('+3 Laps') and is_finished_status('Lapped')
    assert not is_finished_status('Retired') and not is_finished_status('Disqualified')
    assert is_finished_status(None) is None and is_finished_status(np.nan) is None


def test_dnfs_get_last_classified_plus_one():
    df = pd.DataFrame({
        'Year': 2025, 'Round': 1,
        'Position': [1, 2, np.nan, 4, 'R', 3],
        'Status': ['Finished', '+1 Lap', 'Retired', 'Engine', 'Accident', 'Finished'],
    })
    out = encode_dnf_positions(df)
    assert out['IsDNF'].tolist() == [0, 0, 1, 1, 1, 0]
    # Finishers renumbered 1..3; the 3 non-finishers all get 4.
    assert out['Position'].tolist() == [1, 2, 4, 4, 4, 3]
    assert out['Position'].dtype.kind == 'i'


def test_classified_position_overrides_status_and_races_are_independent():
    df = pd.DataFrame({
        'Year': [2025] * 3 + [2025] * 2, 'Round': [1, 1, 1, 2, 2],
        'Position': [1.0, 2.0, 3.0, 1.0, 2.0],
        'ClassifiedPosition': ['1', '2', 'D', '1', 'R'],
        'Status': ['Finished', 'Finished', 'Disqualified', 'Finished', 'Retired'],
    })
    out = encode_dnf_positions(df)
    assert out['IsDNF'].tolist() == [0, 0, 1, 0, 1]
    assert out['Position'].tolist() == [1, 2, 3, 1, 2]


def test_encoding_is_idempotent():
    df = pd.DataFrame({'Year': 2025, 'Round': 1, 'Position': [2, np.nan, 1], 'Status': ['Finished', 'DNF', 'Finished']})
    once = encode_dnf_positions(df)
    assert encode_dnf_positions(once).equals(once)


def test_grid_zero_or_missing_goes_to_back():
    df = pd.DataFrame({'Year': 2025, 'Round': 1, 'GridPosition': [1, 0, np.nan, 2]})
    assert encode_grid_positions(df)['GridPosition'].tolist() == [1, 4, 4, 2]
