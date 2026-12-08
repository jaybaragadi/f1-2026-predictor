"""
Shared data-cleaning helpers.

DNF encoding rule (used by data collection *and* feature/target building):
  * A driver is a non-finisher (``IsDNF = 1``) when FastF1 marks them as not
    classified (non-numeric ``ClassifiedPosition`` such as R/D/E/W/F/N), when
    their ``Status`` is not a finishing status ("Finished", "Lapped",
    "+N Lap(s)"), or when their ``Position`` is missing/non-numeric.
  * Classified finishers are re-numbered 1..K within each race.
  * Every non-finisher in that race gets ``Position = K + 1``
    (last classified position + 1), so DNFs rank behind all finishers and tie
    with each other.

Grid rule: missing grid or ``GridPosition == 0`` (pit-lane start) becomes the
number of cars in that race (back of the grid).
"""

import re

import numpy as np
import pandas as pd

RACE_KEYS = ('Year', 'Round')
_FINISHED_STATUS_RE = re.compile(r'^\s*(finished|lapped|\+\s*\d+\s*laps?)\s*$', re.IGNORECASE)


def is_finished_status(status):
    """True for finishing statuses, False for retirements/DSQ/DNS, None if unknown."""
    if status is None or (isinstance(status, float) and np.isnan(status)):
        return None
    status = str(status).strip()
    if not status:
        return None
    return bool(_FINISHED_STATUS_RE.match(status))


def _race_keys(df, race_keys):
    keys = [k for k in race_keys if k in df.columns]
    if not keys:
        raise ValueError(f"DataFrame needs at least one of {race_keys} to group races")
    return keys


def encode_dnf_positions(df, race_keys=RACE_KEYS):
    """Return a copy with numeric ``Position`` and an explicit ``IsDNF`` flag (see module doc)."""
    out = df.copy()
    keys = _race_keys(out, race_keys)
    position = pd.to_numeric(out.get('Position'), errors='coerce')

    status_finished = out['Status'].map(is_finished_status) if 'Status' in out else pd.Series(None, index=out.index)
    dnf = position.isna() | (status_finished == False)  # noqa: E712 (None means unknown)

    if 'ClassifiedPosition' in out:
        cp = out['ClassifiedPosition']
        has_cp = cp.notna() & (cp.astype(str).str.strip() != '')
        cp_dnf = pd.to_numeric(cp, errors='coerce').isna()
        dnf = dnf.where(~has_cp, cp_dnf | position.isna())

    if 'IsDNF' in out:
        preset = pd.to_numeric(out['IsDNF'], errors='coerce')
        dnf = dnf.where(preset.isna(), preset.astype(float) == 1)

    dnf = dnf.astype(bool)
    out['IsDNF'] = dnf.astype(int)

    sort_pos = position.astype(float).fillna(np.inf)
    classified_rank = (
        sort_pos.where(~dnf, np.inf)
        .groupby([out[k] for k in keys])
        .rank(method='first')
    )
    n_classified = (~dnf).groupby([out[k] for k in keys]).transform('sum')
    out['Position'] = np.where(dnf, n_classified + 1, classified_rank).astype(int)
    return out


def encode_grid_positions(df, race_keys=RACE_KEYS):
    """Numeric ``GridPosition``; pit-lane starts (0) / missing become the field size."""
    out = df.copy()
    keys = _race_keys(out, race_keys)
    grid = pd.to_numeric(out.get('GridPosition'), errors='coerce')
    field_size = out.groupby(keys)[keys[0]].transform('size')
    out['GridPosition'] = grid.where(grid > 0, field_size).astype(float)
    return out
