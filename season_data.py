"""
Per-season reference data: loaders + season rollover CLI.

Reference files (one set per season, all CSV, all in data/reference):
  {season}_drivers.csv   DriverNumber,DriverCode,DriverName,Team,PreviousChampionships,RookieYear,IsDefendingChampion
  {season}_teams.csv     Team,FullName,PowerUnit,HistoricalNames,ChampionshipsWon,YearsInF1,TeamTier,Notes
  {season}_calendar.csv  Round,RaceName,Location,Date,Format,CircuitKey

``HistoricalNames`` is a ';'-separated list of names the team raced under in the
training data (e.g. Audi -> "Kick Sauber;Alfa Romeo"). ``CircuitKey`` is the
circuit name used in historical results (blank for a brand-new venue).

Rollover usage:
    python season_data.py rollover --season 2027            # schedule from FastF1, lineup from 2026 template
    python season_data.py rollover --season 2027 --offline  # copy/shift previous season's calendar
    python season_data.py show --season 2027
"""

import argparse
import logging
import sys
from datetime import date
from functools import lru_cache

import pandas as pd

from config import Config, available_seasons, get_reference_path

logger = logging.getLogger(__name__)

DRIVER_COLUMNS = ['DriverNumber', 'DriverCode', 'DriverName', 'Team',
                  'PreviousChampionships', 'RookieYear', 'IsDefendingChampion']
TEAM_COLUMNS = ['Team', 'FullName', 'PowerUnit', 'HistoricalNames',
                'ChampionshipsWon', 'YearsInF1', 'TeamTier', 'Notes']
CALENDAR_COLUMNS = ['Round', 'RaceName', 'Location', 'Date', 'Format', 'CircuitKey']


def _season(season):
    return int(season if season is not None else Config.SEASON)


def _read(season, kind, columns):
    path = get_reference_path(season, kind)
    if not path.exists():
        raise FileNotFoundError(
            f"Missing reference file {path}. Create it with "
            f"`python season_data.py rollover --season {season}`."
        )
    df = pd.read_csv(path, keep_default_na=False, na_values=[''])
    for col in columns:
        if col not in df.columns:
            df[col] = pd.NA
    return df


# -------------------- Loaders --------------------
@lru_cache(maxsize=None)
def _load_drivers_cached(season):
    df = _read(season, 'drivers', DRIVER_COLUMNS)
    df['DriverNumber'] = df['DriverNumber'].astype(int)
    df['PreviousChampionships'] = pd.to_numeric(df['PreviousChampionships'], errors='coerce').fillna(0).astype(int)
    df['IsDefendingChampion'] = pd.to_numeric(df['IsDefendingChampion'], errors='coerce').fillna(0).astype(int)
    df['RookieYear'] = pd.to_numeric(df['RookieYear'], errors='coerce').astype('Int64')
    if df['DriverNumber'].duplicated().any() or df['DriverCode'].duplicated().any():
        raise ValueError(f"Duplicate driver numbers/codes in {get_reference_path(season, 'drivers')}")
    return df


@lru_cache(maxsize=None)
def _load_teams_cached(season):
    df = _read(season, 'teams', TEAM_COLUMNS)
    df['FullName'] = df['FullName'].fillna(df['Team'])
    df['HistoricalNames'] = df['HistoricalNames'].fillna('')
    return df


@lru_cache(maxsize=None)
def _load_calendar_cached(season):
    df = _read(season, 'calendar', CALENDAR_COLUMNS)
    df['Round'] = df['Round'].astype(int)
    df['Format'] = df['Format'].fillna('Conventional')
    df['CircuitKey'] = df['CircuitKey'].fillna('')
    return df.sort_values('Round').reset_index(drop=True)


def load_drivers(season=None):
    return _load_drivers_cached(_season(season)).copy()


def load_teams(season=None):
    return _load_teams_cached(_season(season)).copy()


def load_calendar(season=None):
    return _load_calendar_cached(_season(season)).copy()


def clear_cache():
    _load_drivers_cached.cache_clear()
    _load_teams_cached.cache_clear()
    _load_calendar_cached.cache_clear()


# -------------------- API-shaped records --------------------
def drivers_as_records(season=None):
    out = []
    for _, d in load_drivers(season).iterrows():
        rec = {
            'number': int(d['DriverNumber']),
            'code': d['DriverCode'],
            'name': d['DriverName'],
            'team': d['Team'],
            'championships': int(d['PreviousChampionships']),
            'is_defending_champion': bool(d['IsDefendingChampion']),
        }
        if pd.notna(d['RookieYear']):
            rec['rookie_year'] = int(d['RookieYear'])
        out.append(rec)
    return out


def teams_as_records(season=None):
    return [
        {'name': t['Team'], 'full_name': t['FullName'],
         'power_unit': None if pd.isna(t['PowerUnit']) else t['PowerUnit']}
        for _, t in load_teams(season).iterrows()
    ]


def races_as_records(season=None):
    out = []
    for _, r in load_calendar(season).iterrows():
        rec = {
            'round': int(r['Round']),
            'name': r['RaceName'],
            'location': '' if pd.isna(r['Location']) else r['Location'],
            'date': str(r['Date']),
            'circuit_key': r['CircuitKey'],
        }
        if str(r['Format']).lower() == 'sprint':
            rec['format'] = 'Sprint'
        out.append(rec)
    return out


def driver_numbers(season=None):
    """{driver_number: driver_code} for the season."""
    df = load_drivers(season)
    return dict(zip(df['DriverNumber'].astype(int), df['DriverCode']))


def team_aliases(season=None):
    """{historical_or_current_team_name: current_team_name}."""
    aliases = {}
    for _, t in load_teams(season).iterrows():
        aliases[t['Team']] = t['Team']
        for name in str(t['HistoricalNames']).split(';'):
            if name.strip():
                aliases[name.strip()] = t['Team']
    return aliases


def defending_champion(season=None):
    """Driver record flagged IsDefendingChampion, or None."""
    df = load_drivers(season)
    champ = df[df['IsDefendingChampion'] == 1]
    if champ.empty:
        return None
    row = champ.iloc[0]
    return {'code': row['DriverCode'], 'name': row['DriverName'], 'number': int(row['DriverNumber'])}


# -------------------- Rollover --------------------
def _norm(text):
    import unicodedata
    text = unicodedata.normalize('NFKD', str(text or '')).encode('ascii', 'ignore').decode()
    return text.strip().lower()


def _calendar_from_fastf1(season, known_circuits, template_calendar=None):
    """
    Calendar from the FastF1 event schedule. ``CircuitKey`` is carried over
    from the template calendar by *location* (event names change, e.g. the
    2026 "Spanish Grand Prix" moved to Madrid); name matching against the
    historical results is only used for locations the template lacks.
    """
    import fastf1  # imported lazily: only needed for rollover

    key_by_location = {}
    if template_calendar is not None:
        key_by_location = {_norm(r['Location']): r['CircuitKey'] for _, r in template_calendar.iterrows()
                           if _norm(r['Location'])}
    schedule = fastf1.get_event_schedule(season, include_testing=False)
    rows = []
    for _, ev in schedule.iterrows():
        name, location = ev['EventName'], ev.get('Location', '')
        if _norm(location) in key_by_location:
            key = key_by_location[_norm(location)]
        else:
            key = name if name in known_circuits else ''
            logger.warning("Round %s %s (%s): new location, CircuitKey=%r — please verify",
                           ev['RoundNumber'], name, location, key)
        rows.append({
            'Round': int(ev['RoundNumber']),
            'RaceName': name,
            'Location': location,
            'Date': pd.Timestamp(ev['EventDate']).date().isoformat(),
            'Format': 'Sprint' if 'sprint' in str(ev.get('EventFormat', '')).lower() else 'Conventional',
            'CircuitKey': key,
        })
    return pd.DataFrame(rows, columns=CALENDAR_COLUMNS)


def _calendar_from_template(season, template_season):
    cal = load_calendar(template_season)
    shift = season - template_season
    cal['Date'] = [
        (pd.Timestamp(d) + pd.DateOffset(years=shift)).date().isoformat() for d in cal['Date']
    ]
    return cal[CALENDAR_COLUMNS]


def _completed_season_champion(season):
    """Driver code with most points in a fully collected season, else None."""
    raw = Config.RAW_RESULTS_FILE
    if not raw.exists():
        return None
    df = pd.read_csv(raw)
    df = df[df['Year'] == season]
    if df.empty:
        return None
    try:
        expected_rounds = len(load_calendar(season))
    except FileNotFoundError:
        return None
    if df['Round'].nunique() < expected_rounds:
        return None
    return df.groupby('DriverCode')['Points'].sum().idxmax()


def rollover(season, template_season=None, use_fastf1=True, force=False):
    """
    Create {season}_drivers/teams/calendar.csv.

    * Calendar: FastF1 event schedule (falls back to the template season's
      calendar shifted by N years).
    * Drivers/teams: copied from the template season (lineups are not published
      in a machine-readable form ahead of a season). The defending champion is
      updated automatically when the template season is fully collected.
    Review the generated CSVs for driver moves/new teams before training.
    """
    season = int(season)
    if template_season is None:
        prior = [s for s in available_seasons() if s < season]
        if not prior:
            raise RuntimeError("No earlier season reference data to use as a template")
        template_season = prior[-1]

    targets = {kind: get_reference_path(season, kind) for kind in ('drivers', 'teams', 'calendar')}
    existing = [p for p in targets.values() if p.exists()]
    if existing and not force:
        raise FileExistsError(f"Reference files already exist: {existing}. Use --force to overwrite.")

    known_circuits = set()
    if Config.RAW_RESULTS_FILE.exists():
        known_circuits = set(pd.read_csv(Config.RAW_RESULTS_FILE, usecols=['RaceName'])['RaceName'])

    calendar = None
    if use_fastf1:
        try:
            calendar = _calendar_from_fastf1(season, known_circuits, load_calendar(template_season))
            if calendar.empty:
                calendar = None
        except Exception as exc:  # network/schedule not yet published
            logger.warning("FastF1 schedule unavailable for %s (%s); using template calendar", season, exc)
    if calendar is None:
        calendar = _calendar_from_template(season, template_season)

    drivers = load_drivers(template_season)[DRIVER_COLUMNS]
    champion = _completed_season_champion(template_season)
    if champion:
        drivers['IsDefendingChampion'] = (drivers['DriverCode'] == champion).astype(int)
        drivers.loc[drivers['DriverCode'] == champion, 'PreviousChampionships'] += 1
    else:
        logger.warning("Could not determine %s champion from collected results; "
                       "IsDefendingChampion copied from template", template_season)

    teams = load_teams(template_season)[TEAM_COLUMNS]
    teams['YearsInF1'] = pd.to_numeric(teams['YearsInF1'], errors='coerce') + (season - template_season)

    targets['calendar'].parent.mkdir(parents=True, exist_ok=True)
    calendar.to_csv(targets['calendar'], index=False)
    drivers.to_csv(targets['drivers'], index=False)
    teams.to_csv(targets['teams'], index=False)
    clear_cache()
    return targets


def _show(season):
    print(f"Season {season}")
    print(f"  drivers : {len(load_drivers(season))}")
    print(f"  teams   : {len(load_teams(season))}")
    print(f"  races   : {len(load_calendar(season))}")
    print(f"  champion: {defending_champion(season)}")


def main(argv=None):
    logging.basicConfig(level=logging.INFO, format='%(levelname)s %(message)s')
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    roll = sub.add_parser('rollover', help='Create reference files for a new season')
    roll.add_argument('--season', type=int, default=date.today().year + 1)
    roll.add_argument('--template-season', type=int, default=None)
    roll.add_argument('--offline', action='store_true', help='Do not call FastF1 for the schedule')
    roll.add_argument('--force', action='store_true', help='Overwrite existing files')

    show = sub.add_parser('show', help='Summarise a season\'s reference data')
    show.add_argument('--season', type=int, default=None)

    args = parser.parse_args(argv)
    if args.command == 'rollover':
        paths = rollover(args.season, args.template_season, use_fastf1=not args.offline, force=args.force)
        for kind, path in paths.items():
            print(f"✓ {kind:8s} -> {path}")
        print("Review the drivers/teams CSVs for lineup changes, then set TARGET_SEASON "
              "(or rely on auto-detection) and retrain.")
        _show(args.season)
    else:
        _show(args.season or Config.SEASON)
    return 0


if __name__ == '__main__':
    sys.exit(main())
