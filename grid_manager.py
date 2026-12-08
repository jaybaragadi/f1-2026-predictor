"""
Default Grid Manager for the F1 Race Predictor.

Sources (best first):
1. Qualifying results for the race (FastF1)
2. Previous race finishing order (FastF1)
3. Championship standings computed from collected race results
4. Previous season's final standings / reference pedigree order

Usage:
    python grid_manager.py --race-number 2 --from-quali
    python grid_manager.py --race-number 2 --from-prev-race
    python grid_manager.py --from-championship
    python grid_manager.py --race-number 2 --auto
    python grid_manager.py --show
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config  # noqa: E402
import season_data  # noqa: E402

DEFAULT_GRID_FILE = Config.DATA_DIR / 'default_grid.json'


def _session(race_number, session_type, season):
    import fastf1

    cache_dir = Config.RAW_DATA_DIR / 'cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))
    session = fastf1.get_session(season, race_number, session_type)
    session.load(laps=False, telemetry=False, weather=False, messages=False)
    return session


def _positions_from_results(results):
    """{code: position}; missing positions go to the back in their listed order."""
    pos = pd.to_numeric(results['Position'], errors='coerce')
    order = results.assign(_pos=pos).sort_values('_pos', na_position='last', kind='stable')
    return {code: i for i, code in enumerate(order['Abbreviation'], 1)}


def fetch_qualifying_grid(race_number, season=None):
    season = season or Config.SEASON
    try:
        session = _session(race_number, 'Q', season)
        return {'source': 'qualifying', 'season': season, 'race_number': race_number,
                'race_name': session.event['EventName'], 'date': str(session.event['EventDate']),
                'positions': _positions_from_results(session.results)}
    except Exception as e:
        print(f"❌ Error fetching qualifying: {e}")
        return None


def fetch_previous_race_grid(race_number, season=None):
    season = season or Config.SEASON
    if race_number <= 1:
        print("⚠ No previous race available for round 1")
        return None
    try:
        session = _session(race_number - 1, 'R', season)
        return {'source': 'previous_race', 'season': season, 'race_number': race_number,
                'source_race': race_number - 1, 'race_name': session.event['EventName'],
                'positions': _positions_from_results(session.results)}
    except Exception as e:
        print(f"❌ Error fetching previous race: {e}")
        return None


def _standings(season):
    if not Config.RAW_RESULTS_FILE.exists():
        return pd.Series(dtype=float)
    raw = pd.read_csv(Config.RAW_RESULTS_FILE)
    return raw[raw['Year'] == season].groupby('DriverCode')['Points'].sum()


def _order_current_drivers(points, season):
    drivers = season_data.load_drivers(season)
    pts = drivers['DriverCode'].map(points).fillna(-1)
    order = drivers.assign(_pts=pts).sort_values(
        ['_pts', 'PreviousChampionships', 'DriverNumber'], ascending=[False, False, True])
    return {code: i for i, code in enumerate(order['DriverCode'], 1)}


def fetch_championship_grid(season=None):
    """Standings from locally collected race results (Ergast is shut down)."""
    season = season or Config.SEASON
    points = _standings(season)
    if points.empty:
        print(f"⚠ No collected {season} results for championship order")
        return None
    return {'source': 'championship', 'season': season,
            'positions': _order_current_drivers(points, season)}


def create_fallback_grid(season=None):
    """Previous season's final standings (current lineup), else reference order."""
    season = season or Config.SEASON
    points = _standings(season - 1)
    source = f'fallback_{season - 1}_standings' if not points.empty else 'fallback_reference'
    return {'source': source, 'season': season, 'positions': _order_current_drivers(points, season)}


def save_default_grid(grid, path=DEFAULT_GRID_FILE):
    path.parent.mkdir(parents=True, exist_ok=True)
    grid['updated_at'] = datetime.now().isoformat()
    path.write_text(json.dumps(grid, indent=2))
    print(f"✓ Default grid saved: {path} ({grid['source']}, {len(grid['positions'])} drivers)")


def load_default_grid(path=DEFAULT_GRID_FILE):
    if not path.exists():
        print("⚠ No default grid file found")
        return None
    grid = json.loads(path.read_text())
    print(f"Default grid: source={grid['source']} updated={grid.get('updated_at')} "
          f"drivers={len(grid['positions'])}")
    return grid


def auto_fetch_grid(race_number, season=None):
    return (fetch_qualifying_grid(race_number, season)
            or fetch_previous_race_grid(race_number, season)
            or fetch_championship_grid(season)
            or create_fallback_grid(season))


def main(argv=None):
    parser = argparse.ArgumentParser(description='Manage default grid positions')
    parser.add_argument('--season', type=int, default=Config.SEASON)
    parser.add_argument('--race-number', type=int)
    parser.add_argument('--from-quali', action='store_true')
    parser.add_argument('--from-prev-race', action='store_true')
    parser.add_argument('--from-championship', action='store_true')
    parser.add_argument('--auto', action='store_true')
    parser.add_argument('--show', action='store_true')
    args = parser.parse_args(argv)

    if args.show:
        load_default_grid()
        return 0
    if args.from_championship:
        grid = fetch_championship_grid(args.season) or create_fallback_grid(args.season)
    elif not args.race_number:
        print("❌ Please specify --race-number (or --from-championship / --show)")
        return 2
    elif args.from_quali:
        grid = fetch_qualifying_grid(args.race_number, args.season)
    elif args.from_prev_race:
        grid = fetch_previous_race_grid(args.race_number, args.season)
    elif args.auto:
        grid = auto_fetch_grid(args.race_number, args.season)
    else:
        print("❌ Please specify a grid source (--from-quali, --from-prev-race, --auto)")
        return 2
    if grid is None:
        print("❌ Failed to fetch grid")
        return 1
    save_default_grid(grid)
    return 0


if __name__ == "__main__":
    sys.exit(main())
