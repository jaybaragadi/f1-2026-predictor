"""
Step 2: Create / validate the season's driver, team and calendar reference data.

Reference data lives in data/reference/{season}_{drivers,teams,calendar}.csv
(see season_data.py for the schema). For a new season this runs the rollover
(FastF1 schedule + previous season's lineup as a template); edit the generated
CSVs for driver moves / new teams, then retrain.

    python data_collection/2_collect_driver_info.py [--season 2027]
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from config import Config, get_reference_path  # noqa: E402
import season_data  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--season', type=int, default=Config.SEASON)
    parser.add_argument('--offline', action='store_true', help='Do not query FastF1 for the schedule')
    args = parser.parse_args(argv)

    missing = [k for k in ('drivers', 'teams', 'calendar') if not get_reference_path(args.season, k).exists()]
    if missing:
        print(f"Creating {args.season} reference data (missing: {missing})")
        season_data.rollover(args.season, use_fastf1=not args.offline, force=True)

    drivers = season_data.load_drivers(args.season)
    teams = season_data.load_teams(args.season)
    calendar = season_data.load_calendar(args.season)
    unknown_teams = sorted(set(drivers['Team']) - set(teams['Team']))
    if unknown_teams:
        print(f"❌ Drivers reference teams missing from {args.season}_teams.csv: {unknown_teams}")
        return 1
    print(f"✓ {args.season}: {len(drivers)} drivers, {len(teams)} teams, {len(calendar)} races")
    print(f"  Defending champion: {season_data.defending_champion(args.season)}")
    rookies = drivers[drivers['RookieYear'] == args.season]['DriverCode'].tolist()
    print(f"  Rookies: {rookies or 'none'} (use training-median features until they race)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
