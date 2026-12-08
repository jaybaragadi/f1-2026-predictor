"""
Auto-retrain the F1 Race Predictor after a race weekend.

Steps: collect the race result from FastF1 -> append to the raw results CSV
(DNFs encoded explicitly) -> rebuild leak-free features -> temporal training ->
diagnostics (learning curves + forward-chaining CV) -> save artifacts.

Usage:
    python auto_retrain.py --auto                 # latest completed race of Config.SEASON
    python auto_retrain.py --round 5 [--season 2027]
    python auto_retrain.py --all                  # every completed round not yet stored (cron)
    python auto_retrain.py --retrain-only         # rebuild features + retrain from local data

Exit code is non-zero on failure so schedulers/CI surface problems.
"""

import argparse
import json
import sys
import warnings
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.base import clone  # noqa: E402
from sklearn.metrics import mean_absolute_error, r2_score  # noqa: E402
from sklearn.model_selection import learning_curve  # noqa: E402

project_root = Path(__file__).resolve().parent
sys.path.insert(0, str(project_root))

from config import Config  # noqa: E402
import season_data  # noqa: E402
from feature_engineering.build_features import build_features  # noqa: E402
from model.ensemble import RaceTimeSeriesSplit  # noqa: E402
from model.train_model import run_training  # noqa: E402
from utils.data_utils import encode_dnf_positions, encode_grid_positions  # noqa: E402

warnings.filterwarnings('ignore', category=UserWarning)

RAW_COLUMNS = ['Year', 'RaceName', 'Round', 'DriverNumber', 'DriverCode', 'DriverName',
               'Team', 'GridPosition', 'Position', 'Points', 'Status', 'IsDNF']


class RaceDataUnavailable(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Data collection
# ---------------------------------------------------------------------------
def normalize_session_results(results, season, round_num, race_name, drivers_df=None, aliases=None):
    """
    Convert a FastF1 ``session.results`` frame into raw-results rows with
    explicit DNF/grid encoding (see utils.data_utils).
    """
    aliases = aliases or {}
    df = pd.DataFrame({
        'DriverCode': results['Abbreviation'].values,
        'Position': results['Position'].values,
        'ClassifiedPosition': results['ClassifiedPosition'].values if 'ClassifiedPosition' in results else None,
        'GridPosition': results['GridPosition'].values,
        'Points': results['Points'].values,
        'Status': results['Status'].values,
        'FastF1Team': results['TeamName'].values if 'TeamName' in results else None,
        'FastF1Name': results['FullName'].values if 'FullName' in results else None,
        'FastF1Number': results['DriverNumber'].values if 'DriverNumber' in results else None,
    })
    df['Year'], df['Round'], df['RaceName'] = season, round_num, race_name

    ref = drivers_df.set_index('DriverCode') if drivers_df is not None else pd.DataFrame()
    df['Team'] = df['DriverCode'].map(ref['Team']) if 'Team' in ref else None
    df['Team'] = df['Team'].fillna(df['FastF1Team'].map(lambda t: aliases.get(t, t)))
    df['DriverName'] = (df['DriverCode'].map(ref['DriverName']) if 'DriverName' in ref else None)
    df['DriverName'] = df['DriverName'].fillna(df['FastF1Name']).fillna(df['DriverCode'])
    num = df['DriverCode'].map(ref['DriverNumber']) if 'DriverNumber' in ref else None
    df['DriverNumber'] = pd.to_numeric(pd.Series(num, index=df.index).fillna(df['FastF1Number']),
                                       errors='coerce').astype('Int64')

    df = encode_dnf_positions(df)
    df = encode_grid_positions(df)
    df['Points'] = pd.to_numeric(df['Points'], errors='coerce').fillna(0.0)
    return df[RAW_COLUMNS].sort_values('Position').reset_index(drop=True)


def append_raw_results(new_rows, raw_csv=None, replace=False):
    """Append a race to the raw CSV. Returns True if the file changed."""
    raw_csv = Path(raw_csv or Config.RAW_RESULTS_FILE)
    season, round_num = int(new_rows['Year'].iloc[0]), int(new_rows['Round'].iloc[0])
    if raw_csv.exists():
        existing = pd.read_csv(raw_csv)
        present = (existing['Year'] == season) & (existing['Round'] == round_num)
        if present.any() and not replace:
            print(f"  {season} R{round_num} already in {raw_csv.name} — not appending")
            return False
        existing = existing[~present]
        combined = pd.concat([existing, new_rows], ignore_index=True)
    else:
        raw_csv.parent.mkdir(parents=True, exist_ok=True)
        combined = new_rows
    combined = combined.sort_values(['Year', 'Round', 'Position'], kind='stable')
    combined.to_csv(raw_csv, index=False)
    print(f"  Wrote {len(new_rows)} rows for {season} R{round_num} to {raw_csv.name}")
    return True


def collect_latest_race_data(season, round_num):
    """Fetch race results for season/round via FastF1."""
    import fastf1

    cache_dir = Config.RAW_DATA_DIR / 'cache'
    cache_dir.mkdir(parents=True, exist_ok=True)
    fastf1.Cache.enable_cache(str(cache_dir))

    try:
        session = fastf1.get_session(season, round_num, 'R')
    except ValueError as e:  # round not on FastF1's schedule
        raise RaceDataUnavailable(f"{season} round {round_num} not in FastF1 schedule: {e}")
    session.load(laps=False, telemetry=False, weather=False, messages=False)
    results = session.results
    if results is None or results.empty or results['Abbreviation'].isna().all():
        raise RaceDataUnavailable(f"No FastF1 results yet for {season} round {round_num}")
    if pd.to_numeric(results['Position'], errors='coerce').isna().all():
        raise RaceDataUnavailable(f"FastF1 results for {season} round {round_num} have no positions yet")

    # FastF1's event name is the circuit identity used throughout the historical data.
    race_name = session.event['EventName']
    return normalize_session_results(
        results, season, round_num, race_name,
        drivers_df=season_data.load_drivers(season), aliases=season_data.team_aliases(season),
    )


def build_features_for_season(season=None):
    """Rebuild and save the feature dataset from the raw results CSV."""
    if not Config.RAW_RESULTS_FILE.exists():
        raise FileNotFoundError(f"Raw data not found: {Config.RAW_RESULTS_FILE}")
    features_df = build_features(pd.read_csv(Config.RAW_RESULTS_FILE))
    if features_df is None:
        raise RuntimeError("Feature engineering failed")
    Config.FEATURES_FILE.parent.mkdir(parents=True, exist_ok=True)
    features_df.to_csv(Config.FEATURES_FILE, index=False)
    print(f"  Saved {len(features_df)} feature rows to {Config.FEATURES_FILE.name}")
    return features_df


def train_f1_model(features_df, return_model=False):
    """Train on features_df (temporal split) and save artifacts."""
    result = run_training(features_df)
    m = result['metrics']
    summary = {
        'train_mae': m['train']['mae'], 'test_mae': m['test']['mae'],
        'train_r2': m['train']['r2'], 'test_r2': m['test']['r2'],
        'train_accuracy_pm2': m['train_accuracy_2pos'],
        'test_accuracy_pm2': m['accuracy_2pos'],
        'num_features': len(result['feature_cols']),
    }
    if not return_model:
        return summary
    return {**result, **summary}


# ---------------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------------
class ModelDiagnostics:
    """Learning curves, forward-chaining CV and regression tracking."""

    def __init__(self, output_dir='diagnostics'):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        self.history = []

    def load_history(self):
        history_file = self.output_dir / 'training_history.json'
        if history_file.exists():
            self.history = json.loads(history_file.read_text())
        return self.history

    def save_history(self):
        (self.output_dir / 'training_history.json').write_text(json.dumps(self.history, indent=2))

    def analyze_learning_curves(self, model, X_train, y_train, groups=None, cv=5):
        print("\n📊 Analyzing learning curves (forward-chaining CV)...")
        splits = list(RaceTimeSeriesSplit(cv).split(X_train, y_train, groups))
        sizes, train_scores, val_scores = learning_curve(
            model, X_train, y_train, cv=splits, train_sizes=np.linspace(0.2, 1.0, 5),
            scoring='neg_mean_absolute_error', n_jobs=-1,
        )
        train_mean, val_mean = -train_scores.mean(axis=1), -val_scores.mean(axis=1)
        train_std, val_std = train_scores.std(axis=1), val_scores.std(axis=1)
        final_gap = val_mean[-1] - train_mean[-1]
        trend = float(np.mean(np.diff(val_mean[-3:]))) if len(val_mean) >= 3 else 0.0

        if final_gap > 1.5:
            status = "SEVERE_OVERFIT" if trend > 0 else "MILD_OVERFIT"
            rec = ("Reduce model complexity, add regularization, or get more data" if trend > 0
                   else "Consider slight regularization increase")
        elif final_gap > 0.8:
            status, rec = "ACCEPTABLE_FIT", "Model is performing well, continue monitoring"
        elif train_mean[-1] > 1.5:
            status, rec = "UNDERFITTING", "Increase model complexity or add more features"
        else:
            status, rec = "EXCELLENT_FIT", "Model is well-balanced"

        plt.figure(figsize=(10, 6))
        plt.plot(sizes, train_mean, 'o-', label='Training MAE')
        plt.plot(sizes, val_mean, 'o-', label='Validation MAE')
        plt.fill_between(sizes, train_mean - train_std, train_mean + train_std, alpha=0.1)
        plt.fill_between(sizes, val_mean - val_std, val_mean + val_std, alpha=0.1)
        plt.xlabel('Training examples')
        plt.ylabel('MAE (positions)')
        plt.title(f'Learning Curves - {status}')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plot_path = self.output_dir / f'learning_curves_{datetime.now():%Y%m%d_%H%M%S}.png'
        plt.savefig(plot_path, dpi=150, bbox_inches='tight')
        plt.close()

        print(f"   Status: {status} | gap {final_gap:.3f} | {rec}")
        return {'status': status, 'final_gap': float(final_gap), 'train_error': float(train_mean[-1]),
                'val_error': float(val_mean[-1]), 'convergence_trend': trend,
                'recommendation': rec, 'plot_path': str(plot_path)}

    def cross_validate_performance(self, model, X, y, groups=None, cv=5):
        print("\n🔄 Forward-chaining cross-validation...")
        mae, r2 = [], []
        for tr, te in RaceTimeSeriesSplit(cv).split(X, y, groups):
            fold = clone(model)
            fit_kwargs = {'model__groups': groups[tr]} if groups is not None else {}
            fold.fit(X.iloc[tr], y.iloc[tr], **fit_kwargs)
            pred = fold.predict(X.iloc[te])
            mae.append(mean_absolute_error(y.iloc[te], pred))
            r2.append(r2_score(y.iloc[te], pred))
        mae_std = float(np.std(mae))
        stability = ("EXCELLENT" if mae_std < 0.1 else "GOOD" if mae_std < 0.2
                     else "FAIR" if mae_std < 0.3 else "POOR")
        print(f"   CV MAE {np.mean(mae):.3f} ± {mae_std:.3f} | R² {np.mean(r2):.3f} ± {np.std(r2):.3f} | {stability}")
        return {'cv_mae_mean': float(np.mean(mae)), 'cv_mae_std': mae_std,
                'cv_r2_mean': float(np.mean(r2)), 'cv_r2_std': float(np.std(r2)), 'stability': stability}

    def detect_performance_regression(self, current):
        if not self.history:
            return {'regression': False, 'message': 'First training run'}
        prev = self.history[-1]['metrics']
        drop = prev['test_accuracy_pm2'] - current['test_accuracy_pm2']
        mae_increase = current['test_mae'] - prev['test_mae']
        if drop > 2.0:
            return {'regression': True, 'severity': 'CRITICAL' if drop > 5.0 else 'WARNING',
                    'message': f"Accuracy dropped by {drop:.1f}% (was {prev['test_accuracy_pm2']:.1f}%, "
                               f"now {current['test_accuracy_pm2']:.1f}%)"}
        if mae_increase > 0.2:
            return {'regression': True, 'severity': 'WARNING',
                    'message': f"MAE increased by {mae_increase:.3f}"}
        return {'regression': False,
                'message': f"Performance improved by {-drop:.1f}%" if drop < 0 else 'Performance stable'}

    def record_training_run(self, metrics, learning_analysis, cv_analysis):
        self.history.append({'timestamp': datetime.now().isoformat(), 'metrics': metrics,
                             'learning_analysis': learning_analysis, 'cv_analysis': cv_analysis})
        self.save_history()


class RaceResultsManager:
    """Stores per-round results for default grids."""

    def __init__(self, season=None, data_dir=None):
        self.season = int(season or Config.SEASON)
        self.data_dir = Path(data_dir or Config.DATA_DIR / f'{self.season}_season')
        self.data_dir.mkdir(exist_ok=True, parents=True)

    def save_race_result(self, round_num, results_df, session_type='R'):
        grid = {row['DriverCode']: int(row['Position']) for _, row in results_df.iterrows()
                if pd.notna(row.get('DriverCode')) and pd.notna(row.get('Position'))}
        path = self.data_dir / f'round_{round_num:02d}_{session_type}_results.json'
        path.write_text(json.dumps({'season': self.season, 'round': round_num, 'session_type': session_type,
                                    'timestamp': datetime.now().isoformat(), 'grid_positions': grid}, indent=2))
        print(f"✓ Saved {session_type} results for Round {round_num} to {path}")

    def _load(self, round_num, session_type):
        path = self.data_dir / f'round_{round_num:02d}_{session_type}_results.json'
        return json.loads(path.read_text())['grid_positions'] if path.exists() else None

    def get_default_grid(self, round_num, prefer_qualifying=True):
        if prefer_qualifying and (grid := self._load(round_num, 'Q')):
            return grid
        if round_num > 1 and (grid := self._load(round_num - 1, 'R')):
            return grid
        return self.get_championship_order()

    def get_championship_order(self):
        """Current standings from collected results; reference pedigree order otherwise."""
        drivers = season_data.load_drivers(self.season)
        points = pd.Series(0.0, index=drivers['DriverCode'])
        if Config.RAW_RESULTS_FILE.exists():
            raw = pd.read_csv(Config.RAW_RESULTS_FILE)
            season_pts = raw[raw['Year'] == self.season].groupby('DriverCode')['Points'].sum()
            points = points.add(season_pts, fill_value=0).reindex(drivers['DriverCode']).fillna(0)
        order = drivers.assign(Pts=points.values).sort_values(
            ['Pts', 'PreviousChampionships', 'DriverNumber'], ascending=[False, False, True])
        return {code: i for i, code in enumerate(order['DriverCode'], 1)}


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def retrain_from_local(diagnostics=None, run_diagnostics=True):
    features_df = build_features_for_season()
    result = train_f1_model(features_df, return_model=True)
    metrics = {k: result[k] for k in ('train_mae', 'test_mae', 'train_r2', 'test_r2',
                                       'train_accuracy_pm2', 'test_accuracy_pm2')}
    metrics.update({'features': result['num_features'],
                    'samples': len(result['X_train']) + len(result['X_test'])})
    if not run_diagnostics:
        return {'metrics': metrics}

    diagnostics = diagnostics or ModelDiagnostics()
    learning = diagnostics.analyze_learning_curves(result['model'], result['X_train'], result['y_train'],
                                                   result['groups_train'])
    cv = diagnostics.cross_validate_performance(result['model'], result['X_train'], result['y_train'],
                                                result['groups_train'])
    diagnostics.load_history()
    regression = diagnostics.detect_performance_regression(metrics)
    diagnostics.record_training_run(metrics, learning, cv)
    print(f"\n✓ ±2 accuracy: train {metrics['train_accuracy_pm2']:.1f}% | test {metrics['test_accuracy_pm2']:.1f}%")
    print(f"✓ Test MAE {metrics['test_mae']:.3f} | Test R² {metrics['test_r2']:.3f} | {regression['message']}")
    return {'metrics': metrics, 'learning_analysis': learning, 'cv_analysis': cv,
            'regression_check': regression}


def retrain_after_race(round_num, season=None, diagnostics=None, results_manager=None,
                       force=False, run_diagnostics=True):
    season = int(season or Config.SEASON)
    print(f"\n{'=' * 70}\n  RETRAINING AFTER {season} ROUND {round_num}\n{'=' * 70}")
    results_manager = results_manager or RaceResultsManager(season)

    race_data = collect_latest_race_data(season, round_num)
    changed = append_raw_results(race_data, replace=force)
    results_manager.save_race_result(round_num, race_data, 'R')
    if not changed and not force:
        print("  No new race data — skipping retrain (use --force to retrain anyway)")
        return None
    return retrain_from_local(diagnostics, run_diagnostics)


def stored_rounds(season):
    if not Config.RAW_RESULTS_FILE.exists():
        return set()
    raw = pd.read_csv(Config.RAW_RESULTS_FILE, usecols=['Year', 'Round'])
    return set(raw.loc[raw['Year'] == season, 'Round'].astype(int))


def completed_rounds(season, today=None):
    today = today or datetime.now().date()
    return [r for r in season_data.races_as_records(season)
            if datetime.strptime(r['date'], '%Y-%m-%d').date() < today]


def main(argv=None):
    parser = argparse.ArgumentParser(description='Auto-retrain the F1 predictor')
    parser.add_argument('--season', type=int, default=Config.SEASON)
    parser.add_argument('--round', type=int, help='Round to collect and retrain after')
    parser.add_argument('--all', action='store_true', help='Collect every completed round, then retrain')
    parser.add_argument('--auto', action='store_true', help='Latest completed round (for cron)')
    parser.add_argument('--retrain-only', action='store_true', help='Rebuild features + retrain from local data')
    parser.add_argument('--force', action='store_true', help='Re-collect/retrain even if data exists')
    parser.add_argument('--no-diagnostics', action='store_true', help='Skip learning curves / CV report')
    args = parser.parse_args(argv)
    diag = not args.no_diagnostics

    try:
        if args.retrain_only:
            retrain_from_local(run_diagnostics=diag)
        elif args.auto:
            done = completed_rounds(args.season)
            if not done:
                print(f"No {args.season} races completed yet — nothing to do.")
                return 0
            latest = done[-1]
            print(f"Latest completed race: Round {latest['round']} — {latest['name']} ({latest['date']})")
            try:
                retrain_after_race(latest['round'], args.season, force=args.force, run_diagnostics=diag)
            except RaceDataUnavailable as e:
                print(f"⏳ {e} — try again later.")
                return 0
        elif args.all:
            done = completed_rounds(args.season)
            stored = stored_rounds(args.season)
            changed = False
            for race in done:
                if race['round'] in stored and not args.force:
                    continue
                try:
                    changed |= append_raw_results(collect_latest_race_data(args.season, race['round']),
                                                  replace=args.force)
                except RaceDataUnavailable as e:
                    print(f"⏳ {e}")
            if changed or args.force:
                retrain_from_local(run_diagnostics=diag)
            else:
                print(f"No new {args.season} race data — model unchanged.")
        elif args.round:
            n_rounds = len(season_data.load_calendar(args.season))
            if not 1 <= args.round <= n_rounds:
                print(f"Error: round must be between 1 and {n_rounds}")
                return 2
            retrain_after_race(args.round, args.season, force=args.force, run_diagnostics=diag)
        else:
            parser.print_help()
            return 2
    except Exception as e:  # surface failures to cron/CI
        print(f"❌ Auto-retrain failed: {e}")
        import traceback
        traceback.print_exc()
        return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
