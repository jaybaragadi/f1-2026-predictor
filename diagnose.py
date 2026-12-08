"""Quick health check of data, reference files and model artifacts for Config.SEASON."""

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import Config, available_seasons, get_reference_path  # noqa: E402

print(f"\n🔍 DIAGNOSTIC CHECK — target season {Config.SEASON} "
      f"(history {Config.YEARS_TO_COLLECT}, reference seasons {available_seasons()})\n")

for label, path, required in [
    ("Raw results", Config.RAW_RESULTS_FILE, ["Year", "Round", "RaceName", "DriverCode", "Team",
                                              "GridPosition", "Position", "Points", "Status"]),
    ("Features", Config.FEATURES_FILE, ["DriverCode", "Position", "Team", "Circuit", "Date"]),
]:
    if not path.exists():
        print(f"❌ {label} NOT FOUND: {path}")
        continue
    df = pd.read_csv(path)
    missing = [c for c in required if c not in df.columns]
    seasons = sorted(df["Year"].unique().tolist()) if "Year" in df.columns else []
    print(f"{'✓' if not missing else '❌'} {label}: {len(df)} rows, seasons {seasons}"
          + (f", missing columns {missing}" if missing else ""))

for kind in ("drivers", "teams", "calendar"):
    path = get_reference_path(Config.SEASON, kind)
    if path.exists():
        print(f"✓ {path.name}: {len(pd.read_csv(path))} rows")
    else:
        print(f"❌ {path.name} NOT FOUND — run: python season_data.py rollover --season {Config.SEASON}")

for name in ("f1_race_predictor_model.pkl", "feature_columns.pkl", "model_metadata.json"):
    path = Config.MODEL_DIR / name
    print(f"{'✓' if path.exists() else '❌'} model/{name}")
