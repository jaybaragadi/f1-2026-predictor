"""
Flask backend for the F1 Race Predictor.

Season-agnostic: drivers, teams and calendar come from the per-season reference
CSVs selected by ``Config.SEASON`` (``TARGET_SEASON`` env var). The model is
loaded at import time so it is ready under gunicorn (``gunicorn app.app:app``)
as well as with ``python app/app.py``.
"""

import json
import logging
import os
import sys
import threading
from datetime import datetime
from pathlib import Path

from flask import Flask, jsonify, render_template, request
from flask_cors import CORS

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import Config  # noqa: E402
import season_data  # noqa: E402
from model.predict import F1RacePredictor, GridValidationError  # noqa: E402

logging.basicConfig(level=os.getenv('LOG_LEVEL', 'INFO'),
                    format='%(asctime)s %(levelname)s [%(name)s] %(message)s')
logger = logging.getLogger('f1_predictor')

# -------------------- Flask App --------------------
app = Flask(__name__)
app.secret_key = Config.SECRET_KEY
CORS(app, origins=Config.CORS_ORIGINS)

predictor = None
model_loaded = False
model_metadata = {}
_init_lock = threading.Lock()

# -------------------- Initialisation --------------------
def _build_metadata(pred):
    saved = {}
    meta_file = pred.model_dir / "model_metadata.json"
    if meta_file.exists():
        try:
            saved = json.loads(meta_file.read_text())
        except (OSError, ValueError):
            logger.warning("Could not read %s", meta_file)
    champ = season_data.defending_champion(pred.season)
    return {
        "features": len(pred.feature_columns),
        "drivers": int(len(pred.drivers)),
        "teams": int(len(pred.teams)),
        "races": int(len(pred.calendar)),
        "season": pred.season,
        "history_seasons": Config.YEARS_TO_COLLECT,
        "defending_champion": f"{champ['name']} (#{champ['number']})" if champ else None,
        "track_aware": any('Track' in f or 'Circuit' in f for f in pred.feature_columns),
        "accuracy": saved.get("test_accuracy", "N/A"),
        "trained_at": saved.get("training_date"),
        "model_type": "5-Algorithm Ensemble",
    }


def init_predictor(force=False):
    """Load the model once per process (safe to call repeatedly)."""
    global predictor, model_loaded, model_metadata
    with _init_lock:
        if predictor is not None and not force:
            return model_loaded
        logger.info("Initialising F1 predictor for season %d", Config.SEASON)
        pred = F1RacePredictor()
        loaded = pred.load_model()
        predictor, model_loaded = pred, loaded
        model_metadata = _build_metadata(pred) if loaded else {}
        if loaded:
            logger.info("Model ready (accuracy %s within ±2 positions)", model_metadata['accuracy'])
        else:
            logger.error("Model failed to load — /api/predict will return 503")
        return loaded


def _season_drivers():
    return season_data.drivers_as_records(predictor.season if predictor else Config.SEASON)


def _season_races():
    return season_data.races_as_records(predictor.season if predictor else Config.SEASON)


def race_by_name(race_name):
    if not race_name:
        return None
    name_l = str(race_name).strip().lower()
    return next((r for r in _season_races() if r["name"].strip().lower() == name_l), None)


def _parse_grid(grid_positions, drivers):
    code_to_num = {d["code"]: d["number"] for d in drivers}
    n = len(drivers)
    grid_by_number = {}
    for code, pos in grid_positions.items():
        if code not in code_to_num:
            raise GridValidationError(f"Unknown driver code: {code}")
        if isinstance(pos, bool):
            raise GridValidationError(f"Invalid grid position for {code}: {pos!r}")
        try:
            grid_by_number[code_to_num[code]] = int(str(pos).strip())
        except (TypeError, ValueError):
            raise GridValidationError(f"Invalid grid position for {code}: {pos!r} (must be an integer)")
    if len(grid_by_number) != n:
        raise GridValidationError(f"Expected {n} drivers, got {len(grid_by_number)}")
    positions = list(grid_by_number.values())
    if len(set(positions)) != len(positions):
        raise GridValidationError("Duplicate grid positions")
    if not all(1 <= p <= n for p in positions):
        raise GridValidationError(f"Grid positions must be 1-{n}")
    return grid_by_number


# -------------------- Routes --------------------
@app.route("/")
def index():
    season = predictor.season if predictor else Config.SEASON
    years = Config.YEARS_TO_COLLECT
    return render_template("index.html", season=season,
                           history_range=f"{years[0]}-{years[-1]}" if years else "",
                           n_drivers=len(_season_drivers()))


@app.route("/api/model-info", methods=["GET"])
def get_model_info():
    return jsonify({"loaded": model_loaded, "metadata": model_metadata})


@app.route("/api/races", methods=["GET"])
def get_races():
    today = datetime.now().date()
    out = []
    for race in _season_races():
        race_date = datetime.strptime(race["date"], "%Y-%m-%d").date()
        status = "completed" if race_date < today else "today" if race_date == today else "upcoming"
        out.append({
            **race,
            "status": status,
            "formatted_date": race_date.strftime("%b %d, %Y"),
            "full_date": race_date.strftime("%B %d, %Y"),
            "has_sprint": race.get("format") == "Sprint",
            "is_sprint_race": race.get("format") == "Sprint",
        })
    return jsonify(out)


@app.route("/api/drivers", methods=["GET"])
def get_drivers():
    return jsonify(_season_drivers())


@app.route("/api/teams", methods=["GET"])
def get_teams():
    return jsonify(season_data.teams_as_records(predictor.season if predictor else Config.SEASON))


@app.route("/api/default-grid", methods=["GET"])
def get_default_grid():
    """Default grid keyed by driver code, ordered by championship pedigree."""
    ordered = sorted(_season_drivers(), key=lambda d: d.get("championships", 0), reverse=True)
    return jsonify({"status": "success",
                    "grid_positions": {d["code"]: i for i, d in enumerate(ordered, 1)}})


@app.route("/api/predict", methods=["POST"])
def predict_race():
    if not model_loaded:
        return jsonify({"status": "error", "message": "Model not loaded"}), 503
    try:
        data = request.get_json(force=True, silent=True) or {}
        race_info = race_by_name(data.get("race"))
        if not race_info:
            return jsonify({"status": "error", "message": "Invalid race name"}), 400

        grid_positions = data.get("grid_positions") or {}
        if not isinstance(grid_positions, dict) or not grid_positions:
            return jsonify({"status": "error", "message": "grid_positions missing"}), 400

        grid_by_number = _parse_grid(grid_positions, _season_drivers())
        raw_preds = predictor.predict(grid_by_number, race_info)
        predictions = [{
            "position": p["position"],
            "predictedPosition": p["predicted_position"],
            "driverNumber": p["driver_number"],
            "driverCode": p["driver_code"],
            "driverName": p["driver_name"],
            "team": p["team"],
            "gridPosition": p["grid_position"],
            "positionsGained": p["position_change"],
        } for p in raw_preds]
        return jsonify({"status": "success", "race": race_info["name"], "race_info": race_info,
                        "season": predictor.season, "predictions": predictions})
    except GridValidationError as e:
        return jsonify({"status": "error", "message": str(e)}), 400
    except Exception as e:
        logger.exception("Prediction error")
        return jsonify({"status": "error", "message": str(e)}), 500


@app.route("/health", methods=["GET"])
def health_check():
    return jsonify({"status": "healthy", "model_loaded": model_loaded,
                    "season": Config.SEASON, "timestamp": datetime.now().isoformat()})


# Load at import so WSGI servers (gunicorn app.app:app) serve a ready model.
init_predictor()


if __name__ == "__main__":
    app.run(host=Config.HOST, port=Config.PORT, debug=False, use_reloader=False)
