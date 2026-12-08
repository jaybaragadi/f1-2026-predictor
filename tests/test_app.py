"""Flask app tests against the committed model artifacts (the deploy path)."""
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def test_import_loads_model_without_main():
    """gunicorn imports app.app:app — the model must load at import time."""
    code = "import app.app as m, sys; sys.exit(0 if m.model_loaded and m.predictor else 1)"
    proc = subprocess.run([sys.executable, '-c', code], cwd=ROOT, capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, proc.stderr[-2000:]


@pytest.mark.skipif(sys.platform == 'win32', reason='gunicorn is POSIX-only')
def test_gunicorn_serves_health():
    pytest.importorskip('gunicorn')
    with socket.socket() as s:
        s.bind(('127.0.0.1', 0))
        port = s.getsockname()[1]
    proc = subprocess.Popen([sys.executable, '-m', 'gunicorn', 'app.app:app', '--bind', f'127.0.0.1:{port}',
                             '--workers', '1', '--timeout', '120'], cwd=ROOT,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    try:
        deadline = time.time() + 120
        while time.time() < deadline:
            try:
                body = urllib.request.urlopen(f'http://127.0.0.1:{port}/health', timeout=2).read().decode()
                assert '"model_loaded":true' in body.replace(' ', '')
                return
            except OSError:
                time.sleep(1)
        pytest.fail('gunicorn did not start')
    finally:
        proc.terminate()
        proc.wait(timeout=30)


@pytest.fixture(scope='module')
def client():
    sys.path.insert(0, str(ROOT))
    from app import app as app_module
    assert app_module.model_loaded
    return app_module, app_module.app.test_client()


def _grid(app_module):
    return {d['code']: i for i, d in enumerate(app_module._season_drivers(), 1)}


def test_predict_returns_unique_positions(client):
    app_module, c = client
    race = app_module._season_races()[0]['name']
    resp = c.post('/api/predict', json={'race': race, 'grid_positions': _grid(app_module)})
    assert resp.status_code == 200, resp.json
    positions = [p['position'] for p in resp.json['predictions']]
    assert positions == list(range(1, len(app_module._season_drivers()) + 1))


@pytest.mark.parametrize('bad', ['abc', None, '', True, [1]])
def test_invalid_grid_position_is_400(client, bad):
    app_module, c = client
    grid = _grid(app_module)
    grid[next(iter(grid))] = bad
    resp = c.post('/api/predict', json={'race': app_module._season_races()[0]['name'], 'grid_positions': grid})
    assert resp.status_code == 400 and 'Invalid grid position' in resp.json['message']


def test_out_of_range_and_unknown_race_are_400(client):
    app_module, c = client
    grid = _grid(app_module)
    grid[next(iter(grid))] = len(grid) + 1
    race = app_module._season_races()[0]['name']
    assert c.post('/api/predict', json={'race': race, 'grid_positions': grid}).status_code == 400
    assert c.post('/api/predict', json={'race': 'Nowhere GP', 'grid_positions': _grid(app_module)}).status_code == 400


def test_metadata_comes_from_reference_data(client):
    import season_data
    from config import Config
    app_module, c = client
    meta = c.get('/api/model-info').json['metadata']
    assert meta['season'] == Config.SEASON
    assert meta['drivers'] == len(season_data.load_drivers()) and meta['teams'] == len(season_data.load_teams())
    assert meta['races'] == len(season_data.load_calendar())
    champ = season_data.defending_champion()
    assert meta['defending_champion'] == (f"{champ['name']} (#{champ['number']})" if champ else None)


def test_cors_restricted_to_configured_origins(client):
    _, c = client
    allowed = c.get('/health', headers={'Origin': 'http://localhost:5001'})
    assert allowed.headers.get('Access-Control-Allow-Origin') == 'http://localhost:5001'
    denied = c.get('/health', headers={'Origin': 'https://evil.example'})
    assert 'Access-Control-Allow-Origin' not in denied.headers


def test_index_renders_season(client):
    from config import Config
    _, c = client
    assert f'F1 {Config.SEASON} Race Predictor' in c.get('/').get_data(as_text=True)


def test_init_predictor_is_idempotent(client):
    app_module, _ = client
    before = app_module.predictor
    app_module.init_predictor()
    assert app_module.predictor is before
