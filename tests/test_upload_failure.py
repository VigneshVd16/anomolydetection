import io
import sys
from pathlib import Path
import pytest

# Ensure project root is on sys.path so we can import the backend package
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# Import app module from the backend folder (backend/app.py expects imports relative to that directory)
BACKEND_DIR = ROOT / 'backend'
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))
import app as server_module


def test_upload_invalid_video_removes_file_and_returns_400(tmp_path, monkeypatch):
    # Use a temporary upload dir
    monkeypatch.setattr(server_module, 'UPLOAD_DIR', Path(tmp_path))
    Path(tmp_path).mkdir(parents=True, exist_ok=True)

    # Make get_metadata raise an error to simulate an unprocessable video
    def raise_on_metadata(path):
        raise ValueError('Could not read video metadata')

    monkeypatch.setattr(server_module.video_processor, 'get_metadata', raise_on_metadata)

    client = server_module.app.test_client()

    data = {
        'video': (io.BytesIO(b'not a real video'), 'test.mp4')
    }

    res = client.post('/api/upload', data=data, content_type='multipart/form-data')
    assert res.status_code == 400
    json_data = res.get_json()
    assert json_data is not None
    assert 'error' in json_data
    assert json_data.get('processable') is False

    # Ensure the upload dir is empty (file removed)
    files = list(Path(tmp_path).iterdir())
    assert files == []
