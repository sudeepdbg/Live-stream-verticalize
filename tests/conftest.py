import os
import shutil
import tempfile

import pytest

# Must be set before the package is imported anywhere.
_TMP = tempfile.mkdtemp(prefix="vl-tests-")
os.environ["VL_DATA_DIR"] = _TMP
os.environ["VL_MAX_SESSIONS"] = "3"
os.environ.pop("VL_API_KEYS", None)

from vertical_live.config import settings  # noqa: E402

have_ffmpeg = bool(shutil.which("ffmpeg") and shutil.which("ffprobe"))
integration = pytest.mark.skipif(not have_ffmpeg, reason="ffmpeg/ffprobe not installed")


@pytest.fixture(autouse=True)
def _reset_settings(monkeypatch):
    monkeypatch.setattr(settings, "api_keys", ())
    monkeypatch.setattr(settings, "allow_private_sources", False)
    monkeypatch.setattr(settings, "allow_local_paths", False)
    monkeypatch.setattr(settings, "allowed_source_hosts", ())
    yield
