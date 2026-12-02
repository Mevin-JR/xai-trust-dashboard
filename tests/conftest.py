"""Every test uses its own temporary SQLite database, never the live study database.

A local .streamlit/secrets.toml with the real DATABASE_URL (for running the analysis) must not leak into the
tests: Streamlit copies top-level secrets into environment variables when it loads them, which would override
a DATABASE_URL set with monkeypatch. Patching storage.database_url itself closes that path.
"""
import pytest

from xai import storage


@pytest.fixture(autouse=True)
def isolated_database(tmp_path, monkeypatch):
    url = f"sqlite:///{tmp_path / 'test.db'}"
    monkeypatch.setenv("DATABASE_URL", url)
    monkeypatch.setattr(storage, "database_url", lambda: url)
    yield url
    assert storage.database_url().startswith("sqlite:///"), "a test reached a non-test database"
