"""Tests for the standalone layperson-friendly web UI at GET /."""

from __future__ import annotations

from fastapi.testclient import TestClient

from deepfakex.app import app


def test_root_serves_standalone_html_ui() -> None:
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")

    html = resp.text
    assert "DeepfakeX" in html
    assert "Check Media" in html
    assert "Technical Dossier (JSON)" in html
    assert "Inconclusive band" in html
    assert "Compression &amp; False-Positive Notice" in html
    assert "themeToggle" in html
    # Zero external CDN scripts or telemetry
    assert "https://" not in html
    assert "http://" not in html
