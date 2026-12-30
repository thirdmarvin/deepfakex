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
    assert "Use Camera" in html
    assert "Technical Dossier (JSON)" in html
    assert "Export Forensic Report (JSON)" in html
    assert "Print Scorecard" in html
    assert "deepfakex_forensic_report.v1" in html
    assert "CALIBRATION_PRELIMINARY_PRE_PHASE4" in html
    assert "SERVER_VERIFIED" in html
    assert "CLIENT_PREVIEW_UNVERIFIED" in html
    assert "INCONCLUSIVE_QUALITY_FLOOR" in html
    assert "crypto.subtle.digest" in html
    assert "clip_windows" in html
    assert "weights_loaded_keys" in html
    assert "weights_total_keys" in html
    assert "operating_cutoff" in html
    assert "C2PA AI-GENERATOR PROVENANCE" in html
    assert "MODALITY CONFLICT" in html
    assert "modality_conflict" in html
    # Zero external CDN scripts or telemetry
    assert "https://" not in html
    assert "http://" not in html
