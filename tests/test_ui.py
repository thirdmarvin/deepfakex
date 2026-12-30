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
    assert "CALIBRATION_LOCKED_PHASE4_SDFVD_055" in html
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
    assert "LINEAR FUSED" in html
    assert "roFused" in html
    assert "MATH TELEMETRY (SHADOW)" in html
    assert "shadow_signals" in html
    assert "math_forensics" in html
    # Video player auto-play on Check Media, unmuted default, fallback Unmute Audio, audio badge, and reset sync
    assert '<video id="previewVideo" playsinline webkit-playsinline controlslist="nodownload">' in html
    assert '<video id="previewVideo" playsinline muted' not in html
    assert "Unmute Audio" in html
    assert "audioTrackBadge" in html
    assert '"No audio"' in html
    assert "startExaminationPlayback" in html
    assert "resetExaminationState" in html
    assert '"timeupdate"' in html
    assert "@media (max-width: 480px)" in html
    assert "modality_conflict_strict_no_c2pa_fake" in html
    # Zero external CDN scripts or telemetry
    assert "https://" not in html
    assert "http://" not in html
