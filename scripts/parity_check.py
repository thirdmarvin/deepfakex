"""Compare Modal vs. Google Cloud Run GPU outputs on a clip (e.g. fake.mp4).

Compares:
- video_face (FTCN+TT fake_probability)
- audio_spectrogram (Wav2Vec2 + XLSR-SLS ensemble fake_probability)
- wav2vec2 (primary voice sub-score)
- xlsr (secondary XLSR-SLS sub-score)
- fused_fake_probability (raw linear fused score)
- verdict (label / band)
- escalation_reason
- c2pa_provenance (c2pa_present, status, claim_generator, signer, c2pa_ai_generator)

Usage:
    python scripts/parity_check.py \\
        --clip "samples/calibration/Heygen fake sample/fake.mp4" \\
        --modal-url https://thirdmarvin--deepfakex-web-fastapi-app.us-east.modal.run \\
        --cloudrun-url https://deepfakex-gpu-worker-xxxx.a.run.app \\
        --tol 0.01
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from deepfakex.calibration import calibrate_verdict  # noqa: E402
from deepfakex.detectors import analyze_compression_quality  # noqa: E402
from deepfakex.forensics import parse_ffprobe_metadata, run_ffprobe  # noqa: E402
from deepfakex.provenance import inspect_provenance  # noqa: E402
from deepfakex.schemas import DetectorSignal  # noqa: E402

DEFAULT_MODAL_URL = "https://thirdmarvin--deepfakex-web-fastapi-app.us-east.modal.run"


def _resolve_gcloud_id_token() -> str | None:
    try:
        proc = subprocess.run(
            ["gcloud", "auth", "print-identity-token", "--quiet"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:  # noqa: BLE001
        pass
    return None


def _post_clip(
    url: str,
    clip_path: Path,
    *,
    endpoint: str,
    bearer_token: str | None = None,
    timeout_sec: float = 240.0,
) -> dict[str, Any]:
    target = url.rstrip("/") + "/" + endpoint.lstrip("/")
    headers: dict[str, str] = {}
    if bearer_token:
        headers["Authorization"] = f"Bearer {bearer_token}"

    timeout = httpx.Timeout(connect=30.0, read=timeout_sec, write=60.0, pool=30.0)
    with clip_path.open("rb") as fh:
        files = {"file": (clip_path.name, fh, "application/octet-stream")}
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(target, files=files, headers=headers)
            resp.raise_for_status()
            return resp.json()


def _hydrate_raw_worker_response(payload: dict[str, Any], clip_path: Path) -> dict[str, Any]:
    """If a raw /infer worker response lacks verdict/provenance (e.g. Modal gpu_worker),
    compute provenance + calibrated verdict locally so parity comparison is apples-to-apples.
    """
    if "verdict" in payload and "provenance" in payload:
        return payload

    raw_ffprobe = run_ffprobe(clip_path)
    media = parse_ffprobe_metadata(raw_ffprobe, include_raw=False)
    provenance = inspect_provenance(clip_path, media)
    comp_sig = analyze_compression_quality(media)

    remote_sigs = [DetectorSignal.model_validate(s) for s in payload.get("signals", [])]
    all_signals = [comp_sig, *remote_sigs]
    verdict = calibrate_verdict(provenance, all_signals)

    hydrated = dict(payload)
    hydrated["provenance"] = provenance.model_dump()
    verdict_dict = verdict.model_dump()
    verdict_dict["fused_fake_probability"] = verdict.calibration.fused_fake_probability
    hydrated["verdict"] = verdict_dict
    hydrated["escalation_reason"] = verdict.calibration.escalation_reason
    hydrated["modality_conflict"] = verdict.calibration.modality_conflict
    return hydrated


def extract_parity_fields(payload: dict[str, Any]) -> dict[str, Any]:
    """Normalize Modal (/analyze or hydrated /infer) and Cloud Run (/infer) payloads."""
    signals = payload.get("signals") or []
    vf = next((s for s in signals if isinstance(s, dict) and s.get("name") == "video_face"), {})
    au = next((s for s in signals if isinstance(s, dict) and s.get("name") == "audio_spectrogram"), {})
    au_metrics = au.get("metrics") or {}

    verdict = payload.get("verdict") or {}
    cal = verdict.get("calibration") or {}
    fused = verdict.get("fused_fake_probability")
    if fused is None:
        fused = cal.get("fused_fake_probability")

    escalation_reason = payload.get("escalation_reason")
    if escalation_reason is None:
        escalation_reason = cal.get("escalation_reason")

    prov = payload.get("provenance") or {}
    c2pa_summary = {
        "c2pa_present": bool(prov.get("c2pa_present", False)),
        "status": prov.get("status"),
        "claim_generator": prov.get("claim_generator"),
        "signer": prov.get("signer"),
        "c2pa_ai_generator": prov.get("c2pa_ai_generator") or payload.get("c2pa_ai_generator"),
    }

    w2v = au_metrics.get("wav2vec2_score", au_metrics.get("primary_prob"))
    xlsr = au_metrics.get("xlsr_sls_score")

    return {
        "video_face": vf.get("fake_probability"),
        "audio_spectrogram": au.get("fake_probability"),
        "wav2vec2": w2v,
        "xlsr": xlsr,
        "fused_fake_probability": fused,
        "verdict_label": verdict.get("label"),
        "verdict_band": verdict.get("band"),
        "escalation_reason": escalation_reason,
        "c2pa_provenance": c2pa_summary,
    }


def compare_parity(
    modal_fields: dict[str, Any],
    cloudrun_fields: dict[str, Any],
    *,
    tol: float = 0.01,
) -> dict[str, Any]:
    """Compare extracted Modal vs. Cloud Run fields within numeric tolerance `tol`."""
    numeric_keys = [
        "video_face",
        "audio_spectrogram",
        "wav2vec2",
        "xlsr",
        "fused_fake_probability",
    ]
    exact_keys = [
        "verdict_label",
        "verdict_band",
        "escalation_reason",
        "c2pa_provenance",
    ]

    checks: list[dict[str, Any]] = []
    all_passed = True

    for key in numeric_keys:
        mv = modal_fields.get(key)
        cv = cloudrun_fields.get(key)
        if mv is None and cv is None:
            passed = True
            delta = 0.0
        elif isinstance(mv, (int, float)) and isinstance(cv, (int, float)):
            delta = round(abs(float(mv) - float(cv)), 6)
            passed = delta <= tol
        else:
            delta = None
            passed = False
        if not passed:
            all_passed = False
        checks.append(
            {
                "field": key,
                "modal": mv,
                "cloudrun": cv,
                "delta": delta,
                "passed": passed,
            }
        )

    for key in exact_keys:
        mv = modal_fields.get(key)
        cv = cloudrun_fields.get(key)
        passed = mv == cv
        if not passed:
            all_passed = False
        checks.append(
            {
                "field": key,
                "modal": mv,
                "cloudrun": cv,
                "delta": None,
                "passed": passed,
            }
        )

    return {
        "passed": all_passed,
        "tolerance": tol,
        "checks": checks,
    }


def _format_markdown_table(comparison: dict[str, Any]) -> str:
    lines = [
        "| Field | Modal | Cloud Run (L4) | Delta | Status |",
        "| :--- | :--- | :--- | ---: | :--- |",
    ]
    for row in comparison["checks"]:
        delta_s = f"{row['delta']:.6f}" if isinstance(row["delta"], (int, float)) else "—"
        status_s = "PASS" if row["passed"] else "FAIL"
        lines.append(
            f"| `{row['field']}` | `{row['modal']}` | `{row['cloudrun']}` | {delta_s} | **{status_s}** |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DeepfakeX Modal vs. Cloud Run GPU parity check")
    parser.add_argument(
        "--clip",
        type=Path,
        default=Path("samples/calibration/Heygen fake sample/fake.mp4"),
        help='Path to test clip (default: "samples/calibration/Heygen fake sample/fake.mp4")',
    )
    parser.add_argument("--modal-url", default=os.environ.get("DEEPFAKEX_MODAL_URL", DEFAULT_MODAL_URL))
    parser.add_argument(
        "--modal-endpoint",
        default="analyze",
        help="Endpoint on Modal URL ('analyze' for deepfakex-web, 'infer' for deepfakex-gpu-worker)",
    )
    parser.add_argument("--cloudrun-url", required=True, help="Cloud Run GPU service URL")
    parser.add_argument("--cloudrun-endpoint", default="infer", help="Endpoint on Cloud Run URL (default: infer)")
    parser.add_argument(
        "--cloudrun-token",
        default=os.environ.get("CLOUDRUN_ID_TOKEN", ""),
        help="Google Identity Token for private Cloud Run (falls back to gcloud auth print-identity-token)",
    )
    parser.add_argument("--tol", type=float, default=0.01, help="Max allowed absolute numeric delta (default: 0.01)")
    parser.add_argument("--timeout", type=float, default=240.0, help="HTTP read timeout in seconds")
    parser.add_argument("--out-json", type=Path, default=None, help="Optional path to save full parity report JSON")
    args = parser.parse_args(argv)

    if not args.clip.is_file():
        print(f"ERROR: clip not found: {args.clip}", file=sys.stderr)
        return 2

    cr_token = args.cloudrun_token.strip() or _resolve_gcloud_id_token()

    print(f"Posting {args.clip} to Modal ({args.modal_url}/{args.modal_endpoint}) ...")
    modal_raw = _post_clip(
        args.modal_url,
        args.clip,
        endpoint=args.modal_endpoint,
        timeout_sec=args.timeout,
    )
    modal_hydrated = _hydrate_raw_worker_response(modal_raw, args.clip)

    print(f"Posting {args.clip} to Cloud Run GPU ({args.cloudrun_url}/{args.cloudrun_endpoint}) ...")
    cloudrun_raw = _post_clip(
        args.cloudrun_url,
        args.clip,
        endpoint=args.cloudrun_endpoint,
        bearer_token=cr_token,
        timeout_sec=args.timeout,
    )
    cloudrun_hydrated = _hydrate_raw_worker_response(cloudrun_raw, args.clip)

    modal_fields = extract_parity_fields(modal_hydrated)
    cloudrun_fields = extract_parity_fields(cloudrun_hydrated)
    comparison = compare_parity(modal_fields, cloudrun_fields, tol=args.tol)

    print("\n### Modal vs. Cloud Run GPU (NVIDIA L4) Parity Report")
    print(_format_markdown_table(comparison))
    print(f"\nOverall Parity (tol={args.tol}): {'PASS' if comparison['passed'] else 'FAIL'}")

    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "clip": str(args.clip),
            "modal_url": args.modal_url,
            "cloudrun_url": args.cloudrun_url,
            "comparison": comparison,
            "modal_fields": modal_fields,
            "cloudrun_fields": cloudrun_fields,
        }
        args.out_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"Saved parity report JSON to: {args.out_json}")

    return 0 if comparison["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
