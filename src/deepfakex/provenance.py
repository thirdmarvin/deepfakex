"""Phase 2 C2PA Content Credentials and container metadata provenance checker."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from deepfakex.schemas import ContainerMetadata, ProvenanceSummary

try:
    import c2pa  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - optional dependency fallback
    c2pa = None  # type: ignore[assignment]

AI_GENERATOR_KEYWORDS = (
    "sora",
    "runway",
    "pika",
    "kling",
    "heygen",
    "elevenlabs",
    "synthesia",
    "d-id",
    "midjourney",
    "luma",
    "veo",
    "stable video",
    "deepfacelab",
    "faceswap",
    "roop",
    "wav2lip",
    "sadtalker",
)

REENCODER_HINTS = ("lavf", "handbrake", "ffmpeg", "x264", "libx264")
C2PA_RAW_MARKERS = (b"c2pa", b"jumb", b"c2cl", b"c2cs")


def detect_c2pa_ai_generator(
    claim_generator: str | None,
    signer: str | None = None,
) -> str | None:
    """Return matched AI generator keyword if C2PA claim_generator or signer names a known AI tool."""
    blob = " ".join(part for part in (claim_generator or "", signer or "") if part).lower()
    if not blob:
        return None
    for kw in AI_GENERATOR_KEYWORDS:
        if kw in blob:
            return kw
    return None


def is_c2pa_sdk_available() -> bool:
    return c2pa is not None


def _scan_raw_c2pa_markers(file_path: Path, max_bytes: int = 4 * 1024 * 1024) -> bool:
    """Fast heuristic check for JUMBF / C2PA box markers near the start or end of a file."""
    size = file_path.stat().st_size
    with file_path.open("rb") as handle:
        head = handle.read(min(size, max_bytes))
        if b"c2pa" in head and b"jumb" in head:
            return True
        if size > max_bytes:
            handle.seek(max(0, size - max_bytes))
            tail = handle.read(max_bytes)
            if b"c2pa" in tail and b"jumb" in tail:
                return True
    return False


def _read_c2pa_manifest(file_path: Path) -> tuple[dict[str, Any] | None, list[str]]:
    """Attempt to read a C2PA manifest store using c2pa-python."""
    if c2pa is None:
        return None, []

    errors: list[str] = []
    try:
        reader = c2pa.Reader(str(file_path))
        raw_json = reader.json()
        if not raw_json:
            return None, []
        return json.loads(raw_json), []
    except Exception as exc:  # noqa: BLE001 - c2pa raises custom C2paError types
        msg = str(exc)
        lower = msg.lower()
        # Normal "no manifest found" or unsupported container errors are not corruption errors.
        if (
            "manifestnotfound" in lower
            or "no jumbf data found" in lower
            or "not supported" in lower
            or "no claim" in lower
        ):
            return None, []
        errors.append(msg)
        return None, errors


def _collect_all_tags(media: ContainerMetadata) -> dict[str, str]:
    merged: dict[str, str] = {}
    for k, v in media.tags.items():
        merged[f"container.{k.lower()}"] = v
    for s in (*media.video_streams, *media.audio_streams, *media.other_streams):
        for k, v in s.tags.items():
            merged[f"stream{s.index}.{k.lower()}"] = v
    return merged


def inspect_provenance(file_path: Path, media: ContainerMetadata) -> ProvenanceSummary:
    """Inspect C2PA Content Credentials and ffprobe container/stream metadata."""
    sdk_available = is_c2pa_sdk_available()
    all_tags = _collect_all_tags(media)

    encoder_software = (
        media.tags.get("encoder")
        or media.tags.get("Encoder")
        or media.tags.get("software")
        or media.tags.get("handler_name")
    )
    if not encoder_software:
        for key, val in all_tags.items():
            if key.endswith(".encoder") or key.endswith(".software"):
                encoder_software = val
                break

    metadata_flags: list[str] = []
    ai_hints: list[str] = []

    searchable_blob = " ".join(f"{k}={v}" for k, v in all_tags.items()).lower()
    for kw in AI_GENERATOR_KEYWORDS:
        if kw in searchable_blob:
            ai_hints.append(kw)
    if ai_hints:
        metadata_flags.append("ai_generator_tag_detected")

    has_creation_time = any(k.endswith(".creation_time") for k in all_tags)
    has_device_tags = any(
        any(tok in k for tok in ("make", "model", "com.apple", "com.android", "location"))
        for k in all_tags
    )
    if not has_creation_time and not has_device_tags:
        metadata_flags.append("camera_and_timestamp_metadata_absent")

    if encoder_software and any(hint in encoder_software.lower() for hint in REENCODER_HINTS):
        metadata_flags.append("reencoded_by_transcoder")

    # 1. Try C2PA SDK manifest verification
    manifest_store, sdk_errors = _read_c2pa_manifest(file_path)
    if manifest_store is not None:
        active_id = manifest_store.get("active_manifest")
        manifests = manifest_store.get("manifests") or {}
        active = manifests.get(active_id) if active_id else None

        claim_generator = None
        signer = None
        assertions: list[str] = []
        if isinstance(active, dict):
            claim_generator = active.get("claim_generator") or active.get("claim_generator_info")
            if isinstance(claim_generator, list) and claim_generator:
                claim_generator = str(claim_generator[0].get("name", claim_generator[0]))
            sig_info = active.get("signature_info") or {}
            if isinstance(sig_info, dict):
                signer = sig_info.get("issuer") or sig_info.get("common_name")
            for assertion in active.get("assertions") or []:
                if isinstance(assertion, dict) and assertion.get("label"):
                    assertions.append(str(assertion["label"]))

        val_status = manifest_store.get("validation_status") or []
        val_errors: list[str] = []
        untrusted_only = False
        for item in val_status:
            if isinstance(item, dict):
                code = str(item.get("code") or "")
                explanation = str(item.get("explanation") or code)
                if code:
                    val_errors.append(f"{code}: {explanation}")
        if val_errors:
            untrusted_only = all(
                "untrusted" in err.lower() or "signingcredential" in err.lower()
                for err in val_errors
            )

        if not val_errors:
            status = "verified"
            notes = "Valid C2PA Content Credentials manifest verified."
        elif untrusted_only:
            status = "signed_untrusted"
            notes = (
                "C2PA manifest is structurally valid, but the signing certificate "
                "is not in the default trust list."
            )
        else:
            status = "invalid"
            notes = "C2PA manifest present but failed cryptographic or structural validation."

        c2pa_ai_gen = detect_c2pa_ai_generator(
            str(claim_generator) if claim_generator else None,
            str(signer) if signer else None,
        )
        if c2pa_ai_gen:
            metadata_flags.append("c2pa_ai_generator_detected")
            notes = (
                f"{notes} C2PA Content Credentials identify AI generator "
                f"'{claim_generator or c2pa_ai_gen}'"
                + (f" (signer: {signer})." if signer else ".")
            )

        return ProvenanceSummary(
            status=status,
            c2pa_present=True,
            c2pa_sdk_available=sdk_available,
            claim_generator=str(claim_generator) if claim_generator else None,
            signer=str(signer) if signer else None,
            assertions=assertions,
            validation_errors=val_errors,
            encoder_software=encoder_software,
            ai_generator_hints=ai_hints,
            c2pa_ai_generator=c2pa_ai_gen,
            metadata_flags=metadata_flags,
            notes=notes,
        )

    # 2. If SDK raised a parse/validation error, mark invalid
    if sdk_errors:
        return ProvenanceSummary(
            status="invalid",
            c2pa_present=True,
            c2pa_sdk_available=sdk_available,
            validation_errors=sdk_errors,
            encoder_software=encoder_software,
            ai_generator_hints=ai_hints,
            metadata_flags=metadata_flags,
            notes="C2PA manifest data was detected but could not be validated.",
        )

    # 3. Fallback raw marker scan if SDK not installed
    if not sdk_available and _scan_raw_c2pa_markers(file_path):
        metadata_flags.append("c2pa_raw_marker_detected_sdk_missing")
        return ProvenanceSummary(
            status="signed_untrusted",
            c2pa_present=True,
            c2pa_sdk_available=False,
            encoder_software=encoder_software,
            ai_generator_hints=ai_hints,
            metadata_flags=metadata_flags,
            notes=(
                "Raw C2PA/JUMBF box markers found, but c2pa-python is not installed "
                "to verify the signature."
            ),
        )

    # 4. No C2PA manifest found — distinguish stripped/re-encoded vs plain missing
    if (
        "camera_and_timestamp_metadata_absent" in metadata_flags
        and "reencoded_by_transcoder" in metadata_flags
    ):
        status = "stripped_or_reencoded"
        notes = (
            "No C2PA manifest found; container shows transcoder tags and absent "
            "camera/timestamp metadata (typical of social/messaging re-compression)."
        )
    else:
        status = "missing"
        notes = (
            "No C2PA Content Credentials manifest found. Absence of provenance "
            "does not imply manipulation on its own."
        )

    return ProvenanceSummary(
        status=status,
        c2pa_present=False,
        c2pa_sdk_available=sdk_available,
        encoder_software=encoder_software,
        ai_generator_hints=ai_hints,
        metadata_flags=metadata_flags,
        notes=notes,
    )
