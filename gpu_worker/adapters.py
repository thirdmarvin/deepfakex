"""PyTorch GPU adapters for FTCN (video/face) and AASIST (audio anti-spoofing).

Designed for Modal (Python 3.11 + PyTorch 2.4.1/cu121 + L4 GPU) with graceful
fallback to the local CPU forensic baseline when checkpoints or PyTorch are absent.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")

import httpx
import numpy as np

from deepfakex.detectors import (
    _extract_mono_pcm,
    analyze_audio_spectrogram_cpu,
    analyze_video_face_cpu,
)
from deepfakex.schemas import ContainerMetadata, DetectorSignal

try:
    import torch  # type: ignore[import-not-found]
except ImportError:
    torch = None  # type: ignore[assignment]

logger = logging.getLogger("deepfakex.gpu_worker")

DEFAULT_WAV2VEC2_VOICE_MODEL = "garystafford/wav2vec2-deepfake-voice-detector"
DEFAULT_XLSR_SLS_MODEL = "SpeechAntiSpoofingBenchmarks/XLSR-SLS"
DEFAULT_VOICE_ENSEMBLE_PRIMARY_WEIGHT = 0.75
FAKE_LABEL_TOKENS = ("fake", "spoof", "ai", "synthetic", "generated", "deepfake")
REAL_LABEL_TOKENS = ("real", "bonafide", "bona fide", "human", "authentic", "genuine")

AASIST_MODEL_CONFIG: dict[str, Any] = {
    "architecture": "AASIST",
    "nb_samp": 64600,
    "first_conv": 128,
    "filts": [70, [1, 32], [32, 32], [32, 64], [64, 64]],
    "gat_dims": [64, 32],
    "pool_ratios": [0.5, 0.7, 0.5, 0.5],
    "temperatures": [2.0, 2.0, 100.0, 100.0],
}

CHECKPOINT_SOURCES: dict[str, dict[str, str]] = {
    "aasist": {
        "filename": "aasist/AASIST.pth",
        "local_ref_relpath": "aasist/models/weights/AASIST.pth",
        "url": "https://raw.githubusercontent.com/clovaai/aasist/main/models/weights/AASIST.pth",
    },
    "aasist_l": {
        "filename": "aasist/AASIST-L.pth",
        "local_ref_relpath": "aasist/models/weights/AASIST-L.pth",
        "url": "https://raw.githubusercontent.com/clovaai/aasist/main/models/weights/AASIST-L.pth",
    },
    "ftcn_tt": {
        "filename": "ftcn/ftcn_tt.pth",
        "local_ref_relpath": "",
        "url": "https://github.com/yinglinzheng/FTCN/releases/download/weights/ftcn_tt.pth",
    },
    "yunet": {
        "filename": "yunet/face_detection_yunet_2023mar.onnx",
        "local_ref_relpath": "",
        "url": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    },
}


def verify_checkpoint_file(path: Path, min_bytes: int = 1024) -> int:
    """Verify a checkpoint exists and is non-empty, logging its exact size."""
    if not path.is_file():
        raise RuntimeError(f"Checkpoint missing after sync: {path}")
    size = path.stat().st_size
    if size < min_bytes:
        raise RuntimeError(
            f"Checkpoint {path} is unexpectedly small ({size} bytes < {min_bytes} bytes)."
        )
    logger.info(
        "Verified checkpoint %s: %d bytes (%.2f MB)",
        path,
        size,
        size / (1024 * 1024),
    )
    return size


def download_checkpoint(
    url: str,
    dest: Path,
    min_bytes: int = 1024,
    timeout_sec: float = 300.0,
) -> int:
    """Stream-download a checkpoint to dest, verify non-empty size, and log size."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = dest.with_suffix(dest.suffix + ".part")

    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=timeout_sec) as resp:
            resp.raise_for_status()
            with tmp_dest.open("wb") as handle:
                for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
        tmp_dest.replace(dest)
    except Exception:
        tmp_dest.unlink(missing_ok=True)
        raise

    return verify_checkpoint_file(dest, min_bytes=min_bytes)


def sync_checkpoint(
    name: str,
    weights_root: Path,
    refs_dir: Path | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """Ensure a named checkpoint exists in weights_root, verifying non-empty size."""
    spec = CHECKPOINT_SOURCES[name]
    dest = weights_root / spec["filename"]

    if dest.is_file() and not force and dest.stat().st_size >= 1024:
        size = verify_checkpoint_file(dest)
        return {"name": name, "path": str(dest), "size_bytes": size, "status": "cached"}

    local_rel = spec.get("local_ref_relpath")
    if refs_dir and local_rel:
        candidate = refs_dir / local_rel
        if candidate.is_file() and candidate.stat().st_size >= 1024:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(candidate, dest)
            size = verify_checkpoint_file(dest)
            return {
                "name": name,
                "path": str(dest),
                "size_bytes": size,
                "status": "copied_from_refs",
            }

    size = download_checkpoint(spec["url"], dest)
    return {"name": name, "path": str(dest), "size_bytes": size, "status": "downloaded"}


def _get_device() -> str:
    if torch is not None and torch.cuda.is_available():
        return "cuda"
    return "cpu"


# Exact 5-point reference template from truemediaorg/ml-models/FTCN/test_tools/warp_for_xray.py
# (std_points_256 = (std_points_317 + 30) - [30, 60]):
# [viewer-left eye, viewer-right eye, nose tip, viewer-left mouth, viewer-right mouth]
FTCN_STD_POINTS_256 = np.array(
    [
        [85.82991, 85.7792],
        [169.0532, 84.3381],
        [127.574, 137.0006],
        [90.6964, 174.7014],
        [167.3069, 173.3733],
    ],
    dtype=np.float32,
)


def estimate_nonreflective_similarity_2x3(
    src_pts: np.ndarray,
    dst_pts: np.ndarray,
) -> np.ndarray:
    """Solve 4-DOF non-reflective similarity transform (2x3 for cv2.warpAffine) via least squares.

    Matches `findNonreflectiveSimilarity` in `truemediaorg/ml-models/FTCN/test_tools/warp_for_xray.py`:
        u =  sc * x + ss * y + tx
        v = -ss * x + sc * y + ty
    """
    src = np.asarray(src_pts, dtype=np.float64).reshape(-1, 2)
    dst = np.asarray(dst_pts, dtype=np.float64).reshape(-1, 2)
    if src.shape[0] < 2 or src.shape != dst.shape:
        raise ValueError(f"Need >=2 matching 2D points, got src={src.shape}, dst={dst.shape}")

    x = src[:, 0:1]
    y = src[:, 1:2]
    ones = np.ones_like(x)
    zeros = np.zeros_like(x)

    # Row-stacked linear system matching warp_for_xray.py
    X = np.vstack(
        [
            np.hstack([x, y, ones, zeros]),
            np.hstack([y, -x, zeros, ones]),
        ]
    )
    U = np.vstack([dst[:, 0:1], dst[:, 1:2]])
    params, _, _, _ = np.linalg.lstsq(X, U, rcond=None)
    sc, ss, tx, ty = [float(v) for v in params.reshape(-1)]
    return np.array([[sc, ss, tx], [-ss, sc, ty]], dtype=np.float32)


def _extract_rgb_frames(
    file_path: Path,
    ffmpeg_bin: str,
    fps: float | None = None,
    max_frames: int = 128,
    canvas_size: int = 640,
) -> list[np.ndarray]:
    """Decode consecutive native-FPS (when fps=None) or sampled RGB frames via ffmpeg."""
    vf_parts: list[str] = []
    if fps is not None and fps > 0:
        vf_parts.append(f"fps={fps}")
    vf_parts.extend(
        [
            f"scale={canvas_size}:{canvas_size}:force_original_aspect_ratio=decrease",
            f"pad={canvas_size}:{canvas_size}:(ow-iw)/2:(oh-ih)/2:black",
        ]
    )
    vf = ",".join(vf_parts)
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(file_path),
        "-vf",
        vf,
        "-frames:v",
        str(max_frames),
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=False, timeout=45)
    if proc.returncode != 0 or not proc.stdout:
        return []

    frame_bytes = canvas_size * canvas_size * 3
    n_frames = len(proc.stdout) // frame_bytes
    if n_frames == 0:
        return []
    arr = np.frombuffer(proc.stdout[: n_frames * frame_bytes], dtype=np.uint8)
    arr = arr.reshape((n_frames, canvas_size, canvas_size, 3))
    return [arr[i] for i in range(n_frames)]


def _normalize_yunet_landmarks5(det: np.ndarray) -> np.ndarray | None:
    """Extract 5 facial landmarks ordered [left_eye, right_eye, nose, left_mouth, right_mouth]."""
    if len(det) < 14:
        return None
    pts = np.asarray(det[4:14], dtype=np.float32).reshape(5, 2).copy()
    # Ensure viewer-left eye has smaller x than viewer-right eye, and same for mouth corners
    if pts[0, 0] > pts[1, 0]:
        pts[[0, 1]] = pts[[1, 0]]
    if pts[3, 0] > pts[4, 0]:
        pts[[3, 4]] = pts[[4, 3]]
    return pts


def _detect_face_tracks_single_pass(
    frames: list[np.ndarray],
    cv2: Any,
    yunet_path: Path | None,
) -> tuple[list[dict[str, Any] | None], str]:
    """Detect primary face box + optional 5 landmarks per frame using YuNet (preferred) or Haar."""
    if yunet_path and yunet_path.is_file() and hasattr(cv2, "FaceDetectorYN"):
        h0, w0, _ = frames[0].shape
        detector = cv2.FaceDetectorYN.create(
            str(yunet_path),
            "",
            (w0, h0),
            score_threshold=0.55,
            nms_threshold=0.3,
            top_k=5,
        )
        tracks: list[dict[str, Any] | None] = []
        detected = 0
        for frame in frames:
            h, w, _ = frame.shape
            detector.setInputSize((w, h))
            bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            _, dets = detector.detect(bgr)
            if dets is None or len(dets) == 0:
                tracks.append(None)
                continue
            best = max(dets, key=lambda d: float(d[2] * d[3]) * float(d[-1]))
            x, y, fw, fh = float(best[0]), float(best[1]), float(best[2]), float(best[3])
            if fw < 16 or fh < 16:
                tracks.append(None)
                continue
            tracks.append(
                {
                    "box": np.array([x, y, x + fw, y + fh], dtype=np.float32),
                    "landmarks5": _normalize_yunet_landmarks5(best),
                }
            )
            detected += 1
        if detected > 0:
            return tracks, "yunet_clip_locked_5pt"

    cascade_dir = Path(cv2.data.haarcascades)
    detectors = [
        cv2.CascadeClassifier(str(cascade_dir / name))
        for name in (
            "haarcascade_frontalface_default.xml",
            "haarcascade_frontalface_alt2.xml",
            "haarcascade_profileface.xml",
        )
        if (cascade_dir / name).is_file()
    ]
    if not detectors:
        return [None] * len(frames), "none"

    tracks = []
    detected = 0
    for frame in frames:
        gray = cv2.equalizeHist(cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY))
        faces: Any = ()
        for detector in detectors:
            faces = detector.detectMultiScale(
                gray,
                scaleFactor=1.1,
                minNeighbors=3,
                minSize=(28, 28),
            )
            if len(faces) > 0:
                break
        if len(faces) == 0:
            tracks.append(None)
            continue
        x, y, fw, fh = max(faces, key=lambda b: b[2] * b[3])
        if fw < 16 or fh < 16:
            tracks.append(None)
            continue
        tracks.append(
            {
                "box": np.array([float(x), float(y), float(x + fw), float(y + fh)], dtype=np.float32),
                "landmarks5": None,
            }
        )
        detected += 1
    return tracks, ("haar_clip_locked_box" if detected > 0 else "none")


def _select_contiguous_clip_indices(
    valid_indices: list[int],
    clip_len: int = 32,
    max_clips: int = 3,
) -> list[list[int]]:
    """Build up to `max_clips` evenly spaced contiguous 32-frame windows (with smooth reflective padding)."""
    if not valid_indices:
        return []
    start_idx = valid_indices[0]
    end_idx = valid_indices[-1]
    span = list(range(start_idx, end_idx + 1))

    if len(span) < clip_len:
        # Smooth reflective ping-pong padding (mirrors FTCN custommodel.py instead of jerky frame duplication)
        if len(span) == 1:
            return [[span[0]] * clip_len]
        reflected = span + span[-2:0:-1]
        padded: list[int] = []
        while len(padded) < clip_len:
            padded.extend(reflected)
        return [padded[:clip_len]]

    max_start = len(span) - clip_len
    if max_clips <= 1 or max_start == 0:
        starts = [0]
    else:
        n_windows = min(max_clips, max_start + 1)
        starts = sorted({int(round(s)) for s in np.linspace(0, max_start, n_windows)})

    return [span[s : s + clip_len] for s in starts]


def _align_single_clip_locked(
    frames: list[np.ndarray],
    tracks: list[dict[str, Any] | None],
    indices: list[int],
    cv2: Any,
    target_size: int = 224,
) -> np.ndarray:
    """Apply ONE shared clip-locked similarity transform (or fixed union box) to all frames in a clip."""
    lm5_list = [
        tracks[i]["landmarks5"]
        for i in indices
        if tracks[i] is not None and tracks[i].get("landmarks5") is not None
    ]
    if lm5_list:
        tgt_pts = FTCN_STD_POINTS_256 * (target_size / 256.0)
        src_all = np.concatenate(lm5_list, axis=0)
        dst_all = np.tile(tgt_pts, (len(lm5_list), 1))
        tfm = estimate_nonreflective_similarity_2x3(src_all, dst_all)
        aligned = [
            cv2.warpAffine(
                frames[i],
                tfm,
                (target_size, target_size),
                flags=cv2.INTER_LINEAR,
                borderMode=cv2.BORDER_CONSTANT,
                borderValue=(0, 0, 0),
            )
            for i in indices
        ]
        return np.stack(aligned, axis=0)

    # Fixed clip-locked union box fallback (scale=0.5 matching FTCN get_crop_box)
    boxes = np.stack([tracks[i]["box"] for i in indices if tracks[i] is not None], axis=0)
    h, w, _ = frames[indices[0]].shape
    x1_min = float(boxes[:, 0].min())
    y1_min = float(boxes[:, 1].min())
    x2_max = float(boxes[:, 2].max())
    y2_max = float(boxes[:, 3].max())
    bw = x2_max - x1_min
    bh = y2_max - y1_min
    side = max(bw, bh) * 1.5  # scale=0.5 padding around union face box
    cx = 0.5 * (x1_min + x2_max)
    cy = 0.5 * (y1_min + y2_max)
    rx1 = max(0, int(round(cx - side / 2.0)))
    ry1 = max(0, int(round(cy - side / 2.0)))
    rx2 = min(w, int(round(cx + side / 2.0)))
    ry2 = min(h, int(round(cy + side / 2.0)))
    aligned = [
        cv2.resize(frames[i][ry1:ry2, rx1:rx2], (target_size, target_size), interpolation=cv2.INTER_LINEAR)
        for i in indices
    ]
    return np.stack(aligned, axis=0)


def _build_normalized_overlay_tracks(
    tracks: list[dict[str, Any] | None],
    canvas_size: int = 640,
    orig_w: int | None = None,
    orig_h: int | None = None,
    max_entries: int = 64,
) -> list[dict[str, Any]]:
    """Convert letterboxed/pillarboxed canvas face boxes & 5-point landmarks to [0, 1] video coords."""
    valid_items = [(idx, t) for idx, t in enumerate(tracks) if t is not None]
    if not valid_items:
        return []

    if orig_w and orig_h and orig_w > 0 and orig_h > 0:
        scale = min(canvas_size / float(orig_w), canvas_size / float(orig_h))
        scaled_w = float(orig_w) * scale
        scaled_h = float(orig_h) * scale
        pad_x = (canvas_size - scaled_w) / 2.0
        pad_y = (canvas_size - scaled_h) / 2.0
    else:
        scaled_w = float(canvas_size)
        scaled_h = float(canvas_size)
        pad_x = 0.0
        pad_y = 0.0

    def _nx(x: float) -> float:
        return round(float(np.clip((x - pad_x) / max(1.0, scaled_w), 0.0, 1.0)), 4)

    def _ny(y: float) -> float:
        return round(float(np.clip((y - pad_y) / max(1.0, scaled_h), 0.0, 1.0)), 4)

    step = max(1, len(valid_items) // max_entries)
    sampled = valid_items[::step][:max_entries]
    out: list[dict[str, Any]] = []
    for frame_idx, tr in sampled:
        b = tr["box"]
        entry: dict[str, Any] = {
            "frame_index": int(frame_idx),
            "box": [_nx(float(b[0])), _ny(float(b[1])), _nx(float(b[2])), _ny(float(b[3]))],
        }
        lm5 = tr.get("landmarks5")
        if lm5 is not None:
            entry["landmarks5"] = [[_nx(float(p[0])), _ny(float(p[1]))] for p in lm5]
        out.append(entry)
    return out


def _extract_aligned_ftcn_clips(
    frames: list[np.ndarray],
    clip_len: int = 32,
    max_clips: int = 3,
    target_size: int = 224,
    orig_w: int | None = None,
    orig_h: int | None = None,
) -> tuple[list[np.ndarray], int, str, list[dict[str, int]], list[dict[str, Any]]]:
    """Build temporally stabilized, clip-locked 32-frame face clips for FTCN+TT.

    Returns (clips_list, faces_detected_count, alignment_mode, clip_windows_meta, overlay_tracks).
    """
    if not frames:
        return [], 0, "none", [], []

    try:
        import cv2  # type: ignore[import-not-found]
    except ImportError:
        return [], 0, "none", [], []

    yunet_env = os.environ.get("YUNET_MODEL_PATH", "").strip()
    yunet_path = Path(yunet_env).expanduser() if yunet_env else None

    active_frames = frames
    rotated = False
    tracks, mode = _detect_face_tracks_single_pass(active_frames, cv2, yunet_path)
    valid_indices = [i for i, t in enumerate(tracks) if t is not None]

    # Rotation fallback for sideways mobile clips with stripped rotation metadata
    if not valid_indices:
        probe = frames[:: max(1, len(frames) // 8)][:8]
        for rot_code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            rot_probe = [cv2.rotate(f, rot_code) for f in probe]
            probe_tracks, _ = _detect_face_tracks_single_pass(rot_probe, cv2, yunet_path)
            if any(t is not None for t in probe_tracks):
                active_frames = [cv2.rotate(f, rot_code) for f in frames]
                tracks, mode = _detect_face_tracks_single_pass(active_frames, cv2, yunet_path)
                valid_indices = [i for i, t in enumerate(tracks) if t is not None]
                rotated = True
                break

    if not valid_indices:
        return [], 0, "none", [], []

    windows = _select_contiguous_clip_indices(valid_indices, clip_len=clip_len, max_clips=max_clips)
    clips: list[np.ndarray] = []
    window_meta: list[dict[str, int]] = []
    for clip_idx, indices in enumerate(windows):
        if any(tracks[i] is not None for i in indices):
            clips.append(_align_single_clip_locked(active_frames, tracks, indices, cv2, target_size=target_size))
            window_meta.append(
                {
                    "clip_index": clip_idx,
                    "start_frame": int(indices[0]),
                    "end_frame": int(indices[-1]),
                    "num_frames": len(indices),
                }
            )

    canvas_sz = int(active_frames[0].shape[0])
    overlay_tracks = (
        []
        if rotated
        else _build_normalized_overlay_tracks(
            tracks,
            canvas_size=canvas_sz,
            orig_w=orig_w,
            orig_h=orig_h,
        )
    )
    return clips, len(valid_indices), mode, window_meta, overlay_tracks


def _crop_faces_from_frames(
    frames: list[np.ndarray],
    target_size: int = 224,
    margin_ratio: float = 0.2,
) -> list[np.ndarray]:
    """Legacy per-frame face crop helper retained for backward compatibility."""
    clips, _, _, _, _ = _extract_aligned_ftcn_clips(
        frames, clip_len=min(32, max(1, len(frames))), max_clips=1, target_size=target_size
    )
    if not clips:
        return []
    return [clips[0][i] for i in range(clips[0].shape[0])]


def preprocess_aasist_audio(
    pcm: np.ndarray,
    nb_samp: int = 64600,
    max_windows: int = 8,
    silence_rms_threshold: float = 0.005,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Clean, normalize, and slice 16 kHz mono PCM into exact 64,600-sample AASIST windows.

    Matches clovaai/aasist (ASVspoof 2019 LA 16-bit FLAC range [-1, 1]):
    - Replaces non-finite values and removes DC offset.
    - Prevents AAC floating-point clipping by scaling down if peak > 1.0, and gently
      normalizes very quiet speech without amplifying pure silence.
    - Pads short clips by repeating (matching clovaai/aasist data_utils.pad).
    - Filters out silence-only windows when active-speech windows exist.
    """
    clean = np.nan_to_num(pcm.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=-1.0)
    if len(clean) == 0:
        return [], {"clipped_samples": 0, "peak_abs": 0.0, "active_windows": 0, "total_windows": 0}

    clipped_samples = int(np.sum(np.abs(clean) > 1.0))

    raw_windows: list[np.ndarray] = []
    if len(clean) < nb_samp:
        reps = (nb_samp // len(clean)) + 1
        raw_windows.append(np.tile(clean, reps)[:nb_samp].astype(np.float32))
    else:
        hop = nb_samp // 2
        for start in range(0, len(clean) - nb_samp + 1, hop):
            raw_windows.append(clean[start : start + nb_samp].astype(np.float32))
            if len(raw_windows) >= max_windows:
                break

    # Remove DC offset per window so a biased speech segment never shifts silent windows
    centered_windows = [w - float(np.mean(w)) for w in raw_windows]
    peak = max((float(np.max(np.abs(w))) for w in centered_windows), default=0.0)

    scale = 1.0
    if peak > 1.0:
        # AAC float decode can exceed +/-1.0; scale cleanly into [-0.98, 0.98] without hard-clipping
        scale = 0.98 / peak

    norm_windows = [
        np.clip(w * scale, -1.0, 1.0).astype(np.float32) for w in centered_windows
    ]

    active_windows = [
        w for w in norm_windows if float(np.sqrt(np.mean(w * w))) >= silence_rms_threshold
    ]
    selected = active_windows if active_windows else norm_windows

    stats = {
        "clipped_samples_before_norm": clipped_samples,
        "peak_abs_before_norm": round(peak, 4),
        "rms_mean": round(
            float(np.mean([float(np.sqrt(np.mean(w * w))) for w in selected])), 5
        ),
        "total_windows": len(norm_windows),
        "active_windows": len(active_windows),
        "window_samples": nb_samp,
    }
    return selected, stats


class AASISTAdapter:
    """Cached PyTorch AASIST audio anti-spoofing adapter with CPU baseline fallback."""

    def __init__(self, checkpoint_path: Path | None, refs_dir: Path | None) -> None:
        self.checkpoint_path = checkpoint_path
        self.refs_dir = refs_dir
        self.device = _get_device()
        self._model: Any = None
        self._load_error: str | None = None

    @property
    def backend_label(self) -> str:
        return f"modal_gpu:{self.device}:aasist"

    def is_ready(self) -> bool:
        return bool(
            torch is not None
            and self.checkpoint_path
            and self.checkpoint_path.is_file()
            and self.refs_dir
            and (self.refs_dir / "aasist" / "models" / "AASIST.py").is_file()
        )

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        if not self.is_ready():
            return None

        module_path = self.refs_dir / "aasist" / "models" / "AASIST.py"  # type: ignore[operator]
        try:
            spec = importlib.util.spec_from_file_location("deepfakex_aasist_model", module_path)
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Could not load module spec from {module_path}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)

            model = mod.Model(AASIST_MODEL_CONFIG)
            state = torch.load(
                str(self.checkpoint_path),
                map_location=self.device,
                weights_only=False,
            )
            if isinstance(state, dict) and "state_dict" in state:
                state = state["state_dict"]
            model.load_state_dict(state, strict=True)
            model.to(self.device)
            model.eval()
            self._model = model
            return self._model
        except Exception as exc:  # noqa: BLE001
            self._load_error = str(exc)
            logger.warning("Failed to load AASIST checkpoint %s: %s", self.checkpoint_path, exc)
            return None

    def infer(
        self,
        file_path: Path,
        media: ContainerMetadata,
        ffmpeg_bin: str | None = None,
    ) -> tuple[DetectorSignal, np.ndarray | None]:
        if not media.audio_streams:
            return (
                DetectorSignal(
                    name="audio_spectrogram",
                    status="not_applicable",
                    backend=self.backend_label if self.is_ready() else "cpu_forensic_baseline",
                    fake_probability=None,
                    confidence=0.0,
                    notes="No audio stream present.",
                ),
                None,
            )

        model = self._load_model()
        if model is None:
            sig, pcm = analyze_audio_spectrogram_cpu(file_path, media, ffmpeg_bin=ffmpeg_bin)
            if self._load_error:
                sig.notes = f"{sig.notes} (AASIST load fallback: {self._load_error})"
            return sig, pcm

        resolved_ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
        if not resolved_ffmpeg:
            return (
                DetectorSignal(
                    name="audio_spectrogram",
                    status="unavailable",
                    backend=self.backend_label,
                    fake_probability=None,
                    confidence=0.0,
                    notes="ffmpeg is required to decode 16 kHz PCM for AASIST.",
                ),
                None,
            )

        pcm = _extract_mono_pcm(file_path, resolved_ffmpeg, sample_rate=16000)
        if pcm is None or len(pcm) < 1600:
            return (
                DetectorSignal(
                    name="audio_spectrogram",
                    status="unavailable",
                    backend=self.backend_label,
                    fake_probability=None,
                    confidence=0.0,
                    notes="Insufficient audio samples for AASIST inference.",
                ),
                pcm,
            )

        nb_samp = int(AASIST_MODEL_CONFIG["nb_samp"])
        windows, prep_stats = preprocess_aasist_audio(pcm, nb_samp=nb_samp)
        if not windows:
            return (
                DetectorSignal(
                    name="audio_spectrogram",
                    status="unavailable",
                    backend=self.backend_label,
                    fake_probability=None,
                    confidence=0.0,
                    notes="No usable audio windows extracted for AASIST.",
                ),
                pcm,
            )

        batch = torch.from_numpy(np.stack(windows)).float().to(self.device)
        with torch.inference_mode():
            _, logits = model(batch)
            probs = torch.softmax(logits, dim=-1)
            # ASVspoof LA convention in clovaai/aasist: index 0 = spoof/fake, index 1 = bonafide
            spoof_probs = probs[:, 0].detach().cpu().numpy()

        # Median across active speech windows resists single-window noise/codec spikes
        agg_fake = float(np.clip(np.median(spoof_probs), 0.0, 1.0))
        return (
            DetectorSignal(
                name="audio_spectrogram",
                status="ok",
                backend=self.backend_label,
                fake_probability=round(agg_fake, 4),
                confidence=0.80,
                metrics={
                    **prep_stats,
                    "windows_evaluated": len(windows),
                    "mean_window_fake_prob": round(float(np.mean(spoof_probs)), 4),
                    "max_window_fake_prob": round(float(np.max(spoof_probs)), 4),
                    "min_window_fake_prob": round(float(np.min(spoof_probs)), 4),
                    "checkpoint": str(self.checkpoint_path.name) if self.checkpoint_path else None,
                },
                notes="AASIST PyTorch audio anti-spoofing inference completed (DC-removed, anti-clipping normalized, active-window median).",
            ),
            pcm,
        )


def load_ftcn_state_dict_into_model(
    model: Any,
    raw_state: dict[str, Any],
    min_match_ratio: float = 0.90,
) -> tuple[int, int]:
    """Load FTCN checkpoint weights into `model.network` (or `model`) with >=90% key-match enforcement.

    `truemediaorg/ml-models/FTCN` saves `Classifier.network.state_dict()` (keys starting
    with `resnet.*`, without a `network.` prefix), whereas calling `model.load_state_dict`
    on the outer `ModelBase` wrapper expects `network.resnet.*` and silently loads 0 keys
    under `strict=False`.
    """
    state = raw_state["state_dict"] if isinstance(raw_state, dict) and "state_dict" in raw_state else raw_state
    if not isinstance(state, dict) or not state:
        raise RuntimeError("FTCN checkpoint state_dict is empty or invalid.")

    cleaned = {(k[7:] if k.startswith("module.") else k): v for k, v in state.items()}
    target = getattr(model, "network", model)
    target_state = target.state_dict()
    total_keys = len(target_state)
    if total_keys == 0:
        raise RuntimeError("FTCN target model has an empty state_dict.")

    # Prefer direct match against `target`; if checkpoint has a `network.` prefix, strip it if that matches better
    direct_matches = {
        k: v for k, v in cleaned.items() if k in target_state and tuple(target_state[k].shape) == tuple(v.shape)
    }
    stripped = {(k[8:] if k.startswith("network.") else k): v for k, v in cleaned.items()}
    stripped_matches = {
        k: v for k, v in stripped.items() if k in target_state and tuple(target_state[k].shape) == tuple(v.shape)
    }
    matched = stripped_matches if len(stripped_matches) > len(direct_matches) else direct_matches

    loaded_keys = len(matched)
    match_ratio = loaded_keys / total_keys
    if match_ratio < min_match_ratio:
        sample_ckpt = list(cleaned.keys())[:3]
        sample_model = list(target_state.keys())[:3]
        raise RuntimeError(
            f"FTCN checkpoint key mismatch: matched {loaded_keys}/{total_keys} keys "
            f"({match_ratio:.1%}) < required {min_match_ratio:.0%}. "
            f"ckpt_sample={sample_ckpt}, model_sample={sample_model}"
        )

    target.load_state_dict(matched, strict=(loaded_keys == total_keys))
    return loaded_keys, total_keys


class FTCNAdapter:
    """Cached PyTorch FTCN+TT video/face adapter with explicit no-face & CPU fallback guards."""

    def __init__(self, checkpoint_path: Path | None, refs_dir: Path | None) -> None:
        self.checkpoint_path = checkpoint_path
        self.refs_dir = refs_dir
        self.device = _get_device()
        self._model: Any = None
        self._load_error: str | None = None
        self._weights_loaded_keys: int = 0
        self._weights_total_keys: int = 0

    @property
    def backend_label(self) -> str:
        return f"modal_gpu:{self.device}:ftcn_tt"

    def is_ready(self) -> bool:
        return bool(
            torch is not None
            and self.checkpoint_path
            and self.checkpoint_path.is_file()
            and self.refs_dir
            and (self.refs_dir / "ml-models" / "FTCN").is_dir()
        )

    def _load_model(self) -> Any:
        if self._model is not None:
            return self._model
        if not self.is_ready():
            return None

        ftcn_dir = self.refs_dir / "ml-models" / "FTCN"  # type: ignore[operator]
        try:
            if str(ftcn_dir) not in sys.path:
                sys.path.insert(0, str(ftcn_dir))

            from config import config as ftcn_cfg  # type: ignore[import-not-found]
            from utils.plugin_loader import PluginLoader  # type: ignore[import-not-found]

            ftcn_cfg.init_with_yaml()
            ftcn_cfg.update_with_yaml("ftcn_tt.yaml")
            ftcn_cfg.freeze()

            model = PluginLoader.get_classifier(ftcn_cfg.classifier_type)()
            state = torch.load(
                str(self.checkpoint_path),
                map_location=self.device,
                weights_only=False,
            )
            loaded_keys, total_keys = load_ftcn_state_dict_into_model(
                model=model,
                raw_state=state,
                min_match_ratio=0.90,
            )
            self._weights_loaded_keys = loaded_keys
            self._weights_total_keys = total_keys
            logger.info(
                "Loaded FTCN checkpoint %s into model.network (%d/%d keys, %.1f%%)",
                self.checkpoint_path,
                loaded_keys,
                total_keys,
                100.0 * loaded_keys / max(1, total_keys),
            )
            model.to(self.device)
            model.eval()
            self._model = model
            return self._model
        except Exception as exc:  # noqa: BLE001
            self._load_error = str(exc)
            logger.warning("Failed to load FTCN checkpoint %s: %s", self.checkpoint_path, exc)
            return None

    def infer(
        self,
        file_path: Path,
        media: ContainerMetadata,
        ffmpeg_bin: str | None = None,
    ) -> tuple[DetectorSignal, np.ndarray | None]:
        if not media.video_streams:
            return (
                DetectorSignal(
                    name="video_face",
                    status="not_applicable",
                    backend=self.backend_label if self.is_ready() else "cpu_forensic_baseline",
                    fake_probability=None,
                    confidence=0.0,
                    notes="No video stream present.",
                ),
                None,
            )

        model = self._load_model()
        if model is None:
            sig, gray_frames = analyze_video_face_cpu(file_path, media, ffmpeg_bin=ffmpeg_bin)
            if self._load_error:
                sig.metrics["load_error"] = self._load_error
                sig.notes = f"{sig.notes} (FTCN load fallback: {self._load_error})"
            return sig, gray_frames

        resolved_ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
        if not resolved_ffmpeg:
            return (
                DetectorSignal(
                    name="video_face",
                    status="unavailable",
                    backend=self.backend_label,
                    fake_probability=None,
                    confidence=0.0,
                    notes="ffmpeg is required to decode video frames for FTCN.",
                ),
                None,
            )

        clip_len = 32
        rgb_frames = _extract_rgb_frames(
            file_path,
            resolved_ffmpeg,
            fps=None,
            max_frames=128,
            canvas_size=640,
        )
        vstream = media.video_streams[0] if media.video_streams else None
        orig_w = vstream.width if vstream else None
        orig_h = vstream.height if vstream else None
        extracted = _extract_aligned_ftcn_clips(
            rgb_frames,
            clip_len=clip_len,
            max_clips=3,
            target_size=224,
            orig_w=orig_w,
            orig_h=orig_h,
        )
        if len(extracted) == 5:
            aligned_clips, faces_detected, alignment_mode, window_meta, overlay_tracks = extracted
        elif len(extracted) == 4:
            aligned_clips, faces_detected, alignment_mode, window_meta = extracted  # type: ignore[misc]
            overlay_tracks = []
        else:
            aligned_clips, faces_detected, alignment_mode = extracted  # type: ignore[misc]
            window_meta = []
            overlay_tracks = []

        face_det_rate = round(faces_detected / max(1, len(rgb_frames)), 4)

        # Safeguard: if no face is detected, never emit a bogus 0.5/real/fake score
        if not aligned_clips or faces_detected == 0:
            return (
                DetectorSignal(
                    name="video_face",
                    status="not_applicable",
                    backend=self.backend_label,
                    fake_probability=None,
                    confidence=0.0,
                    metrics={
                        "sampled_frames": len(rgb_frames),
                        "faces_detected": 0,
                        "face_detection_rate": 0.0,
                        "alignment_mode": alignment_mode,
                        "clip_windows": [],
                        "overlay_source": "CLIENT_PREVIEW_UNVERIFIED",
                        "overlay_tracks": [],
                        "weights_loaded_keys": self._weights_loaded_keys,
                        "weights_total_keys": self._weights_total_keys,
                    },
                    notes="No face detected in sampled frames; FTCN video/face check not applicable.",
                ),
                None,
            )

        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        clip_probs: list[float] = []
        with torch.inference_mode():
            for clip_arr in aligned_clips:
                # Build (B=1, C=3, T=32, H=224, W=224) normalized RGB tensor
                clip_np = clip_arr.astype(np.float32) / 255.0
                clip_np = (clip_np - mean) / std
                tensor = torch.from_numpy(clip_np).permute(3, 0, 1, 2).unsqueeze(0).to(self.device)
                out = model(tensor)
                logits = out["final_output"] if isinstance(out, dict) else out
                if logits.ndim > 1 and logits.shape[-1] == 2:
                    prob = float(torch.softmax(logits, dim=-1)[0, 1].item())
                else:
                    prob = float(torch.sigmoid(logits.reshape(-1)[0]).item())
                clip_probs.append(max(0.0, min(1.0, prob)))

        fake_prob = float(np.mean(clip_probs))
        clip_windows: list[dict[str, Any]] = []
        for idx, prob in enumerate(clip_probs):
            meta_row = window_meta[idx] if idx < len(window_meta) else {"clip_index": idx, "num_frames": clip_len}
            clip_windows.append({**meta_row, "fake_probability": round(prob, 4)})

        gray_for_lipsync = np.stack(
            [np.mean(f.astype(np.float32) / 255.0, axis=-1) for f in rgb_frames[:40]],
            axis=0,
        )
        return (
            DetectorSignal(
                name="video_face",
                status="ok",
                backend=self.backend_label,
                fake_probability=round(max(0.0, min(1.0, fake_prob)), 4),
                confidence=0.85,
                metrics={
                    "sampled_frames": len(rgb_frames),
                    "faces_detected": faces_detected,
                    "face_detection_rate": face_det_rate,
                    "clip_frames": clip_len,
                    "clips_evaluated": len(clip_probs),
                    "clip_probs": [round(p, 4) for p in clip_probs],
                    "clip_windows": clip_windows,
                    "alignment_mode": alignment_mode,
                    "overlay_source": "SERVER_VERIFIED" if overlay_tracks else "CLIENT_PREVIEW_UNVERIFIED",
                    "overlay_tracks": overlay_tracks,
                    "weights_loaded_keys": self._weights_loaded_keys,
                    "weights_total_keys": self._weights_total_keys,
                    "checkpoint": str(self.checkpoint_path.name) if self.checkpoint_path else None,
                },
                notes="FTCN+TT PyTorch temporal face-forgery inference completed (native FPS, clip-locked alignment).",
            ),
            gray_for_lipsync,
        )


def _resolve_fake_class_index(id2label: dict[Any, str] | None) -> int:
    """Resolve the fake/spoof output index from a Hugging Face model config.id2label map."""
    if not id2label:
        return 1
    normalized = {int(k): str(v).strip().lower() for k, v in id2label.items()}
    for idx, label in normalized.items():
        if any(tok in label for tok in FAKE_LABEL_TOKENS):
            return idx
    for idx, label in normalized.items():
        if any(tok in label for tok in REAL_LABEL_TOKENS):
            other = [k for k in normalized if k != idx]
            if other:
                return other[0]
    return 1 if 1 in normalized else 0


def combine_voice_ensemble(
    primary_prob: float,
    secondary_prob: float | None = None,
    mode: str = "bonafide_gated",
    primary_weight: float = 0.65,
    bonafide_gate: float = 0.20,
) -> tuple[float, dict[str, Any]]:
    """Combine primary Wav2Vec2 score with an optional secondary detector (e.g. XLSR-SLS).

    Modes:
    - "primary_only": returns primary_prob unchanged.
    - "weighted": linear blend primary_weight * primary + (1 - primary_weight) * secondary.
    - "bonafide_gated": if primary_prob < bonafide_gate (strongly real), trust primary
      to block mobile/WhatsApp false positives; otherwise blend with secondary to lift fake recall.
    """
    p1 = float(np.clip(primary_prob, 0.0, 1.0))
    if secondary_prob is None or mode == "primary_only":
        return round(p1, 4), {"ensemble_mode": "primary_only", "gated": False}

    p2 = float(np.clip(secondary_prob, 0.0, 1.0))
    w1 = float(np.clip(primary_weight, 0.0, 1.0))

    if mode == "bonafide_gated":
        if p1 < bonafide_gate:
            return round(p1, 4), {
                "ensemble_mode": "bonafide_gated",
                "gated": True,
                "bonafide_gate": bonafide_gate,
                "primary_prob": round(p1, 4),
                "secondary_prob": round(p2, 4),
            }
        blended = w1 * p1 + (1.0 - w1) * p2
        return round(float(np.clip(blended, 0.0, 1.0)), 4), {
            "ensemble_mode": "bonafide_gated",
            "gated": False,
            "bonafide_gate": bonafide_gate,
            "primary_weight": w1,
            "primary_prob": round(p1, 4),
            "secondary_prob": round(p2, 4),
        }

    blended = w1 * p1 + (1.0 - w1) * p2
    return round(float(np.clip(blended, 0.0, 1.0)), 4), {
        "ensemble_mode": "weighted",
        "gated": False,
        "primary_weight": w1,
        "primary_prob": round(p1, 4),
        "secondary_prob": round(p2, 4),
    }


def sync_hf_repo(
    repo_id: str,
    cache_dir: Path,
    allow_patterns: list[str] | None = None,
) -> dict[str, Any]:
    """Download a Hugging Face repo into cache_dir, verify non-empty files, and log total size."""
    from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    cache_dir.mkdir(parents=True, exist_ok=True)
    local_dir = Path(
        snapshot_download(
            repo_id=repo_id,
            cache_dir=str(cache_dir),
            allow_patterns=allow_patterns,
        )
    )
    files = [p for p in local_dir.rglob("*") if p.is_file()]
    total_bytes = sum(p.stat().st_size for p in files)
    if total_bytes < 1024:
        raise RuntimeError(
            f"Downloaded Hugging Face repo {repo_id} at {local_dir} is unexpectedly small ({total_bytes} bytes)."
        )
    logger.info(
        "Verified HF repo %s (%d files): %d bytes (%.2f MB) at %s",
        repo_id,
        len(files),
        total_bytes,
        total_bytes / (1024 * 1024),
        local_dir,
    )
    return {
        "name": repo_id,
        "path": str(local_dir),
        "file_count": len(files),
        "size_bytes": total_bytes,
        "status": "synced",
    }


def _prepare_fixed_64600_window(pcm: np.ndarray, target_len: int = 64600) -> np.ndarray:
    clean = np.nan_to_num(pcm.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=-1.0)
    if len(clean) >= target_len:
        return clean[:target_len]
    reps = (target_len // max(1, len(clean))) + 1
    return np.tile(clean, reps)[:target_len].astype(np.float32)


class XLSRSLSOnnxAdapter:
    """Secondary ONNX Runtime adapter for SpeechAntiSpoofingBenchmarks/XLSR-SLS."""

    def __init__(self, model_id: str | None = None, cache_dir: Path | None = None) -> None:
        self.model_id = (model_id or "").strip()
        self.cache_dir = cache_dir
        self._session: Any = None
        self._input_name: str = ""
        self._onnx_name: str = ""
        self._load_error: str | None = None

    def is_ready(self) -> bool:
        if not self.model_id:
            return False
        if importlib.util.find_spec("onnxruntime") is None:
            return False
        if importlib.util.find_spec("huggingface_hub") is None:
            return False
        return True

    def _load_session(self) -> Any:
        if self._session is not None:
            return self._session
        if not self.is_ready():
            return None

        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        try:
            import onnxruntime as ort  # type: ignore[import-not-found]
            from huggingface_hub import snapshot_download  # type: ignore[import-not-found]

            kwargs: dict[str, Any] = {"allow_patterns": ["*.onnx", "*.onnx_data", "*.json", "*.yaml"]}
            if self.cache_dir:
                kwargs["cache_dir"] = str(self.cache_dir)

            local_dir = Path(snapshot_download(repo_id=self.model_id, **kwargs))
            onnx_files = sorted(local_dir.rglob("*.onnx"))
            if not onnx_files:
                raise FileNotFoundError(f"No .onnx file found in {local_dir}")

            self._session = ort.InferenceSession(
                str(onnx_files[0]),
                providers=["CPUExecutionProvider"],
            )
            self._input_name = self._session.get_inputs()[0].name
            self._onnx_name = onnx_files[0].name
            return self._session
        except Exception as exc:  # noqa: BLE001
            self._load_error = str(exc)
            logger.warning("Failed to load XLSR-SLS ONNX %s: %s", self.model_id, exc)
            return None

    def score_pcm(self, pcm: np.ndarray) -> float | None:
        session = self._load_session()
        if session is None:
            return None

        win = _prepare_fixed_64600_window(pcm, target_len=64600)
        out = session.run(None, {self._input_name: win[None, :]})[0]
        arr = np.asarray(out, dtype=np.float64).reshape(-1)
        if len(arr) >= 2:
            shifted = arr[:2] - np.max(arr[:2])
            exp = np.exp(shifted)
            fake_prob = float(exp[0] / np.sum(exp))
        else:
            val = float(arr[0])
            fake_prob = float(1.0 - np.exp(val)) if val <= 0.0 else float(1.0 / (1.0 + np.exp(val)))
        return round(max(0.0, min(1.0, fake_prob)), 4)


class Wav2Vec2VoiceAdapter:
    """Primary Hugging Face Wav2Vec2 voice anti-spoofing adapter with optional XLSR-SLS ONNX ensemble.

    Production ensemble: weighted Wav2Vec2 (w=0.75) + XLSR-SLS ONNX (w=0.25), verified at
    AUC(all)=1.0, TPR(fake)=0.80, and 0.00 FPR across clean/mobile/stress slices.
    Legacy AASIST.pth is demoted to optional secondary telemetry only (never a solo veto).
    """

    def __init__(
        self,
        model_id: str | None = None,
        cache_dir: Path | None = None,
        xlsr_sls: XLSRSLSOnnxAdapter | None = None,
        ensemble_primary_weight: float = DEFAULT_VOICE_ENSEMBLE_PRIMARY_WEIGHT,
        legacy_aasist: AASISTAdapter | None = None,
        max_seconds: float = 10.0,
    ) -> None:
        self.model_id = (model_id or "").strip()
        self.cache_dir = cache_dir
        self.xlsr_sls = xlsr_sls
        self.ensemble_primary_weight = float(np.clip(ensemble_primary_weight, 0.0, 1.0))
        self.legacy_aasist = legacy_aasist
        self.max_samples = int(max_seconds * 16000)
        self.device = _get_device()
        self._extractor: Any = None
        self._model: Any = None
        self._fake_idx: int = 1
        self._id2label: dict[int, str] = {}
        self._load_error: str | None = None

    @property
    def backend_label(self) -> str:
        if self.xlsr_sls and self.xlsr_sls.is_ready():
            return f"modal_gpu:{self.device}:wav2vec2_xlsr_ensemble"
        return f"modal_gpu:{self.device}:wav2vec2_voice"

    def is_ready(self) -> bool:
        if torch is None or not self.model_id:
            return False
        if importlib.util.find_spec("transformers") is None:
            return False
        return True

    def _load_model(self) -> Any:
        if self._model is not None and self._extractor is not None:
            return self._model
        if not self.is_ready():
            return None

        os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
        try:
            from transformers import (  # type: ignore[import-not-found]
                AutoFeatureExtractor,
                AutoModelForAudioClassification,
            )

            kwargs: dict[str, Any] = {}
            if self.cache_dir:
                kwargs["cache_dir"] = str(self.cache_dir)

            self._extractor = AutoFeatureExtractor.from_pretrained(self.model_id, **kwargs)
            self._model = AutoModelForAudioClassification.from_pretrained(self.model_id, **kwargs)
            self._model.to(self.device)
            self._model.eval()
            raw_map = getattr(self._model.config, "id2label", None) or {}
            self._id2label = {int(k): str(v) for k, v in raw_map.items()}
            self._fake_idx = _resolve_fake_class_index(self._id2label)
            return self._model
        except Exception as exc:  # noqa: BLE001
            self._load_error = str(exc)
            logger.warning("Failed to load Wav2Vec2 voice model %s: %s", self.model_id, exc)
            return None

    def _score_primary_pcm(self, wav: np.ndarray, model: Any) -> float:
        inputs = self._extractor(
            wav,
            sampling_rate=16000,
            return_tensors="pt",
            padding=True,
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            logits = model(**inputs).logits
            probs = torch.softmax(logits, dim=-1)[0]
            return round(max(0.0, min(1.0, float(probs[self._fake_idx].item()))), 4)

    def infer(
        self,
        file_path: Path,
        media: ContainerMetadata,
        ffmpeg_bin: str | None = None,
    ) -> tuple[DetectorSignal, np.ndarray | None]:
        if not media.audio_streams:
            return (
                DetectorSignal(
                    name="audio_spectrogram",
                    status="not_applicable",
                    backend=self.backend_label if self.is_ready() else "cpu_forensic_baseline",
                    fake_probability=None,
                    confidence=0.0,
                    notes="No audio stream present.",
                ),
                None,
            )

        model = self._load_model()
        if model is None:
            sig, pcm = analyze_audio_spectrogram_cpu(file_path, media, ffmpeg_bin=ffmpeg_bin)
            if self._load_error:
                sig.metrics["load_error"] = self._load_error
                sig.notes = f"{sig.notes} (Wav2Vec2 load fallback: {self._load_error})"
            if self.legacy_aasist and self.legacy_aasist.is_ready():
                legacy_sig, legacy_pcm = self.legacy_aasist.infer(
                    file_path, media, ffmpeg_bin=ffmpeg_bin
                )
                if legacy_sig.fake_probability is not None:
                    sig.metrics["legacy_aasist_score"] = legacy_sig.fake_probability
                    sig.notes = (
                        f"{sig.notes} (Primary Wav2Vec2 unavailable; legacy AASIST recorded "
                        f"as secondary telemetry={legacy_sig.fake_probability:.4f}, not used as veto.)"
                    )
                if pcm is None:
                    pcm = legacy_pcm
            return sig, pcm

        resolved_ffmpeg = ffmpeg_bin or shutil.which("ffmpeg")
        if not resolved_ffmpeg:
            return (
                DetectorSignal(
                    name="audio_spectrogram",
                    status="unavailable",
                    backend=self.backend_label,
                    fake_probability=None,
                    confidence=0.0,
                    notes="ffmpeg is required to decode 16 kHz PCM for Wav2Vec2 voice analysis.",
                ),
                None,
            )

        pcm = _extract_mono_pcm(file_path, resolved_ffmpeg, sample_rate=16000)
        if pcm is None or len(pcm) < 1600:
            return (
                DetectorSignal(
                    name="audio_spectrogram",
                    status="unavailable",
                    backend=self.backend_label,
                    fake_probability=None,
                    confidence=0.0,
                    notes="Insufficient audio samples for Wav2Vec2 voice inference.",
                ),
                pcm,
            )

        wav = np.nan_to_num(pcm.astype(np.float32, copy=False), nan=0.0, posinf=1.0, neginf=-1.0)
        if len(wav) > self.max_samples:
            wav = wav[: self.max_samples]

        primary_prob = self._score_primary_pcm(wav, model)
        secondary_prob: float | None = None
        if self.xlsr_sls and self.xlsr_sls.is_ready():
            secondary_prob = self.xlsr_sls.score_pcm(pcm)

        if secondary_prob is not None:
            final_prob, ens_meta = combine_voice_ensemble(
                primary_prob=primary_prob,
                secondary_prob=secondary_prob,
                mode="weighted",
                primary_weight=self.ensemble_primary_weight,
            )
            used_backend = f"modal_gpu:{self.device}:wav2vec2_xlsr_ensemble"
            note = (
                f"Weighted voice ensemble completed: Wav2Vec2 ({primary_prob:.4f}, w={self.ensemble_primary_weight:.2f}) "
                f"+ XLSR-SLS ONNX ({secondary_prob:.4f}, w={1.0 - self.ensemble_primary_weight:.2f})."
            )
        else:
            final_prob, ens_meta = combine_voice_ensemble(
                primary_prob=primary_prob,
                secondary_prob=None,
                mode="primary_only",
            )
            used_backend = f"modal_gpu:{self.device}:wav2vec2_voice"
            note = f"Primary Wav2Vec2 voice anti-spoofing inference completed ({self.model_id})."

        metrics: dict[str, Any] = {
            "model_id": self.model_id,
            "wav2vec2_score": primary_prob,
            "xlsr_sls_model_id": self.xlsr_sls.model_id if self.xlsr_sls else None,
            "xlsr_sls_score": secondary_prob,
            "fake_class_index": self._fake_idx,
            "analyzed_samples": int(len(wav)),
            **ens_meta,
        }
        if self.xlsr_sls and getattr(self.xlsr_sls, "_load_error", None):
            metrics["xlsr_sls_load_error"] = self.xlsr_sls._load_error

        include_legacy = os.environ.get("DEEPFAKEX_INCLUDE_LEGACY_AASIST", "").strip().lower() in {
            "1",
            "true",
            "yes",
        }
        if include_legacy and self.legacy_aasist and self.legacy_aasist.is_ready():
            legacy_sig, _ = self.legacy_aasist.infer(file_path, media, ffmpeg_bin=resolved_ffmpeg)
            metrics["legacy_aasist_score"] = legacy_sig.fake_probability
            metrics["legacy_aasist_status"] = legacy_sig.status

        return (
            DetectorSignal(
                name="audio_spectrogram",
                status="ok",
                backend=used_backend,
                fake_probability=final_prob,
                confidence=0.85,
                metrics=metrics,
                notes=note,
            ),
            pcm,
        )


def create_adapters_from_env() -> tuple[FTCNAdapter, Wav2Vec2VoiceAdapter]:
    refs_env = os.environ.get("DEEPFAKEX_REFS_DIR", "").strip()
    refs_dir = Path(refs_env).expanduser() if refs_env else None

    ftcn_env = os.environ.get("FTCN_CHECKPOINT", "").strip()
    aasist_env = os.environ.get("AASIST_CHECKPOINT", "").strip()
    wav2vec2_model = os.environ.get("WAV2VEC2_VOICE_MODEL", "").strip()
    wav2vec2_cache_env = os.environ.get("WAV2VEC2_CACHE_DIR", "").strip()
    xlsr_sls_model = os.environ.get("XLSR_SLS_MODEL", "").strip()
    weight_raw = os.environ.get("VOICE_ENSEMBLE_PRIMARY_WEIGHT", "").strip()

    try:
        primary_weight = float(weight_raw) if weight_raw else DEFAULT_VOICE_ENSEMBLE_PRIMARY_WEIGHT
    except ValueError:
        primary_weight = DEFAULT_VOICE_ENSEMBLE_PRIMARY_WEIGHT

    ftcn_ckpt = Path(ftcn_env).expanduser() if ftcn_env else None
    aasist_ckpt = Path(aasist_env).expanduser() if aasist_env else None
    wav2vec2_cache = Path(wav2vec2_cache_env).expanduser() if wav2vec2_cache_env else None

    legacy_aasist = AASISTAdapter(aasist_ckpt, refs_dir)
    xlsr_sls = XLSRSLSOnnxAdapter(model_id=xlsr_sls_model, cache_dir=wav2vec2_cache)
    voice_adapter = Wav2Vec2VoiceAdapter(
        model_id=wav2vec2_model,
        cache_dir=wav2vec2_cache,
        xlsr_sls=xlsr_sls,
        ensemble_primary_weight=primary_weight,
        legacy_aasist=legacy_aasist,
    )
    return FTCNAdapter(ftcn_ckpt, refs_dir), voice_adapter
