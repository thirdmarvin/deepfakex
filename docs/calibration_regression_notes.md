# DeepfakeX Calibration & False-Positive Regression Notes

## Case Study 1: Real Live-Recorded WhatsApp Video (`WhatsApp Video 2026-12-29 at 7.27.39 PM.mp4`)

- **Ground Truth:** `REAL` (live-recorded mobile video shared over WhatsApp).
- **Baseline Artifact:** `outputs/runs/baseline_audio_only_b7b070c60cb2_d5a675456a4c.json` (archived for ablation comparison).

### Before Fix (False Positive)
- `audio_spectrogram` (`modal_gpu:cuda:aasist`): `status="ok"`, `fake_probability=0.8529`, `confidence=0.80`
- `video_face` (`modal_gpu:cuda:ftcn_tt`): `status="not_applicable"`, `confidence=0.0` (`"No face detected in sampled frames"`)
- `lip_sync` (`cpu_forensic_baseline`): `status="not_applicable"`, `confidence=0.0`
- **Resulting Verdict:** `likely_fake` (`fake_high`, `confidence=0.8529`) — **False Positive**

### Root Causes Identified
1. **Lossy WhatsApp AAC over-scoring by AASIST:** AASIST is trained primarily on clean 16 kHz ASVspoof 2019 LA audio and systematically assigns elevated spoof scores to heavily compressed AAC/Opus mobile messaging audio.
2. **Single-modality dominance in fusion:** When `video_face` and `lip_sync` returned `not_applicable`, weighted-average normalization gave `audio_spectrogram` 100% of the final verdict weight, allowing uncorroborated lossy audio to unilaterally trigger `fake_high`.
3. **Mobile face-detection misses:** Earlier frame extraction forced `scale=640:360` (stretching 9:16 portrait WhatsApp video >3× horizontally) and relied solely on upright Haar cascades without neural detection or orientation fallback.

### After Fix (Regression Guarded in `tests/test_phase2.py`)
1. **Lossy social-audio detection (`src/deepfakex/detectors.py`):** `analyze_compression_quality` now flags `lossy_audio` and `social_compressed_audio` (AAC/Opus/MP3 ≤ 128 kbps).
2. **Single-modality & social-audio calibration safeguards (`src/deepfakex/calibration.py`):**
   - Uncorroborated `audio_spectrogram` on video or lossy/re-encoded media is damped (`effective_quality_factor <= 0.55`), widens the inconclusive band to `[0.25, 0.75]`, and is **held in `inconclusive`** instead of emitting `likely_fake`.
   - No single modality can unilaterally emit `fake_high` without cross-modal corroboration or explicit provenance/AI metadata.
3. **Neural face detection + orientation fallback (`gpu_worker/adapters.py`, `gpu_worker/modal_app.py`):**
   - Aspect-ratio-preserving `640x640` letterbox/pillarbox frame decoding.
   - Added OpenCV **YuNet** (`face_detection_yunet_2023mar.onnx`, cached in the `deepfakex-weights` Modal Volume) plus automatic `90° CW` / `90° CCW` rotation fallback for stripped-rotation mobile clips.
4. **Automated regression test:** `tests/test_phase2.py::test_whatsapp_real_clip_audio_only_false_positive_regression` reproduces the exact `b7b070c60cb2_d5a675456a4c.json` signal profile and asserts `verdict.label == "inconclusive"` and `verdict.band == "inconclusive"`.
