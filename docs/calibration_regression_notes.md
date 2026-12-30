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


---

## 200-Clip FF++ C23 Calibration Handoff (Pre-Phase 4, 2026-12-30)

- **Batch Summary:** `Considered=200 | Skipped=94 | Uploaded OK=106 | Failed=0` (`n_real=100`, `n_fake=100`, `0` missing/failed, `0` excluded-guard violations).
- **Overall `video_face` (`ftcn_tt`, native-FPS + YuNet clip-locked 5-point alignment + 3-clip average) ROC-AUC:** **`0.9500`**.
- **Per-Generator Recall at `0.65`:** `Face2Face = 1.0000`, `FaceSwap = 1.0000`, `NeuralTextures = 1.0000`, `Deepfakes = 0.9412`.
- **`~0.3285` Domain-Shift Logit Floor (Confirmed Not a Bug):**
  - 66 `unspecified_*` (DFDC-style / `DeepFakeDetection` clips such as `meeting_serious`, `outside_talking_pan_laughing`, `exit_phone_room`) clustered in `0.3283–0.3286`.
  - All 66 returned `status="ok"`, `confidence=0.85`, `faces_detected=69–96`, and normal `FTCN+TT` completion notes.
  - Raw JSON artifacts are preserved on disk for provenance; this cluster reflects a domain-shift logit floor rather than a no-face or runtime error fallback.
- **Locked Pre-Phase-4 Operating Policy:**
  - **Primary Operating Cutoff:** `0.55` (`BASE_INCONCLUSIVE_UPPER = 0.55`, review band `[0.35, 0.55]`) alongside the three-band UI readout (`< 0.35` likely real, `0.35–0.55` review/uncertain, `>= 0.55` likely fake).
  - **Silent-Video Fusion Fix:** `audio_spectrogram` (and neutral `lip_sync`) are excluded from `fused_fake_probability` whenever `audio_stream_count == 0` or `audio_spectrogram` is missing/`None`.
  - **Phase 4 Isolation:** `DeepFake-Eval-2024` held-out evaluation runs exclusively in `outputs/runs/phase4/` without overwriting calibration JSONs; `HunterShield` remains strictly isolated.

---

## Case Study 2: HeyGen Mobile Demo — True-Positive Escalation (`2026-12-30`)

- **Ground Truth:** `FAKE` (HeyGen AI avatar + synthetic voice clip with visible HeyGen watermark; C2PA manifest stripped/missing on mobile upload).
- **Endpoint Tested:** `deepfakex-web` (`p.us-east.modal.run`) → `deepfakex-gpu-worker` (live Modal GPU).
- **Pipeline Telemetry:** `25.00 FPS`, `128` sampled frames, `yunet_clip_locked_5pt` (`128/128` faces detected).

### Recorded Signals & Verdict
- **`video_face` (`modal_gpu:cuda:ftcn_tt` / FTCN I3D8x8):** `0.0001` (`0.000` across clips 1/3–3/3; temporally smooth studio avatar).
- **`audio_spectrogram` (`modal_gpu:cuda:wav2vec2_xlsr_ensemble`):** `0.6836` (`wav2vec2 = 0.9114`, `xlsr = 0.0001`).
- **`lip_sync` (`cpu_forensic_baseline`):** `ok // 0.50`.
- **`provenance` (C2PA):** `missing` (stripped on mobile re-export; visible HeyGen watermark present in video frames).
- **Raw Linear Fused Score:** `0.2861` (`< 0.55` locked operating cutoff — preserved untouched in `calibration.fused_fake_probability`).
- **Final Verdict:** **`likely_fake` (`fake_moderate`)** via **`MODALITY_CONFLICT (strict_no_c2pa_fake)`** — **True Positive**.

### Post-Phase 4 Audio-Calibration Review Flag
- **Severe Sub-Model Split (`wav2vec2 = 0.9114` vs. `xlsr = 0.0001`):**
  - `garystafford/wav2vec2-deepfake-voice-detector` strongly detected the HeyGen synthetic voice (`0.9114`), whereas `SpeechAntiSpoofingBenchmarks/XLSR-SLS` scored it near zero (`0.0001`).
  - Under the current `0.75 / 0.25` linear ensemble, `XLSR-SLS = 0.0001` pulled the combined audio score down to `0.6836` (below the `0.75` strict-ensemble threshold), so escalation succeeded specifically via the `wav2vec2 >= 0.90` clause.
  - **Action Item (Post-Phase 4):** Audit `XLSR-SLS` misses on modern commercial neural TTS / avatar voices (HeyGen, ElevenLabs, etc.) before revisiting ensemble weights (`0.75 / 0.25`) or adding a max/noisy-OR audio fusion option, while keeping `0.00` mobile/WhatsApp FPR verified.

