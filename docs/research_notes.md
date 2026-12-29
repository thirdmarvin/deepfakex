# DeepfakeX Research Notes (Verified 2026-12-29)

## 1. DESC SARAAB Release Status
- **Announced:** September 16, 2026 at GISEC Global 2026 (Expo City Dubai) by the Dubai Electronic Security Center (DESC).
- **Reported capabilities:**
  - Full-duration video scanning with facial manipulation heatmaps (not single-frame sampling).
  - Effective on short clips down to **7 seconds** (compared to ~15s baselines).
  - DESC self-reported **up to 91% accuracy** overall and **89% on unseen data**.
- **Public release status (as of 2026-12-29):**
  - News coverage through December 14, 2026 still reports DESC *plans* to publish SARAAB on Hugging Face and GitHub by the end of 2026.
  - Direct searches on `huggingface.co` and `github.com` do **not** yet show an official public DESC SARAAB model repository.
- **Engineering decision:** Do **not** pin a SARAAB Hugging Face repo ID yet. Keep the video/face detector interface pluggable (`src/deepfakex/detectors.py`) so SARAAB weights can be dropped in immediately once published.
- **Sources:**
  - DESC official announcement: https://www.desc.gov.ae/dubai-electronic-security-center-unveils-saraab-and-new-cybersecurity-initiatives-at-gisec-global-2026/
  - Gulf News (Oct 5, 2026): https://gulfnews.com/uae/new-dubai-ai-model-spots-deepfakes-in-seven-second-clips-1.500698366
  - ForensicSpot (Nov 28, 2026): https://forensicspot.com/news/dubais-ai-deepfake-detector-can-identify-manipulated-videos-in-7-seconds

## 2. DeepfakeX Challenge Portal & Rules Status
- Open web search surfaces the **DeepFakeX multimodal dataset** (MDPI *Data*, June 2026; Zenodo DOI `10.5281/zenodo.14202454`), which is useful as a research reference alongside **DeepFake-Eval-2024** (held out strictly for Phase 4 evaluation).
- No public "DeepfakeX Challenge" submission portal with a `2027-01-30` deadline was indexed in open web search.
- **Action before Phase 4 submission:** Confirm the exact official challenge portal URL, track eligibility rules, license terms, and submission format directly from the organizer's announcement/portal before uploading.
