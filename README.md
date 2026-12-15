# Audio-Visual Emotion Recognition for Unseen Speakers

Codebase and analysis scripts for the MSc thesis *"Audio-Visual Emotion Recognition for Unseen Speakers"* (Faculty of Informatics, Eszterházy Károly Catholic University, 2026).

The repository implements speaker-disjoint five-fold audio-visual emotion recognition pipelines on **CREMA-D** (7,363 utterances, 91 actors, 6 classes) and **IEMOCAP** (5,487 utterances, 5 dyadic sessions, 4 classes), cross-corpus evaluation to **MELD-4**, calibrated and quality-aware product-of-experts fusion (`DQ-CalPoE`), multi-seed perturbation benchmarks under 0 dB speech noise and same-speaker video substitution, and controlled waveform/visual attribution audits.

---

## Repository Structure

| Path | Description |
|---|---|
| `src/avemotion/` | Core dataset preparation, speaker-disjoint splits, WavLM/CLIP/MARLIN/MAE-DFER branch models, calibrated PoE and `DQ-CalPoE` fusion heads, SOTA comparators (`TMC`, `QMF`, `MulT`, `OGM-GE`), and evaluation metrics. |
| `scripts/` | Reproducible training, feature caching, five-fold evaluation, perturbation/OOD-threshold checks, cross-corpus transfer, and attribution replay entry points. |
| `analysis/interpretability/` | Gradient and integrated-gradient waveform selectors, amplitude-matched window controls, and trace recording utilities. |
| `configs/` | Corpus and unimodal/multimodal branch configuration files. |
| `tests/` | Offline unit and contract tests covering splits, frozen caches, joint/OOF fusion, `DQ-CalPoE`, SOTA baselines, and attribution operators. |
| `thesis/latex/tools/` | Python reconstruction scripts verifying thesis tables and figures against saved predictions and logs. |

---

## Installation and Offline Verification

Requires Python `3.11–3.13` and PyTorch:

```bash
pip install -e .[test]
python -m pytest -q
```

The test suite (`tests/`) runs completely offline on synthetic tensors and fixtures without requiring downloaded corpora or pretrained weights.

---

## Key Experimental Entry Points

### 1. Data Preparation & Unimodal Branches (Chapters 2–3)
- `scripts/fetch_crema.py`, `scripts/fetch_backbones.py`, `scripts/fetch_face_detector.py` — download official backbones (`WavLM-Large`, `CLIP`, `YuNet`) and prepare corpus manifests.
- `scripts/prepare_crema_stream.py`, `scripts/prepare_iemocap_audio_only.py`, `scripts/verify_crema_media_alignment.py`, `scripts/verify_iemocap_seven_second_audio.py` — aligned 16 kHz audio crops and 16-frame face crops.
- `src/avemotion/train.py`, `scripts/run_v004.py`, `scripts/run_fixed_fusion.py` — independent speech/visual branches and fixed 60/40 linear vs. PoE pooling.

### 2. Calibrated & Dynamic Fusion Pipelines (Chapters 3–4)
- `scripts/run_checkpoint1_crema.py`, `scripts/crema_fusion_minimal.py`, `scripts/iemocap_minimal_pipeline.py` — speaker-disjoint inner-OOF calibration and joint fine-tuning.
- `scripts/cache_frozen_fusion_features.py`, `scripts/run_b1_marlin_pipeline.py`, `scripts/run_b2_colab_pipeline.py` — frozen out-of-fold caches, `MARLIN` (`B1`), and `MAE-DFER + DQ-CalPoE` (`B2`).
- `scripts/summarize_locked_5fold.py` — five-fold outer test aggregation.

### 3. Perturbation, Calibration, OOD Threshold & Cross-Corpus Benchmarks (Chapters 4 & 6)
- `scripts/run_mult_pooled.py`, `scripts/mult_pooled_validation_stress.py`, `scripts/mult_pooled_transfer.py` — pooled `MulT` comparator under clean, perturbed, and cross-corpus protocols.
- `scripts/expanded_fusion_validation_stress.py`, `scripts/fit_balanced_fusion_stress.py`, `scripts/score_balanced_fusion_stress.py` — matched six-head and three-seed (`2026–2028`) evaluations under 0 dB speech noise and same-speaker video substitution.
- `scripts/b2_validation_ood_intervention.py`, `scripts/b2_within_speaker_substitution.py`, `scripts/b2_audio_threshold_replay.py` — feature-deviation pathway zeroing, donor activation checks, and `5.6 -> 4.2` acoustic cutoff sensitivity replay.
- `scripts/meld_and_crosscorpus_pipeline.py` — four-class direct and transductive transfer (`CREMA-D`, `IEMOCAP`, `MELD-4`).

### 4. Controlled Attribution & Visual Audits (Chapter 5)
- `scripts/crema_interpretability_batch.py`, `scripts/avreplay_fixed_target.py`, `scripts/avreplay_random_target.py` — 250-ms gradient-ranked vs. amplitude-matched control muting/noise replay (`N = 1,460` CREMA-D fold-0 validation utterances), common-class control, random-window baseline, and clean-crop normalization checks.
- `scripts/xai_iemocap_and_robustness.py`, `scripts/crema_mae_occlusion.py`, `scripts/iemocap_visual_block_control.py` — `t^8` integrated gradients on IEMOCAP, YuNet facial region masking, and token-aligned four-frame block controls.

---

## Dataset and Weights Availability

Raw audio/video files from **CREMA-D**, **IEMOCAP**, and **MELD**, large pretrained checkpoints (`WavLM-Large`, `CLIP`, `MARLIN`, `MAE-DFER`), and intermediate `.pt`/`.npz` feature caches are excluded from version control due to dataset licensing and file size constraints. Obtain the datasets directly from their official distributors and run the preparation scripts above to regenerate manifests and caches.
