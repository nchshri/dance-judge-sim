# Changelog

## 2026-12-10: Fix beat alignment always coming out as 0

### Problem
`beat_alignment` was exactly 0 for 7 of 17 videos, and it correlated negatively with the human scores. The peak-phase measure was close to chance for almost every video, and its chance correction then rounded it down to 0. One tight cluster of phases across the whole clip gets broken by camera cuts, pose jumps between dancers, sections with no dancing, and slow drift in the beat grid. Audio/video sync was checked and is fine.

### `backend/src/analyze_beats.py`
- `beat_alignment` now uses whole-body speed as a continuous signal and measures, in 8-beat windows, how much of it repeats with the beat or half-beat. It compares that with the same measure on beat grids 7–20% off tempo. The value is log₂ of that ratio: 0 = no better than chance, positive = movement follows the beat.
- Test without labels: run each video against its own song's beats and against other videos' beats. The new measure separates them better (AUC 0.73 vs 0.65), and it no longer gives exact zeros.
- `movement_peaks` is replaced by `alignment_windows` (number of 8-beat windows used). Clips with only a few windows give noisy values.

### `backend/src/build_dataset.py`
- Writes `alignment_windows` instead of `movement_peaks`.

### Still to do
- Rebuild `labels.csv` and retrain once the new labels are in. The saved model was trained on the old `beat_alignment` values.
- The landmark files only have shoulders, hips and knees. Adding wrists, elbows, ankles and head in `extract_pose.py`, then re-extracting, would probably help most, since popping and locking hits are mostly arm moves.

## 2026-12-10: Rework beat analysis features and make model training more reliable

### `backend/src/analyze_beats.py`
- Each detected pose is placed at its real frame number, and the actual fps is read from the video instead of assuming 30. Beats now match the right frames even when the pose detector skips frames.
- Joints are measured in pixels, and features are scaled by torso length, so scores don't depend on how far the dancer is from the camera.
- The lock (freeze) threshold is in deg/s², so it means the same thing at any frame rate.
- Bounce takes the sample nearest each beat, within 50 ms.
- New `beat_alignment` feature: how consistently the peaks in movement speed land on the beat or half-beat grid. It is corrected so that short clips don't score high by chance.
- Raw uncapped features (`bounce_std`, `freeze_ratio`, `beat_alignment`) are kept for the model, separate from the capped 0–100 display scores.
- The rule-based score is used if the saved model expects other features, or if it doesn't beat guessing the mean in cross-validation.

### `backend/src/build_dataset.py`
- Hand-entered `human_score` values are kept across rebuilds. The CSV is not written if a labeled video failed.
- Pose extraction is skipped when landmarks already exist. Pass `--reextract` to force it.
- The new feature columns are written. Videos are processed in sorted order.

### `backend/src/train_model.py`
- Trains only on labeled rows, using the raw dance features. Tempo and beat count are dropped because they describe the song and the clip length, not the dancing.
- The scaler is fitted inside a pipeline, so leave-one-out CV doesn't leak.
- Reports a mean-guess baseline MAE and the Spearman correlation, and saves the CV metrics in the model bundle.

### Data and model
- Regenerated `backend/data/labels.csv` (now 17 videos) and `backend/models/score_regressor.pkl`.
