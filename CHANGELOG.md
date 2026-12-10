# Changelog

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
