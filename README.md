# Dance Judge Sim

<img src="frontend/public/dancers.svg" alt="Three dancers in neon silhouette" width="320">

Upload a dance video and get measurements of the movement against the music. It was made to give a dance team's artistic director a second, consistent view of a performance, next to their own eye.

There are two parts:

- **The web app** follows one dancer and scores bounce and lock against the beat. It shows each frame as it is analyzed.
- **Team analysis** (early, command line only) finds every dancer on stage and measures togetherness: how many milliseconds apart they hit the same move.

## What to know before trusting a number

- **Use the web app for solo videos.** It follows one person per frame, and in a group it can jump between dancers, or to the audience. That inflates the bounce score.
- **The overall score is a fixed rule, not a trained judge:** 70% bounce + 30% lock. A ridge regression model is included, but with 9 scored videos it does no better than guessing the average, so the app doesn't use it.
- **It suits old-school hip-hop best.** The web app's scores only use shoulders, hips and knees, so most arm and foot detail is missed.
- **Cameras aren't neutral.** Back rows, hidden dancers and dark clothes on a dark stage are measured less well. Use individual numbers as a reason to rewatch, not to rank people.

## Set up

You need [Python 3.11](https://www.python.org/downloads/), [Node.js](https://nodejs.org/) 20.9 or newer, [ffmpeg](https://ffmpeg.org/download.html) on your PATH, and Redis running on port 6379. The commands below are for Windows PowerShell.

```powershell
cd backend
python -m pip install -r requirements.txt

cd ../frontend
npm install
```

## Run the web app

Use three terminals, each starting from the project folder.

```powershell
# 1. API
cd backend
python -m uvicorn src.main:app --port 8000
```

```powershell
# 2. Worker, which does the analysis
cd backend
python -m celery -A src.worker worker --pool=solo --loglevel=info
```

```powershell
# 3. Website
cd frontend
npm run dev
```

Open http://localhost:3000 and upload an MP4 that has sound. The API and worker can take a minute to start.

Long or 4K videos are slow: a five-minute 4K video took about 11 minutes on a laptop. Trimming or shrinking the video first helps.

### If something goes wrong

| What you see | What to do |
|---|---|
| "Waiting for the worker to start" doesn't go away | Check that terminal 2 and Redis are running. |
| "Lost contact with the backend" | Check terminal 1. Open the site as `localhost:3000`; the API refuses other addresses and ports. |
| The website shows a manifest or JSON error | Stop terminal 3, delete `frontend/.next`, and start it again. |
| Backend changes have no effect | Restart terminals 1 and 2. They don't reload by themselves. |

## Measure a team's togetherness

This needs a computer with Intel graphics. Keep its packages separate from the web app's:

```powershell
cd backend
python -m venv .venv-team
.venv-team\Scripts\python -m pip install -r requirements-team.txt
```

Describe the dance floor once per camera position, in a file such as `stage.json`. `floor` is an outline in pixels of a `width` x `height` picture. Only people whose feet are inside it count, which keeps most of the audience out.

```json
{
  "width": 1920,
  "height": 1080,
  "floor": [[430, 385], [1590, 375], [1840, 850], [0, 850], [0, 720]]
}
```

Then find the dancers, and measure them:

```powershell
.venv-team\Scripts\python src/track_team.py video.mp4 dancers.npz --stage stage.json
.venv-team\Scripts\python src/team_sync.py dancers.npz togetherness.json
```

The first step takes about 25 minutes for a five-minute video. Add `--start 60 --seconds 30` to try a short section. The tracking model downloads the first time.

**Reading the result.** The video is measured in 4-second windows. `spread_ms` is how far dancers typically are from the group's timing, so lower is tighter. `matched` is how many dancers were doing the same move, and windows with fewer than 4 are skipped. A ripple or canon that is meant to be staggered will look like a loose section.

Check the measurement against made-up dancers whose timing is known:

```powershell
.venv-team\Scripts\python tests/test_team_sync.py
```

## Train the score model

Run these from `backend`:

1. `python src/collect_data.py` downloads practice videos into `data/raw`.
2. `python src/build_dataset.py` measures them and writes `data/labels.csv`. Add `--reextract` to redo the pose tracking.
3. Fill in the `human_score` column (0-100) by hand. Rebuilding keeps your scores.
4. `python src/train_model.py` trains the model and prints its error next to the error from guessing the average. The app only uses a model that beats guessing.

## Where things are

```
backend/src/
  main.py            API: uploads and results
  worker.py          Background job that analyzes a video
  extract_pose.py    Finds one dancer's joints in each frame
  analyze_beats.py   Finds the beat and scores bounce and lock
  track_team.py      Finds every dancer on stage
  team_sync.py       Measures togetherness
frontend/app/
  page.tsx           The page
  Scanner.tsx        Live view and progress bar
```

Uploaded videos stay on your computer in `backend/uploads`, which git ignores for new files. See [CHANGELOG.md](CHANGELOG.md) for how the scoring has changed.

## Credits

- The dancers are adapted from [Disco Dancers](https://commons.wikimedia.org/wiki/File:Disco_Dancers.svg) by eeyrsja (CC0).
- Pose tracking uses [MediaPipe](https://github.com/google-ai-edge/mediapipe) in the web app and [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) in the team analysis. Ultralytics is licensed under AGPL-3.0, which matters if you share or host this project.
