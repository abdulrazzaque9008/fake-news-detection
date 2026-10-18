# Deployment Guide

The web app is a single **Streamlit** application: the user interface (`app.py`, `ui/`) and the
machine-learning code (`src/`) run in the same Python process. There is no separate REST API,
no JavaScript frontend and no database, so there is no API URL, CORS or database to configure.

| What | Where it comes from at runtime |
|---|---|
| Trained models | `models/logistic_regression.pkl`, `naive_bayes.pkl`, `svm.pkl` (committed, ~10 MB) |
| Charts and tables | CSV/JSON files in `results/` (committed) |
| Training dataset | **not needed** by the running app |
| Secrets / environment variables | **none needed** |
| Health check | built into Streamlit: `GET /_stcore/health` → `ok` |

Requirements: Python **3.12 or 3.13** and the exact versions in `requirements.txt`
(the saved models must be loaded with scikit-learn 1.9.1, the version that created them).
Memory: about 300-400 MB with all three models loaded.

---

## Option A (recommended): Streamlit Community Cloud - free, deploys from GitHub

1. Open **https://share.streamlit.io** and click **Continue with GitHub**. Sign in as
   `abdulrazzaque9008` and authorise Streamlit.
2. The repository is **private**: when Streamlit asks for access to private repositories,
   allow it (Settings → Linked accounts → GitHub, if it does not ask automatically).
3. Click **Create app** → **Deploy a public app from GitHub**.
4. Fill in:
   - **Repository:** `abdulrazzaque9008/fake-news-detection`
   - **Branch:** `main`
   - **Main file path:** `app.py`
   - **App URL:** choose a name, e.g. `fake-news-detection-ml` → `https://fake-news-detection-ml.streamlit.app`
5. Click **Advanced settings** → **Python version: 3.12** → Save. Leave **Secrets** empty.
6. Click **Deploy**. The first build takes about 3-5 minutes (installing the packages).
7. Test: open the URL, go to **Fake News Prediction**, choose *Example 2*, click
   **Analyze Article** → the result card should show **POTENTIALLY FAKE**.

**Updates:** every push to `main` redeploys the app automatically. If a deploy fails, open the
app's **Manage app** panel (bottom right) to see the build and server logs. Free apps go to sleep
after a period without visitors; the first visitor then wakes them (about 30 s).

---

## Option B: Hugging Face Spaces (Docker) - free, 16 GB RAM

Uses the `Dockerfile` in this repository (Python 3.12, port 7860, health check, non-root user).

1. Sign up / log in at **https://huggingface.co** and create an **access token** with *write*
   permission (Settings → Access Tokens).
2. **New Space** → name e.g. `fake-news-detection` → **SDK: Docker** → **Blank** → visibility
   **Public** → **Create Space**.
3. Push the app to the Space (Git Bash or PowerShell, from `D:\ML FAKE NEWS`). The dataset is
   not copied: Hugging Face rejects files over 10 MB without Git LFS, and the app does not need it.
   ```bash
   git clone https://huggingface.co/spaces/<your-hf-username>/fake-news-detection hf-space
   cd hf-space
   # copy the app (not the dataset, docs or .git) into the Space
   cp -r ../app.py ../requirements.txt ../Dockerfile ../.dockerignore ../.streamlit ../ui ../src ../models ../results .
   ```
4. Edit `README.md` **inside the Space folder** so it starts with this header (Hugging Face reads
   the Space settings from it):
   ```yaml
   ---
   title: Fake News Detection
   emoji: 📰
   colorFrom: indigo
   colorTo: blue
   sdk: docker
   app_port: 7860
   ---
   ```
5. Commit and push (use your HF username and the access token as password):
   ```bash
   git add .
   git commit -m "Deploy Fake News Detection app"
   git push
   ```
6. The Space builds the Docker image (about 3-5 minutes) and runs at
   `https://<your-hf-username>-fake-news-detection.hf.space`.

**Updates:** repeat steps 3 and 5 after changing the project.

---

## Run the production setup locally

```bash
docker build -t fake-news-app .
docker run -p 7860:7860 fake-news-app
# open http://localhost:7860   (health: http://localhost:7860/_stcore/health)
```

## Why not Vercel / Render?

* **Vercel** runs static sites and short serverless functions. Streamlit needs a long-running
  Python server with a WebSocket connection, so it cannot run there; using Vercel would mean
  rewriting the whole interface in JavaScript plus a separate API.
* **Render**'s free tier has 512 MB RAM; the app needs ~300-400 MB plus Streamlit's overhead,
  which leaves no safety margin. (The `Dockerfile` works on Render's paid plans: it reads `$PORT`.)

## Retraining and redeploying

If you retrain the models (`python src/train_all_models.py`), commit the new
`models/*.pkl` and `results/` files and push to `main`. If your scikit-learn version differs from
the one pinned in `requirements.txt`, update the pin to your version before pushing, otherwise the
server cannot load the new models.
