# Deploy steps (Hugging Face Spaces, free)

## 1. Put the project on GitHub (from the project folder, in Command Prompt)
```
git init
git add .
git commit -m "Full-stack driver fatigue monitor: ML, FastAPI backend, web frontend"
git branch -M main
git remote add origin https://github.com/Yashraj-jakhar/Driver-fatigue-monitor.git
git push -u origin main
```
Check on GitHub that `models/eye_model.joblib` is there. `venv/` and the big datasets are ignored on purpose.

## 2. Create the Space
1. Sign up at huggingface.co (free) and click **New Space**.
2. Name: `driver-fatigue-monitor`, **SDK: Docker** (Blank), **Public**, hardware **CPU basic (free)**, then **Create Space**.

## 3. Upload the files to the Space
Open the Space, **Files** tab, **Add file**, **Upload files**. Drag in:
`Dockerfile`, `requirements-server.txt`, `README.md`, and the folders `backend`, `frontend`, `ml`, `models`.
Then click **Commit changes to main**. The README already has the settings block the Space needs at its top.

## 4. Wait for the build (about 3 to 8 minutes)
Watch the **Logs** tab. When it says **Running**, open the app with its direct address:
`https://YOUR-HF-USERNAME-driver-fatigue-monitor.hf.space`
(In the Space page: three dots menu, **Embed this Space**, **Direct URL**.)

## 5. Check it
- Open `.../api/health`. It should show `"ok": true` and `"eye_model": true`.
  If `eye_model` is `false`, the app still works with the EAR rule, but the trained model could not load (library version mismatch). Send me the output of `python -m pip freeze` from your venv and I will pin the versions.
- Open the main page, click **Start camera**, allow the camera, and test: normal, eyes closed 3 s, yawn, head down, head turned.
- Open the **Alert history** tab to see the saved alerts.

## Notes
- Free Spaces go to sleep after a long time without visitors. Open the link a few minutes before presenting.
- Alert history is kept on temporary disk, so it resets when the Space restarts.
- Record a short backup video of the working link before the presentation.
