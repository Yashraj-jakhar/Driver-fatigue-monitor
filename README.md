---
title: Driver Fatigue Monitor
emoji: 🚗
colorFrom: blue
colorTo: red
sdk: docker
app_port: 7860
pinned: false
---

# Driver Fatigue & Distraction Safety Monitor

A full-stack web app that watches the driver through a webcam and raises an alarm when it detects **drowsiness** or **distraction**.

## How it works
1. The **browser** opens the camera and sends a small JPEG frame a few times per second.
2. The **FastAPI backend** runs MediaPipe Face Mesh on each frame and computes:
   - **EAR** (Eye Aspect Ratio): eye height / eye width, drops when the eyes close
   - **MAR** (Mouth Aspect Ratio): rises when the mouth opens wide (yawn)
   - **Head pitch / yaw**: head tilted down or turned sideways
   - **Eye-state model**: an SVM trained on eye images (HOG features) says open or closed
3. A small **state machine** turns these numbers into a state over time:
   - **DROWSY**: eyes closed for about 2 s (EAR rule and model must agree), or a yawn of about 1.2 s
   - **DISTRACTED**: head down or turned away for about 2 s (looking down also makes eyes look closed, so closed-eye time is ignored then)
   - **ALERT**: otherwise
4. Alarms play a beep in the browser and are saved in a **SQLite** database, shown on the **Alert history** page.

## Results
- Eye-state model (SVM + HOG, Kaggle yawn-eye dataset, held-out test set): **97.2 % accuracy**, closed-eye recall 0.972, about 0.5 ms per prediction.
- Yawn: MAR is about 0.02 without a yawn and 0.65 to 0.70 during one (dataset images and live camera agree).
- Head pose: about 1 degree facing the camera and about 22 degrees with the head down (measured on live camera frames).

## Project structure
```
ml/         eye features, model training, shared driver logic, local live demo
backend/    FastAPI app (frames in, driver state out, SQLite log)
frontend/   single web page (camera, live status, alert history)
models/     trained eye model (eye_model.joblib)
data/       datasets (not uploaded to Git)
docs/       report material (confusion matrix)
```

## Tech stack
Python, OpenCV, MediaPipe, scikit-learn, scikit-image, FastAPI, SQLite, HTML/JavaScript, Docker, Hugging Face Spaces.

## Run locally
```
python -m venv venv
venv\Scripts\activate
python -m pip install -r requirements-server.txt
python -m uvicorn backend.app:app --port 8000
```
Open http://localhost:8000 and allow the camera.

Local desktop demo (no browser): `python ml/live_demo.py`.
Retrain the eye model: `python ml/train_eye_model.py` (needs the dataset in `data/raw_clips/dataset_new`).

## Datasets
- Yawn-Eye dataset (Kaggle, serenaraju/yawn-eye-dataset-new): open/closed eye crops and yawn/no-yawn driver images.

## Limitations
- Image-only datasets, so the eye model is frame-based and time logic is applied in the app.
- Sunglasses hide the eyes; very dark rooms reduce landmark accuracy.
- Distraction is rule-based (head pose), not a trained model.
- Free-tier hosting stores the alert history only until the app restarts.
