"""
FastAPI backend for the Driver Fatigue & Distraction Monitor.

Flow:  browser camera -> small JPEG every ~150 ms -> POST /api/analyze
       -> MediaPipe + eye model + driver logic -> JSON {state, EAR, MAR, ...}
Alerts (DROWSY / DISTRACTED) are saved in a SQLite database for the History page.

Run locally:   uvicorn backend.app:app --port 8000
"""
import logging
import os
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import sqlite3

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "ml"))          # so we can import the shared ML code

import cv2
import joblib
import mediapipe as mp
import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from driver_logic import Config, DriverMonitor, analyze_frame
from eye_features import eye_features

log = logging.getLogger("driver")
logging.basicConfig(level=logging.INFO)

app = FastAPI(title="Driver Fatigue & Distraction Monitor")


def _now():
    return time.time()


# ------------------------------------------------------------------ ML objects
MODEL_PATH = ROOT / "models" / "eye_model.joblib"


def load_eye_model():
    """Load the trained eye model. If it cannot be used, return None (EAR rule only)."""
    if not MODEL_PATH.exists():
        log.warning("Eye model file not found: using the EAR rule only.")
        return None
    try:
        m = joblib.load(MODEL_PATH)
        m.predict(eye_features(np.zeros((32, 32), np.uint8)).reshape(1, -1))  # smoke test
        log.info("Eye model loaded.")
        return m
    except Exception as e:  # e.g. library version mismatch
        log.warning("Eye model could not be used (%s): using the EAR rule only.", e)
        return None


eye_model = load_eye_model()
face_mesh = mp.solutions.face_mesh.FaceMesh(
    static_image_mode=True, max_num_faces=1, refine_landmarks=True,
    min_detection_confidence=0.5)
mesh_lock = threading.Lock()                   # FaceMesh is not thread-safe


def web_config():
    # the browser sends only a few frames per second, so use longer smoothing/grace
    return Config(smooth_seconds=0.8, grace_seconds=0.7)


# -------------------------------------------------------------------- database
DB_PATH = Path(os.environ.get("DB_PATH", ROOT / "data" / "driver.db"))
db_lock = threading.Lock()


def init_db():
    global DB_PATH
    try:
        DB_PATH.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    except (OSError, sqlite3.Error):
        DB_PATH = Path("/tmp/driver.db")
        conn = sqlite3.connect(str(DB_PATH), check_same_thread=False)
    conn.execute("""CREATE TABLE IF NOT EXISTS events (
        id INTEGER PRIMARY KEY AUTOINCREMENT, ts REAL, session TEXT, state TEXT,
        reason TEXT, ear REAL, mar REAL, pitch REAL, yaw REAL)""")
    conn.commit()
    log.info("Database: %s", DB_PATH)
    return conn


db = init_db()

# -------------------------------------------------------------------- sessions
sessions = {}          # id -> {"monitor": DriverMonitor, "last_state": str, "last_seen": float}
SESSION_TTL = 600      # forget a session after 10 idle minutes


def cleanup_sessions():
    now = _now()
    for sid in [s for s, v in sessions.items() if now - v["last_seen"] > SESSION_TTL]:
        sessions.pop(sid, None)


def log_event(sid, state, reason, f):
    with db_lock:
        db.execute("INSERT INTO events (ts, session, state, reason, ear, mar, pitch, yaw) "
                   "VALUES (?,?,?,?,?,?,?,?)",
                   (_now(), sid, state, reason, f["ear"], f["mar"], f["pitch"], f["yaw"]))
        db.commit()


def process(sid, frame):
    """Runs in a worker thread: frame -> result dict."""
    t0 = time.perf_counter()
    sess = sessions[sid]
    now = _now()
    sess["last_seen"] = now
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    with mesh_lock:
        res = face_mesh.process(rgb)

    if not res.multi_face_landmarks:
        out = sess["monitor"].no_face()
        out.update(face=False, ear=None, mar=None, pitch=None, yaw=None, model_closed=None)
    else:
        f = analyze_frame(frame, res.multi_face_landmarks[0].landmark, eye_model, sess["monitor"].cfg)
        out = sess["monitor"].update(f, now)
        out.update(face=True, ear=round(f["ear"], 3), mar=round(f["mar"], 3),
                   pitch=round(f["pitch"], 1), yaw=round(f["yaw"], 1),
                   model_closed=f["model_closed"])
        # save one event each time a new alarm starts (not one per frame)
        if out["alarm"] and sess["last_state"] != out["state"]:
            log_event(sid, out["state"], out["reason"], f)
    sess["last_state"] = out["state"]
    for k in ("closed", "yawning", "head_down", "head_away", "alarm"):
        out[k] = bool(out[k])
    for k in ("t_closed", "t_yawn", "t_dist"):
        out[k] = round(float(out[k]), 2)
    out["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
    return out


# ------------------------------------------------------------------------ API
@app.get("/")
def index():
    return FileResponse(ROOT / "frontend" / "index.html", media_type="text/html")


@app.get("/api/health")
def health():
    return {"ok": True, "eye_model": eye_model is not None, "db": str(DB_PATH),
            "active_sessions": len(sessions)}


@app.post("/api/session")
def new_session():
    cleanup_sessions()
    sid = uuid.uuid4().hex[:12]
    sessions[sid] = {"monitor": DriverMonitor(web_config()), "last_state": "ALERT",
                     "last_seen": _now()}
    return {"session": sid}


@app.post("/api/analyze")
async def analyze(request: Request, session: str):
    if session not in sessions:
        raise HTTPException(404, "unknown session")
    body = await request.body()
    frame = cv2.imdecode(np.frombuffer(body, np.uint8), cv2.IMREAD_COLOR) if body else None
    if frame is None:
        raise HTTPException(400, "body must be a JPEG/PNG image")
    return await run_in_threadpool(process, session, frame)


@app.get("/api/events")
def events(limit: int = 30):
    limit = max(1, min(limit, 200))
    with db_lock:
        rows = db.execute("SELECT ts, session, state, reason, ear, mar, pitch, yaw "
                          "FROM events ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    return [{"time": datetime.fromtimestamp(r[0], timezone.utc).isoformat(), "session": r[1],
             "state": r[2], "reason": r[3], "ear": r[4], "mar": r[5], "pitch": r[6], "yaw": r[7]}
            for r in rows]


@app.get("/api/stats")
def stats():
    with db_lock:
        total = db.execute("SELECT COUNT(*) FROM events").fetchone()[0]
        by_reason = db.execute("SELECT state, reason, COUNT(*) FROM events "
                               "GROUP BY state, reason ORDER BY COUNT(*) DESC").fetchall()
        last_day = db.execute("SELECT COUNT(*) FROM events WHERE ts > ?",
                              (_now() - 86400,)).fetchone()[0]
    return {"total": total, "last_24h": last_day,
            "drowsy": sum(r[2] for r in by_reason if r[0] == "DROWSY"),
            "distracted": sum(r[2] for r in by_reason if r[0] == "DISTRACTED"),
            "by_reason": [{"state": r[0], "reason": r[1], "count": r[2]} for r in by_reason]}


@app.post("/api/events/clear")
def clear_events():
    with db_lock:
        db.execute("DELETE FROM events")
        db.commit()
    return {"cleared": True}
