"""
Live test of the trained eye model on your webcam.

MediaPipe finds your eyes -> we cut out each eye -> the trained model says
OPEN or CLOSED. The EAR rule is shown next to it so you can compare the two.

Run from the project folder (venv active):
    python ml/test_eye_live.py
Press 'q' to quit.
"""
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import mediapipe as mp

from eye_features import eye_features

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "eye_model.joblib"

# ---- settings you can change ----
EYES_CLOSED_SECONDS = 2.0   # eyes closed this long -> DROWSY alert
EAR_CLOSED_BELOW = 0.20     # EAR rule: below this means closed (from your own readings)
CROP_SCALE = 1.6            # size of the eye crop = eye width x this number
GRACE_SECONDS = 0.3         # a short "open" glitch does not reset the timer
# ---------------------------------

LEFT_EYE = [362, 385, 387, 263, 373, 380]   # p1..p6 (p1 and p4 are the corners)
RIGHT_EYE = [33, 160, 158, 133, 153, 144]


def dist(a, b):
    return float(np.linalg.norm(a - b))


def eye_points(landmarks, idxs, w, h):
    return np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in idxs])


def ear_of(p):
    return (dist(p[1], p[5]) + dist(p[2], p[4])) / (2.0 * dist(p[0], p[3]))


def crop_eye(frame, p):
    """Cut a square picture around one eye (eye + a little skin and eyebrow)."""
    h, w = frame.shape[:2]
    cx, cy = p.mean(axis=0)
    side = dist(p[0], p[3]) * CROP_SCALE
    half = side / 2
    x0, x1 = int(max(cx - half, 0)), int(min(cx + half, w))
    y0, y1 = int(max(cy - half, 0)), int(min(cy + half, h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return frame[y0:y1, x0:x1]


def main():
    if not MODEL_PATH.exists():
        raise SystemExit("Model not found. Run: python ml/train_eye_model.py first.")
    model = joblib.load(MODEL_PATH)

    cap = cv2.VideoCapture(0)
    closed_since, last_closed = None, 0.0

    with mp.solutions.face_mesh.FaceMesh(
        max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5, min_tracking_confidence=0.5,
    ) as face_mesh:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            now = time.time()

            if not result.multi_face_landmarks:
                closed_since = None
                cv2.putText(frame, "No face detected", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            else:
                lms = result.multi_face_landmarks[0].landmark
                pts = [eye_points(lms, LEFT_EYE, w, h), eye_points(lms, RIGHT_EYE, w, h)]

                # --- the trained model, on both eye crops ---
                crops = [crop_eye(frame, p) for p in pts]
                votes = [int(model.predict(eye_features(c).reshape(1, -1))[0])
                         for c in crops if c is not None]
                model_closed = len(votes) > 0 and all(v == 1 for v in votes)

                # --- the EAR rule ---
                ear = (ear_of(pts[0]) + ear_of(pts[1])) / 2.0
                rule_closed = ear < EAR_CLOSED_BELOW

                # --- final decision: the model AND the EAR rule must agree ---
                # (looking down can fool the model alone, and EAR alone can miss
                #  closed eyes in odd lighting; together they are more reliable)
                final_closed = model_closed and rule_closed

                # --- timer: how long have the eyes been closed (final decision)? ---
                if final_closed:
                    if closed_since is None:
                        closed_since = now
                    last_closed = now
                elif closed_since is not None and now - last_closed > GRACE_SECONDS:
                    closed_since = None
                elapsed = (now - closed_since) if closed_since else 0.0

                # --- draw the results ---
                green, red = (0, 255, 0), (0, 0, 255)
                cv2.putText(frame, f"Model: {'CLOSED' if model_closed else 'OPEN'}",
                            (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1,
                            red if model_closed else green, 2)
                cv2.putText(frame, f"EAR {ear:.2f}: {'CLOSED' if rule_closed else 'OPEN'}",
                            (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                            red if rule_closed else green, 2)
                cv2.putText(frame, f"Closed for: {elapsed:.1f}s (both agree)", (20, 115),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                if elapsed >= EYES_CLOSED_SECONDS:
                    cv2.rectangle(frame, (0, 0), (w - 1, h - 1), red, 8)
                    cv2.putText(frame, "DROWSY!", (w // 2 - 90, h - 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.5, red, 4)

                # show what the model actually sees (the two eye crops)
                for i, c in enumerate(crops):
                    if c is not None:
                        thumb = cv2.resize(c, (80, 80))
                        frame[10:90, w - 90 - i * 90:w - 10 - i * 90] = thumb

            cv2.imshow("Eye model live test", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
