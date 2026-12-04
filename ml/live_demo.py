"""
Live driver monitor on your webcam: ALERT / DROWSY / DISTRACTED + beep.

Run from the project folder (venv active):
    python ml/live_demo.py
Press 'q' to quit.
"""
import time
from pathlib import Path

import cv2
import joblib
import mediapipe as mp

from driver_logic import Config, DriverMonitor, analyze_frame

try:
    import winsound          # built into Windows (no install needed)
except ImportError:
    winsound = None

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "eye_model.joblib"

GREEN, RED, ORANGE, YELLOW = (0, 200, 0), (0, 0, 255), (0, 140, 255), (0, 255, 255)


def main():
    model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None
    if model is None:
        print("Eye model not found: using the EAR rule only.")
    cfg = Config()
    monitor = DriverMonitor(cfg)
    last_beep = 0.0

    cap = cv2.VideoCapture(0)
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
            now = time.time()
            result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if not result.multi_face_landmarks:
                out, f = monitor.no_face(), None
            else:
                f = analyze_frame(frame, result.multi_face_landmarks[0].landmark, model, cfg)
                out = monitor.update(f, now)

            # ---- draw ----
            colour = {"ALERT": GREEN, "DROWSY": RED, "DISTRACTED": ORANGE}.get(out["state"], YELLOW)
            label = out["state"] if not out["reason"] else f"{out['state']} ({out['reason']})"
            cv2.putText(frame, label, (20, 45), cv2.FONT_HERSHEY_SIMPLEX, 1.1, colour, 3)
            if f is not None:
                cv2.putText(frame, f"EAR {f['ear']:.2f}  MAR {f['mar']:.2f}  pitch {f['pitch']:.0f}  yaw {f['yaw']:.0f}",
                            (20, 80), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                mc = f["model_closed"]
                cv2.putText(frame, f"eye model: {'-' if mc is None else ('CLOSED' if mc else 'OPEN')}   "
                                   f"closed {out['t_closed']:.1f}s  yawn {out['t_yawn']:.1f}s  away {out['t_dist']:.1f}s",
                            (20, 108), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
                for i, c in enumerate(f["crops"]):       # what the eye model sees
                    if c is not None:
                        frame[10:90, w - 90 - i * 90:w - 10 - i * 90] = cv2.resize(c, (80, 80))
            if out["alarm"]:
                cv2.rectangle(frame, (0, 0), (w - 1, h - 1), colour, 8)
                if winsound and now - last_beep > 0.8:
                    winsound.Beep(1200 if out["state"] == "DROWSY" else 800, 200)
                    last_beep = now

            cv2.imshow("Driver monitor", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
