"""
Step 1: Webcam -> MediaPipe Face Mesh -> live EAR / MAR on screen.
Press 'q' to quit.
"""
import cv2
import numpy as np
import mediapipe as mp

mp_face_mesh = mp.solutions.face_mesh

# MediaPipe Face Mesh landmark indices
LEFT_EYE = [362, 385, 387, 263, 373, 380]    # p1..p6
RIGHT_EYE = [33, 160, 158, 133, 153, 144]    # p1..p6
MOUTH = [61, 291, 13, 14, 78, 308, 81, 178]  # corners + inner lips


def dist(a, b):
    return np.linalg.norm(a - b)


def eye_aspect_ratio(pts):
    # pts = [p1, p2, p3, p4, p5, p6]
    vertical = dist(pts[1], pts[5]) + dist(pts[2], pts[4])
    horizontal = 2.0 * dist(pts[0], pts[3])
    return vertical / horizontal


def mouth_aspect_ratio(lm):
    # lm indices: 61 left corner, 291 right corner, 13 upper lip, 14 lower lip
    left, right, top, bottom = lm[61], lm[291], lm[13], lm[14]
    return dist(top, bottom) / dist(left, right)


def get_points(landmarks, idxs, w, h):
    return np.array([[landmarks[i].x * w, landmarks[i].y * h] for i in idxs])


def main():
    cap = cv2.VideoCapture(0)
    with mp_face_mesh.FaceMesh(
        max_num_faces=1,
        refine_landmarks=True,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as face_mesh:
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            result = face_mesh.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

            if result.multi_face_landmarks:
                lms = result.multi_face_landmarks[0].landmark
                left = get_points(lms, LEFT_EYE, w, h)
                right = get_points(lms, RIGHT_EYE, w, h)
                ear = (eye_aspect_ratio(left) + eye_aspect_ratio(right)) / 2.0

                pts = {i: np.array([lms[i].x * w, lms[i].y * h]) for i in (61, 291, 13, 14)}
                mar = mouth_aspect_ratio(pts)

                for p in np.vstack([left, right]).astype(int):
                    cv2.circle(frame, tuple(p), 2, (0, 255, 0), -1)

                cv2.putText(frame, f"EAR: {ear:.2f}", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
                cv2.putText(frame, f"MAR: {mar:.2f}", (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            else:
                cv2.putText(frame, "No face detected", (20, 40),
                            cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            cv2.imshow("Driver Monitor - Step 1", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
