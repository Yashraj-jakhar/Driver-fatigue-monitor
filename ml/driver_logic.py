"""
Driver logic shared by the live demo and (later) the web backend.

Step 1  analyze_frame():  camera frame + MediaPipe landmarks -> numbers
                          (EAR, MAR, head pitch/yaw, eye-model answer)
Step 2  DriverMonitor:    numbers over time -> ALERT / DROWSY / DISTRACTED

All thresholds are in Config at the top, so they are easy to explain and change.
"""
from collections import deque
from dataclasses import dataclass

import cv2
import numpy as np

from eye_features import eye_features


@dataclass
class Config:
    ear_closed_below: float = 0.20   # EAR under this = eye closed (your open 0.27, closed 0.05)
    mar_yawn_above: float = 0.50     # MAR over this = mouth wide open (your yawn 0.70)
    pitch_down_deg: float = 12.0     # head tilted down more than this (frontal ~1, down ~22)
    yaw_away_deg: float = 30.0       # head turned sideways more than this
    eyes_closed_seconds: float = 2.0  # closed this long -> DROWSY
    yawn_seconds: float = 1.2        # mouth open this long -> DROWSY (yawn)
    distract_seconds: float = 2.0    # head down/away this long -> DISTRACTED
    grace_seconds: float = 0.3       # short glitches do not reset a timer
    smooth_seconds: float = 0.4      # majority vote over this much recent time
    crop_scale: float = 1.6          # eye crop size = eye width x this


LEFT_EYE = [362, 385, 387, 263, 373, 380]   # p1..p6 (p1, p4 are the corners)
RIGHT_EYE = [33, 160, 158, 133, 153, 144]

# a generic 3D face (x right, y up, z towards camera) used to estimate head angles
_MODEL_3D = np.array([
    (0.0, 0.0, 0.0),         # nose tip           (landmark 1)
    (0.0, -330.0, -65.0),    # chin               (landmark 152)
    (-225.0, 170.0, -135.0), # eye corner, image-left   (33 / 263)
    (225.0, 170.0, -135.0),  # eye corner, image-right
    (-150.0, -150.0, -125.0),# mouth corner, image-left (61 / 291)
    (150.0, -150.0, -125.0), # mouth corner, image-right
], dtype=np.float64)


def _pt(lm, i, w, h):
    return np.array([lm[i].x * w, lm[i].y * h])


def _dist(a, b):
    return float(np.linalg.norm(a - b))


def eye_points(lm, idxs, w, h):
    return np.array([[lm[i].x * w, lm[i].y * h] for i in idxs])


def ear_of(p):
    """Eye Aspect Ratio: eye height / eye width (drops towards 0 when the eye closes)."""
    return (_dist(p[1], p[5]) + _dist(p[2], p[4])) / (2.0 * _dist(p[0], p[3]))


def mar_of(lm, w, h):
    """Mouth Aspect Ratio: lip gap / mouth width (jumps when the mouth opens wide)."""
    return _dist(_pt(lm, 13, w, h), _pt(lm, 14, w, h)) / _dist(_pt(lm, 61, w, h), _pt(lm, 291, w, h))


def head_pose(lm, w, h):
    """Returns (pitch, yaw) in degrees. Pitch > 0 means the head is tilted DOWN."""
    a, b = _pt(lm, 33, w, h), _pt(lm, 263, w, h)
    ma, mb = _pt(lm, 61, w, h), _pt(lm, 291, w, h)
    if a[0] > b[0]:      # the image is mirrored: swap so "left" is the smaller x
        a, b = b, a
    if ma[0] > mb[0]:
        ma, mb = mb, ma
    img = np.array([_pt(lm, 1, w, h), _pt(lm, 152, w, h), a, b, ma, mb], dtype=np.float64)
    cam = np.array([[w, 0, w / 2], [0, w, h / 2], [0, 0, 1]], dtype=np.float64)
    ok, rvec, tvec = cv2.solvePnP(_MODEL_3D, img, cam, None, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        return 0.0, 0.0
    rmat, _ = cv2.Rodrigues(rvec)
    pitch, yaw, _roll = cv2.decomposeProjectionMatrix(np.hstack((rmat, tvec)))[6].flatten()
    if pitch > 90:
        pitch -= 180
    elif pitch < -90:
        pitch += 180
    return float(pitch), float(yaw)


def crop_eye(frame, p, scale):
    """Cut a square picture around one eye (eye + a little skin and eyebrow)."""
    h, w = frame.shape[:2]
    cx, cy = p.mean(axis=0)
    half = _dist(p[0], p[3]) * scale / 2
    x0, x1 = int(max(cx - half, 0)), int(min(cx + half, w))
    y0, y1 = int(max(cy - half, 0)), int(min(cy + half, h))
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return frame[y0:y1, x0:x1]


def analyze_frame(frame, lm, model=None, cfg=None):
    """One camera frame + MediaPipe landmarks -> a dict of numbers."""
    cfg = cfg or Config()
    h, w = frame.shape[:2]
    left, right = eye_points(lm, LEFT_EYE, w, h), eye_points(lm, RIGHT_EYE, w, h)
    pitch, yaw = head_pose(lm, w, h)

    crops = [crop_eye(frame, p, cfg.crop_scale) for p in (left, right)]
    model_closed = None                      # None = no model available
    if model is not None:
        votes = [int(model.predict(eye_features(c).reshape(1, -1))[0])
                 for c in crops if c is not None]
        model_closed = len(votes) > 0 and all(v == 1 for v in votes)

    return {
        "ear": (ear_of(left) + ear_of(right)) / 2.0,
        "mar": mar_of(lm, w, h),
        "pitch": pitch,
        "yaw": yaw,
        "model_closed": model_closed,
        "crops": crops,
    }


class Smoother:
    """True if most of the recent samples were True (removes flicker)."""
    def __init__(self, window):
        self.window, self.buf = window, deque()

    def update(self, value, now):
        self.buf.append((now, bool(value)))
        while self.buf and now - self.buf[0][0] > self.window:
            self.buf.popleft()
        return sum(v for _, v in self.buf) > len(self.buf) / 2


class Timer:
    """How long a condition has been continuously true (with a short grace period)."""
    def __init__(self, grace):
        self.grace, self.since, self.last = grace, None, 0.0

    def update(self, active, now):
        if active:
            if self.since is None:
                self.since = now
            self.last = now
        elif self.since is not None and now - self.last > self.grace:
            self.since = None
        return 0.0 if self.since is None else now - self.since

    def reset(self):
        self.since = None


class DriverMonitor:
    """Turns the numbers from analyze_frame() into a driver state over time.
    Use ONE monitor per driver/session (it remembers recent history)."""

    def __init__(self, cfg=None):
        self.cfg = c = cfg or Config()
        self.s_closed, self.s_down = Smoother(c.smooth_seconds), Smoother(c.smooth_seconds)
        self.s_away, self.s_yawn = Smoother(c.smooth_seconds), Smoother(c.smooth_seconds)
        self.t_closed, self.t_yawn = Timer(c.grace_seconds), Timer(c.grace_seconds)
        self.t_dist = Timer(c.grace_seconds)

    def no_face(self):
        for t in (self.t_closed, self.t_yawn, self.t_dist):
            t.reset()
        return {"state": "NO_FACE", "alarm": False, "reason": "no face found",
                "closed": False, "yawning": False, "head_down": False, "head_away": False,
                "t_closed": 0.0, "t_yawn": 0.0, "t_dist": 0.0}

    def update(self, f, now):
        c = self.cfg
        # eyes count as closed only if the EAR rule AND the trained model agree
        closed_raw = f["ear"] < c.ear_closed_below and f.get("model_closed") is not False
        closed = self.s_closed.update(closed_raw, now)
        down = self.s_down.update(f["pitch"] > c.pitch_down_deg, now)
        away = self.s_away.update(abs(f["yaw"]) > c.yaw_away_deg, now)
        yawn = self.s_yawn.update(f["mar"] > c.mar_yawn_above, now)

        # looking down makes the eyes LOOK closed to the camera, so ignore them then
        t_closed = self.t_closed.update(closed and not down, now)
        t_yawn = self.t_yawn.update(yawn, now)
        t_dist = self.t_dist.update(down or away, now)

        if t_closed >= c.eyes_closed_seconds:
            state, reason = "DROWSY", "eyes closed"
        elif t_yawn >= c.yawn_seconds:
            state, reason = "DROWSY", "yawning"
        elif t_dist >= c.distract_seconds:
            state, reason = "DISTRACTED", "head down" if down else "looking away"
        else:
            state, reason = "ALERT", ""
        return {"state": state, "alarm": state != "ALERT", "reason": reason,
                "closed": closed, "yawning": yawn, "head_down": down, "head_away": away,
                "t_closed": t_closed, "t_yawn": t_yawn, "t_dist": t_dist}
