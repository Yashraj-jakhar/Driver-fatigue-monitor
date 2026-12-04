"""
Dataset check: runs MediaPipe Face Mesh on images and reports, per class folder,
how many faces were detected and the average EAR / MAR.

Usage (from the project folder, venv active):
    python ml/check_dataset.py "data/raw_clips/yawn-eye-dataset"
    python ml/check_dataset.py "data/raw_clips/statefarm/imgs/train" --max 100

Works on any folder where images sit inside class folders
(e.g. .../train/Closed/xxx.jpg, .../train/yawn/yyy.jpg).
Folders with the same name (train/Closed and test/Closed) are merged.
"""
import argparse
import os
import random
from collections import defaultdict

import cv2
import numpy as np
import mediapipe as mp

LEFT_EYE = [362, 385, 387, 263, 373, 380]
RIGHT_EYE = [33, 160, 158, 133, 153, 144]
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")


def dist(a, b):
    return np.linalg.norm(a - b)


def ear(pts):
    return (dist(pts[1], pts[5]) + dist(pts[2], pts[4])) / (2.0 * dist(pts[0], pts[3]))


def pts_of(lms, idxs, w, h):
    return np.array([[lms[i].x * w, lms[i].y * h] for i in idxs])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("root", help="dataset folder")
    parser.add_argument("--max", type=int, default=200, help="max images per class")
    args = parser.parse_args()

    # group image paths by class folder name
    groups = defaultdict(list)
    for dirpath, _, files in os.walk(args.root):
        for f in files:
            if f.lower().endswith(IMG_EXT):
                groups[os.path.basename(dirpath)].append(os.path.join(dirpath, f))

    if not groups:
        print("No images found. Check the folder path.")
        return

    random.seed(42)
    print(f"{'class':<18}{'checked':>8}{'face found':>12}{'rate':>8}{'avg EAR':>10}{'avg MAR':>10}")
    print("-" * 66)

    with mp.solutions.face_mesh.FaceMesh(
        static_image_mode=True, max_num_faces=1, refine_landmarks=True,
        min_detection_confidence=0.5,
    ) as face_mesh:
        for cls in sorted(groups):
            paths = groups[cls]
            random.shuffle(paths)
            paths = paths[: args.max]
            found, ears, mars = 0, [], []
            for p in paths:
                img = cv2.imread(p)
                if img is None:
                    continue
                h, w = img.shape[:2]
                res = face_mesh.process(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
                if not res.multi_face_landmarks:
                    continue
                found += 1
                lms = res.multi_face_landmarks[0].landmark
                e = (ear(pts_of(lms, LEFT_EYE, w, h)) + ear(pts_of(lms, RIGHT_EYE, w, h))) / 2
                top, bottom = np.array([lms[13].x * w, lms[13].y * h]), np.array([lms[14].x * w, lms[14].y * h])
                left, right = np.array([lms[61].x * w, lms[61].y * h]), np.array([lms[291].x * w, lms[291].y * h])
                m = dist(top, bottom) / dist(left, right)
                ears.append(e)
                mars.append(m)
            n = len(paths)
            rate = f"{100 * found / n:.0f}%" if n else "-"
            a_e = f"{np.mean(ears):.3f}" if ears else "-"
            a_m = f"{np.mean(mars):.3f}" if mars else "-"
            print(f"{cls:<18}{n:>8}{found:>12}{rate:>8}{a_e:>10}{a_m:>10}")


if __name__ == "__main__":
    main()
