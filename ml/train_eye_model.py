"""
Train a small open/closed eye classifier on the eye-crop images.

Run from the project folder (venv active):
    python ml/train_eye_model.py

Reads:   data/raw_clips/dataset_new/{train,test}/{Open,Closed}
Writes:  models/eye_model.joblib            (the trained model)
         docs/eye_confusion_matrix.png      (picture for your report)
"""
import argparse
import time
from pathlib import Path

import cv2
import joblib
import numpy as np
import matplotlib

matplotlib.use("Agg")  # draw to a file, no window needed
import matplotlib.pyplot as plt
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score,
                             classification_report, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from eye_features import eye_features

ROOT = Path(__file__).resolve().parent.parent
IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp")
CLASSES = ["Open", "Closed"]  # label 0 = Open, label 1 = Closed


def find_dir(parent, name):
    """Find a sub-folder by name, ignoring upper/lower case."""
    for d in parent.iterdir():
        if d.is_dir() and d.name.lower() == name.lower():
            return d
    return None


def load_split(split_dir, mirror=False):
    """Load all Open/Closed images in one split folder -> (features, labels)."""
    X, y, skipped = [], [], 0
    for label, cls in enumerate(CLASSES):
        cls_dir = find_dir(split_dir, cls)
        if cls_dir is None:
            raise SystemExit(f"Folder '{cls}' not found inside {split_dir}")
        for p in sorted(cls_dir.iterdir()):
            if p.suffix.lower() not in IMG_EXT:
                continue
            img = cv2.imread(str(p))
            if img is None:
                skipped += 1
                continue
            X.append(eye_features(img))
            y.append(label)
            if mirror:  # a flipped left eye looks like a right eye: free extra data
                X.append(eye_features(cv2.flip(img, 1)))
                y.append(label)
    print(f"  loaded {len(y)} samples from {split_dir.name} "
          f"({skipped} unreadable skipped)")
    return np.array(X), np.array(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "raw_clips" / "dataset_new"),
                    help="folder that contains train/ and test/")
    args = ap.parse_args()
    data_dir = Path(args.data)

    train_dir = find_dir(data_dir, "train")
    test_dir = find_dir(data_dir, "test")
    if train_dir is None:
        raise SystemExit(f"No 'train' folder found in {data_dir}")

    print("Loading training data...")
    X_train, y_train = load_split(train_dir, mirror=True)

    if test_dir is not None:
        print("Loading test data...")
        X_test, y_test = load_split(test_dir)
    else:
        print("No test folder found: using 20% of train as test.")
        X_train, X_test, y_train, y_test = train_test_split(
            X_train, y_train, test_size=0.2, stratify=y_train, random_state=42)

    print(f"\nTraining on {len(y_train)} samples...")
    model = make_pipeline(
        StandardScaler(),
        SVC(kernel="rbf", C=10, gamma="scale", class_weight="balanced"),
    )
    t0 = time.time()
    model.fit(X_train, y_train)
    print(f"Training took {time.time() - t0:.1f} seconds")

    # ---- evaluation on images the model has never seen ----
    pred = model.predict(X_test)
    print(f"\nTest accuracy: {accuracy_score(y_test, pred) * 100:.1f}%\n")
    print(classification_report(y_test, pred, target_names=CLASSES, digits=3))
    cm = confusion_matrix(y_test, pred)
    print("Confusion matrix (rows = real, columns = predicted):")
    print(cm)

    # speed of one prediction (the live app needs this to be fast)
    sample = X_test[:200]
    t0 = time.time()
    for row in sample:
        model.predict(row.reshape(1, -1))
    ms = (time.time() - t0) / len(sample) * 1000
    print(f"\nPrediction speed: about {ms:.2f} ms per eye image")

    # ---- save the model and a picture of the confusion matrix ----
    (ROOT / "models").mkdir(exist_ok=True)
    (ROOT / "docs").mkdir(exist_ok=True)
    joblib.dump(model, ROOT / "models" / "eye_model.joblib")
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay(cm, display_labels=CLASSES).plot(ax=ax, colorbar=False)
    ax.set_title("Eye state classifier: test set")
    fig.tight_layout()
    fig.savefig(ROOT / "docs" / "eye_confusion_matrix.png", dpi=150)
    print("\nSaved: models/eye_model.joblib and docs/eye_confusion_matrix.png")


if __name__ == "__main__":
    main()
