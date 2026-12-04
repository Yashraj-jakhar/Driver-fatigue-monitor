"""
Eye image -> feature vector (HOG).

This file is shared: train_eye_model.py uses it for training, and later the
backend will use the SAME function on eye crops from the live camera, so the
model always sees features made in exactly the same way.
"""
import cv2
import numpy as np
from skimage.feature import hog

EYE_SIZE = 32  # every eye image is shrunk to 32 x 32 pixels


def eye_features(img):
    """img: a BGR (colour) or grey eye image of any size. Returns a 1-D feature vector."""
    if img.ndim == 3:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    else:
        gray = img
    gray = cv2.resize(gray, (EYE_SIZE, EYE_SIZE), interpolation=cv2.INTER_AREA)
    gray = cv2.equalizeHist(gray)  # evens out bright/dark lighting
    # HOG = Histogram of Oriented Gradients: describes the edges/shapes in the image.
    # An open eye has a round iris and a curved lid; a closed eye is mostly one flat line.
    return hog(gray, orientations=9, pixels_per_cell=(8, 8),
               cells_per_block=(2, 2), block_norm="L2-Hys", feature_vector=True)
