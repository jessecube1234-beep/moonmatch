from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def load_grayscale(path: str | Path) -> np.ndarray:
    """Load an image as an 8-bit grayscale array."""
    image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise FileNotFoundError(f"Could not load image: {path}")
    return image


def normalize_contrast(image: np.ndarray) -> np.ndarray:
    """Improve local contrast while keeping the image in uint8 grayscale."""
    if image.dtype != np.uint8:
        image = cv2.normalize(image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(image)


def denoise(image: np.ndarray, kernel_size: int = 3) -> np.ndarray:
    """Suppress small scanning noise without erasing crater rims too aggressively."""
    kernel_size = max(3, kernel_size | 1)
    return cv2.medianBlur(image, kernel_size)


def preprocess_for_edges(image: np.ndarray) -> np.ndarray:
    """Prepare a Lunar Orbiter frame for edge and crater detection."""
    return denoise(normalize_contrast(image))


def find_edges(image: np.ndarray, low_threshold: int = 50, high_threshold: int = 150) -> np.ndarray:
    """Return Canny edges for a preprocessed grayscale image."""
    return cv2.Canny(image, low_threshold, high_threshold)
