from __future__ import annotations

import cv2
import numpy as np

from .crater_detection import CraterCandidate


def draw_craters(image: np.ndarray, craters: list[CraterCandidate], alpha: float = 0.65) -> np.ndarray:
    """Return a BGR preview with crater candidates overlaid."""
    preview = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    overlay = preview.copy()
    for crater in craters:
        center = (int(round(crater.x)), int(round(crater.y)))
        radius = int(round(crater.radius))
        if crater.axis_x is not None and crater.axis_y is not None:
            axes = (
                max(2, int(round(crater.axis_x / 2.0))),
                max(2, int(round(crater.axis_y / 2.0))),
            )
            cv2.ellipse(overlay, center, axes, crater.angle, 0, 360, (255, 160, 0), 2)
        else:
            cv2.circle(overlay, center, radius, (255, 160, 0), 2)
        cv2.circle(overlay, center, 2, (255, 80, 0), -1)
    return cv2.addWeighted(overlay, alpha, preview, 1.0 - alpha, 0)


def side_by_side(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Create a same-height side-by-side preview for visual registration checks."""
    if left.ndim == 2:
        left = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
    if right.ndim == 2:
        right = cv2.cvtColor(right, cv2.COLOR_GRAY2BGR)

    height = min(left.shape[0], right.shape[0])
    left_width = int(left.shape[1] * height / left.shape[0])
    right_width = int(right.shape[1] * height / right.shape[0])
    left_resized = cv2.resize(left, (left_width, height))
    right_resized = cv2.resize(right, (right_width, height))
    return np.hstack([left_resized, right_resized])
