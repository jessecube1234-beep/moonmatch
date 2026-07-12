from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np


@dataclass(frozen=True)
class CraterCandidate:
    x: float
    y: float
    radius: float
    score: float = 1.0
    axis_x: float | None = None
    axis_y: float | None = None
    angle: float = 0.0


def detect_crater_candidates(
    image: np.ndarray,
    min_radius: int = 8,
    max_radius: int = 90,
    accumulator_threshold: int = 18,
    max_candidates: int = 80,
    detector_max_dimension: int = 1200,
    method: Literal["hough", "shadow", "rim", "combined", "auto"] = "auto",
) -> list[CraterCandidate]:
    """Detect crater-like features.

    Oblique Lunar Orbiter frames flatten many craters into ellipses, so the
    default combines a shadow-pit detector with a circular Hough fallback.
    """
    if method == "shadow":
        return detect_shadow_candidates(image, min_radius, max_radius, max_candidates)
    if method == "rim":
        return detect_rim_candidates(image, min_radius, max_radius, max_candidates)
    if method == "hough":
        return detect_hough_candidates(
            image,
            min_radius,
            max_radius,
            accumulator_threshold,
            max_candidates,
            detector_max_dimension,
        )
    if method in {"combined", "auto"}:
        return merge_candidates(
            [
                *detect_rim_candidates(image, max(min_radius, 20), max(max_radius, 180), max_candidates),
                *detect_hough_candidates(
                    image,
                    max(min_radius, 30),
                    max(max_radius, 180),
                    accumulator_threshold,
                    max_candidates,
                    detector_max_dimension,
                ),
            ],
            max_candidates=max_candidates,
        )

    shadow_candidates = detect_shadow_candidates(image, min_radius, max_radius, max_candidates)
    if len(shadow_candidates) >= max(5, max_candidates // 5):
        return shadow_candidates
    return detect_hough_candidates(
        image,
        min_radius,
        max_radius,
        accumulator_threshold,
        max_candidates,
        detector_max_dimension,
    )


def detect_rim_candidates(
    image: np.ndarray,
    min_radius: int = 25,
    max_radius: int = 220,
    max_candidates: int = 60,
    detector_max_dimension: int = 1400,
) -> list[CraterCandidate]:
    """Detect larger crater rims from coherent edge components."""
    height, width = image.shape[:2]
    scale = 1.0
    working = image
    largest_dimension = max(height, width)
    if largest_dimension > detector_max_dimension:
        scale = detector_max_dimension / largest_dimension
        working = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    min_radius_scaled = max(6, int(round(min_radius * scale)))
    max_radius_scaled = max(min_radius_scaled + 1, int(round(max_radius * scale)))

    enhanced = cv2.createCLAHE(clipLimit=1.6, tileGridSize=(12, 12)).apply(working)
    smoothed = cv2.bilateralFilter(enhanced, 7, 35, 35)
    edges = cv2.Canny(smoothed, 35, 110)

    # Join broken rim arcs enough for ellipse fitting without turning texture into blobs.
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel, iterations=1)
    contours, _hierarchy = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)

    candidates: list[CraterCandidate] = []
    for contour in contours:
        if len(contour) < 24:
            continue

        (center_x, center_y), (axis_a, axis_b), angle = cv2.fitEllipse(contour)
        major_axis = max(axis_a, axis_b)
        minor_axis = min(axis_a, axis_b)
        radius = major_axis / 2.0
        if radius < min_radius_scaled or radius > max_radius_scaled:
            continue
        if minor_axis <= 0 or major_axis / minor_axis > 3.8:
            continue

        x, y, w, h = cv2.boundingRect(contour)
        if x <= 3 or y <= 3 or x + w >= working.shape[1] - 3 or y + h >= working.shape[0] - 3:
            continue

        ellipse_area = np.pi * (axis_a / 2.0) * (axis_b / 2.0)
        contour_area = cv2.contourArea(contour)
        area_ratio = contour_area / max(ellipse_area, 1.0)
        if area_ratio < 0.025 or area_ratio > 0.85:
            continue

        mask = np.zeros_like(working, dtype=np.uint8)
        cv2.ellipse(
            mask,
            (int(round(center_x)), int(round(center_y))),
            (max(2, int(round(axis_a / 2.0))), max(2, int(round(axis_b / 2.0)))),
            angle,
            0,
            360,
            255,
            2,
        )
        rim_pixels = smoothed[mask > 0]
        if rim_pixels.size < 20:
            continue
        local_patch = smoothed[max(0, y): min(working.shape[0], y + h), max(0, x): min(working.shape[1], x + w)]
        local_contrast = float(np.std(local_patch)) if local_patch.size else 0.0
        if local_contrast < 12.0:
            continue

        score = float(len(contour) * local_contrast * min(area_ratio, 0.25))
        candidates.append(
            CraterCandidate(
                x=float(center_x / scale),
                y=float(center_y / scale),
                radius=float(radius / scale),
                score=score,
                axis_x=float(axis_a / scale),
                axis_y=float(axis_b / scale),
                angle=float(angle),
            )
        )

    candidates.sort(key=lambda crater: crater.score, reverse=True)
    return candidates[:max_candidates]


def detect_hough_candidates(
    image: np.ndarray,
    min_radius: int,
    max_radius: int,
    accumulator_threshold: int,
    max_candidates: int,
    detector_max_dimension: int,
) -> list[CraterCandidate]:
    """Detect circular crater-like features using a Hough transform."""
    height, width = image.shape[:2]
    largest_dimension = max(height, width)
    scale = 1.0
    working = image
    if largest_dimension > detector_max_dimension:
        scale = detector_max_dimension / largest_dimension
        working = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)

    scaled_min_radius = max(2, int(round(min_radius * scale)))
    scaled_max_radius = max(scaled_min_radius + 1, int(round(max_radius * scale)))
    blurred = cv2.GaussianBlur(working, (9, 9), 2)
    circles = cv2.HoughCircles(
        blurred,
        cv2.HOUGH_GRADIENT,
        dp=1.2,
        minDist=max(scaled_min_radius * 3, 12),
        param1=120,
        param2=max(4, accumulator_threshold),
        minRadius=scaled_min_radius,
        maxRadius=scaled_max_radius,
    )
    if circles is None:
        return []

    detected = np.round(circles[0, :]).astype(float)[:max_candidates]
    candidates = [
        CraterCandidate(
            x=float(x / scale),
            y=float(y / scale),
            radius=float(radius / scale),
            score=float((radius / scale) ** 2 * 0.5),
        )
        for x, y, radius in detected
    ]
    return sorted(candidates, key=lambda crater: crater.radius, reverse=True)


def detect_shadow_candidates(
    image: np.ndarray,
    min_radius: int = 5,
    max_radius: int = 80,
    max_candidates: int = 120,
) -> list[CraterCandidate]:
    """Detect crater candidates from dark shadow interiors and bright rims."""
    blurred = cv2.GaussianBlur(image, (5, 5), 0)
    kernel_size = max(9, int(max_radius * 1.5) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    local_background = cv2.morphologyEx(blurred, cv2.MORPH_CLOSE, kernel)
    dark_response = cv2.subtract(local_background, blurred)
    dark_response = cv2.normalize(dark_response, None, 0, 255, cv2.NORM_MINMAX)

    threshold_value = max(18, int(np.percentile(dark_response, 96)))
    _, mask = cv2.threshold(dark_response.astype(np.uint8), threshold_value, 255, cv2.THRESH_BINARY)
    cleanup_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cleanup_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cleanup_kernel)

    contours, _hierarchy = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    min_area = np.pi * min_radius * min_radius * 0.25
    max_area = np.pi * max_radius * max_radius * 1.6
    candidates: list[CraterCandidate] = []
    height, width = image.shape[:2]

    for contour in contours:
        area = cv2.contourArea(contour)
        if area < min_area or area > max_area:
            continue
        x, y, w, h = cv2.boundingRect(contour)
        if x <= 2 or y <= 2 or x + w >= width - 2 or y + h >= height - 2:
            continue

        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            continue
        circularity = 4.0 * np.pi * area / (perimeter * perimeter)
        aspect_ratio = max(w, h) / max(1, min(w, h))
        if circularity < 0.08 or aspect_ratio > 4.5:
            continue

        (center_x, center_y), radius = cv2.minEnclosingCircle(contour)
        if radius < min_radius or radius > max_radius:
            continue
        score = float(area * max(circularity, 0.1))
        axis_x = None
        axis_y = None
        angle = 0.0
        if len(contour) >= 5:
            (ellipse_x, ellipse_y), (ellipse_w, ellipse_h), angle = cv2.fitEllipse(contour)
            center_x = float(ellipse_x)
            center_y = float(ellipse_y)
            axis_x = max(float(ellipse_w) * 0.75, radius)
            axis_y = max(float(ellipse_h) * 0.75, radius)
            radius = max(axis_x, axis_y) / 2.0

        candidates.append(CraterCandidate(center_x, center_y, radius, score, axis_x, axis_y, angle))

    candidates.sort(key=lambda crater: crater.score, reverse=True)
    return candidates[:max_candidates]


def merge_candidates(
    candidates: list[CraterCandidate],
    max_candidates: int,
    overlap_distance_factor: float = 0.75,
) -> list[CraterCandidate]:
    """Merge near-duplicate detections while keeping stronger candidates."""
    merged: list[CraterCandidate] = []
    for candidate in sorted(candidates, key=lambda crater: crater.score, reverse=True):
        duplicate = False
        for existing in merged:
            distance = float(np.hypot(candidate.x - existing.x, candidate.y - existing.y))
            if distance < min(candidate.radius, existing.radius) * overlap_distance_factor:
                duplicate = True
                break
        if not duplicate:
            merged.append(candidate)
        if len(merged) >= max_candidates:
            break
    return merged
