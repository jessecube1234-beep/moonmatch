from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class MatchResult:
    homography: np.ndarray
    matches: int


def match_images(reference_image: np.ndarray, moving_image: np.ndarray) -> MatchResult | None:
    """Estimate a visual homography between two lunar images using ORB features."""
    orb = cv2.ORB_create(nfeatures=5000)
    ref_keypoints, ref_descriptors = orb.detectAndCompute(reference_image, None)
    mov_keypoints, mov_descriptors = orb.detectAndCompute(moving_image, None)
    if ref_descriptors is None or mov_descriptors is None:
        return None

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = sorted(matcher.match(ref_descriptors, mov_descriptors), key=lambda item: item.distance)
    if len(matches) < 8:
        return None

    src = np.float32([ref_keypoints[item.queryIdx].pt for item in matches]).reshape(-1, 1, 2)
    dst = np.float32([mov_keypoints[item.trainIdx].pt for item in matches]).reshape(-1, 1, 2)
    homography, mask = cv2.findHomography(src, dst, cv2.RANSAC, 5.0)
    if homography is None or mask is None:
        return None
    return MatchResult(homography=homography, matches=int(mask.sum()))
