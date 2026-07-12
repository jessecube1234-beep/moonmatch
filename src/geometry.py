from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import yaml


@dataclass(frozen=True)
class GeoPoint:
    latitude: float
    longitude: float
    elevation_m: float | None = None


@dataclass(frozen=True)
class ImagePoint:
    x: float
    y: float


class AffineRegistration:
    """Affine mapping from historical image pixels to lunar lon/lat degrees."""

    def __init__(self, matrix: np.ndarray):
        matrix = np.asarray(matrix, dtype=float)
        if matrix.shape != (2, 3):
            raise ValueError("Affine registration matrix must have shape 2x3")
        self.matrix = matrix

    @classmethod
    def from_control_points(
        cls,
        image_points: list[ImagePoint],
        geo_points: list[GeoPoint],
    ) -> "AffineRegistration":
        if len(image_points) != len(geo_points):
            raise ValueError("Image and geo control point counts must match")
        if len(image_points) < 3:
            raise ValueError("At least three control points are required")

        src = np.array([[point.x, point.y] for point in image_points], dtype=np.float32)
        dst = np.array([[point.longitude, point.latitude] for point in geo_points], dtype=np.float32)
        matrix, _inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
        if matrix is None:
            raise ValueError("Could not estimate affine registration from control points")
        return cls(matrix)

    @classmethod
    def load(cls, path: str | Path) -> "AffineRegistration":
        with Path(path).open("r", encoding="utf-8") as file:
            payload = yaml.safe_load(file)
        return cls(np.array(payload["matrix"], dtype=float))

    def save(self, path: str | Path) -> None:
        payload = {"type": "affine_pixel_to_lonlat", "matrix": self.matrix.tolist()}
        with Path(path).open("w", encoding="utf-8") as file:
            yaml.safe_dump(payload, file, sort_keys=False)

    def pixel_to_geo(self, point: ImagePoint) -> GeoPoint:
        lon, lat = self.matrix @ np.array([point.x, point.y, 1.0], dtype=float)
        return GeoPoint(latitude=float(lat), longitude=float(lon))
