from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import GeoPoint, ImagePoint


@dataclass(frozen=True)
class FrameMetadata:
    frame_id: str
    name: str
    principal_latitude: float
    principal_longitude: float
    nadir_latitude: float
    nadir_longitude: float
    altitude_km: float
    sun_azimuth_deg: float
    incidence_angle_deg: float
    emission_angle_deg: float
    phase_angle_deg: float
    approximate_lon_span_deg: float
    approximate_lat_span_deg: float


FRAME_PRESETS: dict[str, FrameMetadata] = {
    "3084": FrameMetadata(
        frame_id="3084",
        name="Lunar Orbiter III frame 84 MR",
        principal_latitude=0.80,
        principal_longitude=-1.04,
        nadir_latitude=1.61,
        nadir_longitude=2.92,
        altitude_km=46.75,
        sun_azimuth_deg=91.64,
        incidence_angle_deg=80.17,
        emission_angle_deg=71.44,
        phase_angle_deg=15.55,
        approximate_lon_span_deg=12.0,
        approximate_lat_span_deg=8.0,
    )
}


class MetadataRegistration:
    """Approximate lon/lat estimator from Lunar Orbiter frame metadata."""

    def __init__(self, metadata: FrameMetadata, image_shape: tuple[int, ...]):
        self.metadata = metadata
        self.image_shape = image_shape
        height, width = image_shape[:2]
        self.center_x = (width - 1) / 2.0
        self.center_y = (height - 1) / 2.0
        self.lon_deg_per_px = metadata.approximate_lon_span_deg / max(width - 1, 1)
        self.lat_deg_per_px = -metadata.approximate_lat_span_deg / max(height - 1, 1)

    def pixel_to_geo(self, point: ImagePoint) -> GeoPoint:
        longitude = self.metadata.principal_longitude + (point.x - self.center_x) * self.lon_deg_per_px
        latitude = self.metadata.principal_latitude + (point.y - self.center_y) * self.lat_deg_per_px
        return GeoPoint(latitude=float(latitude), longitude=float(longitude))

    def uncertainty_degrees(self, point: ImagePoint) -> float:
        distance_px = float(np.hypot(point.x - self.center_x, point.y - self.center_y))
        height, width = self.image_shape[:2]
        normalized = distance_px / max(min(width, height) / 2.0, 1.0)
        return 0.6 + normalized * 1.4

    def describe(self) -> str:
        return (
            f"{self.metadata.name}: principal point "
            f"{self.metadata.principal_latitude:.2f} deg lat, "
            f"{self.metadata.principal_longitude:.2f} deg lon; "
            f"nadir {self.metadata.nadir_latitude:.2f} deg lat, "
            f"{self.metadata.nadir_longitude:.2f} deg lon; "
            f"altitude {self.metadata.altitude_km:.2f} km"
        )


def load_frame_registration(frame_id: str, image_shape: tuple[int, ...]) -> MetadataRegistration:
    try:
        metadata = FRAME_PRESETS[frame_id]
    except KeyError as error:
        known = ", ".join(sorted(FRAME_PRESETS))
        raise ValueError(f"Unknown frame preset '{frame_id}'. Known presets: {known}") from error
    return MetadataRegistration(metadata, image_shape)
