from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .geometry import AffineRegistration, GeoPoint, ImagePoint


@dataclass(frozen=True)
class ReferenceBounds:
    lon_min: float
    lon_max: float
    lat_min: float
    lat_max: float

    @classmethod
    def parse(cls, value: str) -> "ReferenceBounds":
        parts = [float(part.strip()) for part in value.split(",")]
        if len(parts) != 4:
            raise ValueError("Reference bounds must be lon_min,lon_max,lat_min,lat_max")
        return cls(lon_min=parts[0], lon_max=parts[1], lat_min=parts[2], lat_max=parts[3])

    def pixel_to_geo(self, point: ImagePoint, image_shape: tuple[int, ...]) -> GeoPoint:
        height, width = image_shape[:2]
        lon = self.lon_min + (point.x / max(width - 1, 1)) * (self.lon_max - self.lon_min)
        lat = self.lat_max - (point.y / max(height - 1, 1)) * (self.lat_max - self.lat_min)
        return GeoPoint(latitude=float(lat), longitude=float(lon))


@dataclass
class ReferenceViewTransform:
    rotation_quarters: int = 0
    rotation_degrees: float = 0.0
    flip_horizontal: bool = False
    flip_vertical: bool = False
    inverted: bool = False

    def apply(self, image: np.ndarray) -> np.ndarray:
        transformed = image
        if self.flip_horizontal:
            transformed = np.fliplr(transformed)
        if self.flip_vertical:
            transformed = np.flipud(transformed)
        if self.rotation_quarters:
            transformed = np.rot90(transformed, -self.rotation_quarters)
        if self.rotation_degrees:
            transformed = rotate_image_bound(transformed, self.rotation_degrees)
        if self.inverted:
            transformed = 255 - transformed
        return transformed

    def display_to_source(self, point: ImagePoint, source_shape: tuple[int, ...]) -> ImagePoint:
        display_shape = transformed_shape(source_shape, self)
        height, width = source_shape[:2]
        x = point.x
        y = point.y

        if self.rotation_degrees:
            x, y = inverse_rotate_bound_point(
                ImagePoint(x, y),
                input_shape=quarter_rotated_shape(source_shape, self.rotation_quarters),
                angle_degrees=self.rotation_degrees,
                output_shape=display_shape,
            )

        if self.rotation_quarters == 1:
            x, y = y, height - 1 - x
        elif self.rotation_quarters == 2:
            x, y = width - 1 - x, height - 1 - y
        elif self.rotation_quarters == 3:
            x, y = width - 1 - y, x

        if self.flip_vertical:
            y = height - 1 - y
        if self.flip_horizontal:
            x = width - 1 - x
        return ImagePoint(float(x), float(y))

    def label(self) -> str:
        total_rotation = self.rotation_quarters * 90 + self.rotation_degrees
        parts = [f"rot={total_rotation:.1f}deg"]
        if self.flip_horizontal:
            parts.append("flipH")
        if self.flip_vertical:
            parts.append("flipV")
        if self.inverted:
            parts.append("invert")
        return ", ".join(parts)


def show_control_point_registration(
    old_image: np.ndarray,
    reference_image: np.ndarray,
    reference_bounds: ReferenceBounds,
    output_path: str | Path,
) -> None:
    """Collect matching crater/control points and save an affine registration."""
    output_path = Path(output_path)
    old_points: list[ImagePoint] = []
    reference_points: list[ImagePoint] = []
    pending_old_point: ImagePoint | None = None
    reference_transform = ReferenceViewTransform()

    fig, (old_ax, ref_ax) = plt.subplots(1, 2, figsize=(14, 7))
    transformed_reference = reference_transform.apply(reference_image)
    _show_image(old_ax, old_image)
    _show_image(ref_ax, transformed_reference)
    old_ax.set_title("Lunar Orbiter: click landmark first")
    ref_ax.set_title("Reference map: click same landmark second")

    def redraw() -> None:
        old_ax.clear()
        ref_ax.clear()
        transformed_reference = reference_transform.apply(reference_image)
        _show_image(old_ax, old_image)
        _show_image(ref_ax, transformed_reference)
        old_ax.set_title(f"Lunar Orbiter points: {len(old_points)}")
        ref_ax.set_title(f"Reference map ({reference_transform.label()})")

        for index, point in enumerate(old_points, start=1):
            _draw_point(old_ax, point, index, "tab:blue")
        if pending_old_point is not None:
            _draw_point(old_ax, pending_old_point, len(old_points) + 1, "tab:orange")
        for index, point in enumerate(reference_points, start=1):
            _draw_point(ref_ax, source_to_display(point, reference_image.shape, reference_transform), index, "tab:green")
        fig.canvas.draw_idle()

    def on_click(event) -> None:
        nonlocal pending_old_point
        if event.xdata is None or event.ydata is None:
            return
        point = ImagePoint(float(event.xdata), float(event.ydata))
        if event.inaxes == old_ax:
            pending_old_point = point
            print(f"Old point pending: x={point.x:.2f}, y={point.y:.2f}")
        elif event.inaxes == ref_ax and pending_old_point is not None:
            source_reference_point = reference_transform.display_to_source(point, reference_image.shape)
            old_points.append(pending_old_point)
            reference_points.append(source_reference_point)
            geo = reference_bounds.pixel_to_geo(source_reference_point, reference_image.shape)
            print(
                f"Pair {len(old_points)}: old=({pending_old_point.x:.2f}, {pending_old_point.y:.2f}) "
                f"ref=({source_reference_point.x:.2f}, {source_reference_point.y:.2f}) "
                f"lat={geo.latitude:.6f}, lon={geo.longitude:.6f}"
            )
            pending_old_point = None
        redraw()

    def on_key(event) -> None:
        nonlocal pending_old_point, reference_transform
        if event.key == "u":
            if pending_old_point is not None:
                pending_old_point = None
            elif old_points:
                old_points.pop()
                reference_points.pop()
            redraw()
        elif event.key == "s":
            save_registration(old_points, reference_points, reference_bounds, reference_image.shape, output_path)
        elif event.key == "p":
            preview_pixel_alignment(old_points, reference_points, old_image, reference_image)
        elif event.key == "q":
            plt.close(fig)
        elif event.key == "r":
            reference_transform.rotation_quarters = (reference_transform.rotation_quarters + 1) % 4
            redraw()
        elif event.key == "right":
            reference_transform.rotation_degrees += 1.0
            redraw()
        elif event.key == "left":
            reference_transform.rotation_degrees -= 1.0
            redraw()
        elif event.key == "shift+right":
            reference_transform.rotation_degrees += 5.0
            redraw()
        elif event.key == "shift+left":
            reference_transform.rotation_degrees -= 5.0
            redraw()
        elif event.key == "0":
            reference_transform.rotation_degrees = 0.0
            redraw()
        elif event.key == "h":
            reference_transform.flip_horizontal = not reference_transform.flip_horizontal
            redraw()
        elif event.key == "v":
            reference_transform.flip_vertical = not reference_transform.flip_vertical
            redraw()
        elif event.key == "i":
            reference_transform.inverted = not reference_transform.inverted
            redraw()

    fig.canvas.mpl_connect("button_press_event", on_click)
    fig.canvas.mpl_connect("key_press_event", on_key)
    redraw()
    print("Click each landmark in the old image, then the same landmark in the reference image.")
    print("Keys: r=rotate 90deg, left/right=fine rotate 1deg, shift+left/right=5deg, 0=reset fine rotation.")
    print("Other keys: h=flip horizontal, v=flip vertical, i=invert, p=preview fit, s=save, u=undo, q=quit.")
    print("Save requires at least 3 pairs. Use the reference orientation keys before clicking pairs.")
    plt.show()


def save_registration(
    old_points: list[ImagePoint],
    reference_points: list[ImagePoint],
    reference_bounds: ReferenceBounds,
    reference_shape: tuple[int, ...],
    output_path: Path,
) -> None:
    if len(old_points) < 3:
        print("Need at least 3 matched point pairs before saving.")
        return

    geo_points = [
        reference_bounds.pixel_to_geo(point, reference_shape)
        for point in reference_points
    ]
    registration = AffineRegistration.from_control_points(old_points, geo_points)
    print_fit_quality(old_points, reference_points)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    registration.save(output_path)
    print(f"Saved registration: {output_path}")


def preview_pixel_alignment(
    old_points: list[ImagePoint],
    reference_points: list[ImagePoint],
    old_image: np.ndarray,
    reference_image: np.ndarray,
) -> None:
    """Show a visual old-image-to-reference fit preview from current point pairs."""
    matrix = estimate_old_to_reference_pixels(old_points, reference_points)
    if matrix is None:
        print("Need at least 3 matched point pairs before previewing alignment.")
        return

    print_fit_quality(old_points, reference_points)
    warped_old = cv2.warpAffine(
        old_image,
        matrix,
        (reference_image.shape[1], reference_image.shape[0]),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    old_preview = cv2.normalize(warped_old, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    reference_preview = cv2.normalize(reference_image, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    blend = cv2.addWeighted(reference_preview, 0.62, old_preview, 0.38, 0)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(blend, cmap="gray")
    ax.set_title("Alignment preview: reference + warped Lunar Orbiter")
    ax.set_axis_off()

    for index, point in enumerate(reference_points, start=1):
        _draw_point(ax, point, index, "tab:green")

    projected = project_points(old_points, matrix)
    for index, point in enumerate(projected, start=1):
        _draw_point(ax, point, index, "tab:blue")

    plt.show()


def estimate_old_to_reference_pixels(
    old_points: list[ImagePoint],
    reference_points: list[ImagePoint],
) -> np.ndarray | None:
    if len(old_points) < 3 or len(reference_points) < 3:
        return None
    src = np.array([[point.x, point.y] for point in old_points], dtype=np.float32)
    dst = np.array([[point.x, point.y] for point in reference_points], dtype=np.float32)
    matrix, _inliers = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
    return matrix


def print_fit_quality(old_points: list[ImagePoint], reference_points: list[ImagePoint]) -> None:
    matrix = estimate_old_to_reference_pixels(old_points, reference_points)
    if matrix is None:
        print("Fit quality: need at least 3 point pairs.")
        return

    projected = project_points(old_points, matrix)
    residuals = [
        float(np.hypot(projected_point.x - reference_point.x, projected_point.y - reference_point.y))
        for projected_point, reference_point in zip(projected, reference_points)
    ]
    rms = float(np.sqrt(np.mean(np.square(residuals)))) if residuals else 0.0
    worst = max(residuals) if residuals else 0.0
    print(f"Fit quality: RMS residual={rms:.2f}px, worst residual={worst:.2f}px, pairs={len(residuals)}")
    if len(residuals) <= 3:
        print("With exactly 3 pairs the fit can look perfect even if the craters are wrong. Use 5-8 pairs.")


def project_points(points: list[ImagePoint], matrix: np.ndarray) -> list[ImagePoint]:
    projected: list[ImagePoint] = []
    for point in points:
        x, y = matrix @ np.array([point.x, point.y, 1.0], dtype=float)
        projected.append(ImagePoint(float(x), float(y)))
    return projected


def _show_image(ax, image: np.ndarray) -> None:
    if image.ndim == 3:
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(image, cmap="gray")
    ax.set_axis_off()


def _draw_point(ax, point: ImagePoint, index: int, color: str) -> None:
    ax.plot(point.x, point.y, marker="o", color=color, markersize=6)
    ax.text(point.x + 5, point.y + 5, str(index), color=color, fontsize=10, weight="bold")


def source_to_display(
    point: ImagePoint,
    source_shape: tuple[int, ...],
    transform: ReferenceViewTransform,
) -> ImagePoint:
    height, width = source_shape[:2]
    x = point.x
    y = point.y

    if transform.flip_horizontal:
        x = width - 1 - x
    if transform.flip_vertical:
        y = height - 1 - y

    if transform.rotation_quarters == 1:
        x, y = height - 1 - y, x
    elif transform.rotation_quarters == 2:
        x, y = width - 1 - x, height - 1 - y
    elif transform.rotation_quarters == 3:
        x, y = y, width - 1 - x

    if transform.rotation_degrees:
        x, y = rotate_bound_point(
            ImagePoint(x, y),
            input_shape=quarter_rotated_shape(source_shape, transform.rotation_quarters),
            angle_degrees=transform.rotation_degrees,
        )

    return ImagePoint(float(x), float(y))


def quarter_rotated_shape(source_shape: tuple[int, ...], rotation_quarters: int) -> tuple[int, int]:
    height, width = source_shape[:2]
    if rotation_quarters % 2:
        return width, height
    return height, width


def transformed_shape(source_shape: tuple[int, ...], transform: ReferenceViewTransform) -> tuple[int, int]:
    base_shape = quarter_rotated_shape(source_shape, transform.rotation_quarters)
    if not transform.rotation_degrees:
        return base_shape
    height, width = base_shape
    radians = np.deg2rad(transform.rotation_degrees)
    sin_value = abs(np.sin(radians))
    cos_value = abs(np.cos(radians))
    new_width = int((height * sin_value) + (width * cos_value))
    new_height = int((height * cos_value) + (width * sin_value))
    return new_height, new_width


def rotate_image_bound(image: np.ndarray, angle_degrees: float) -> np.ndarray:
    height, width = image.shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, -angle_degrees, 1.0)
    cos_value = abs(matrix[0, 0])
    sin_value = abs(matrix[0, 1])
    new_width = int((height * sin_value) + (width * cos_value))
    new_height = int((height * cos_value) + (width * sin_value))
    matrix[0, 2] += (new_width / 2.0) - center[0]
    matrix[1, 2] += (new_height / 2.0) - center[1]
    return cv2.warpAffine(image, matrix, (new_width, new_height), borderValue=0)


def rotate_bound_point(
    point: ImagePoint,
    input_shape: tuple[int, int],
    angle_degrees: float,
) -> tuple[float, float]:
    height, width = input_shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, -angle_degrees, 1.0)
    cos_value = abs(matrix[0, 0])
    sin_value = abs(matrix[0, 1])
    new_width = int((height * sin_value) + (width * cos_value))
    new_height = int((height * cos_value) + (width * sin_value))
    matrix[0, 2] += (new_width / 2.0) - center[0]
    matrix[1, 2] += (new_height / 2.0) - center[1]
    x, y = matrix @ np.array([point.x, point.y, 1.0], dtype=float)
    return float(x), float(y)


def inverse_rotate_bound_point(
    point: ImagePoint,
    input_shape: tuple[int, int],
    angle_degrees: float,
    output_shape: tuple[int, int],
) -> tuple[float, float]:
    height, width = input_shape[:2]
    center = (width / 2.0, height / 2.0)
    matrix = cv2.getRotationMatrix2D(center, -angle_degrees, 1.0)
    new_height, new_width = output_shape[:2]
    matrix[0, 2] += (new_width / 2.0) - center[0]
    matrix[1, 2] += (new_height / 2.0) - center[1]
    inverse = cv2.invertAffineTransform(matrix)
    x, y = inverse @ np.array([point.x, point.y, 1.0], dtype=float)
    return float(x), float(y)
