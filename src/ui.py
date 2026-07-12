from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from .geometry import AffineRegistration, ImagePoint


def show_click_to_coordinate(
    image: np.ndarray,
    registration: AffineRegistration | object | None = None,
    title: str = "Click lunar feature",
) -> None:
    """Open an interactive viewer and print clicked pixel or geo coordinates."""
    fig, ax = plt.subplots()
    if image.ndim == 3:
        ax.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    else:
        ax.imshow(image, cmap="gray")
    ax.set_title(title)
    ax.set_axis_off()

    def on_click(event) -> None:
        if event.inaxes != ax or event.xdata is None or event.ydata is None:
            return
        point = ImagePoint(x=float(event.xdata), y=float(event.ydata))
        if registration is None:
            print(f"Pixel: x={point.x:.2f}, y={point.y:.2f}")
        else:
            geo = registration.pixel_to_geo(point)
            uncertainty = ""
            if hasattr(registration, "uncertainty_degrees"):
                uncertainty_value = registration.uncertainty_degrees(point)
                uncertainty = f" | Approx uncertainty: +/-{uncertainty_value:.2f} deg"
            print(
                f"Pixel: x={point.x:.2f}, y={point.y:.2f} | "
                f"Latitude: {geo.latitude:.6f}, Longitude: {geo.longitude:.6f}"
                f"{uncertainty}"
            )
        ax.plot(point.x, point.y, marker="o", color="red", markersize=5)
        fig.canvas.draw_idle()

    fig.canvas.mpl_connect("button_press_event", on_click)
    plt.show()


def load_registration(path: str | Path | None) -> AffineRegistration | None:
    if path is None:
        return None
    return AffineRegistration.load(path)
