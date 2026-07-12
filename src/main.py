from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from .control_points import ReferenceBounds, show_control_point_registration
from .crater_detection import detect_crater_candidates
from .frame_metadata import load_frame_registration
from .preprocess import load_grayscale, preprocess_for_edges
from .renderer import draw_craters
from .ui import load_registration, show_click_to_coordinate


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="moonmatch",
        description="Interactive georeferencing tools for historical Lunar Orbiter images.",
    )
    parser.add_argument("image", type=Path, help="Path to a Lunar Orbiter image.")
    parser.add_argument(
        "--registration",
        type=Path,
        help="YAML affine registration mapping image pixels to lunar lon/lat.",
    )
    parser.add_argument(
        "--frame",
        choices=["3084"],
        help="Use a built-in rough metadata locator for a known Lunar Orbiter frame.",
    )
    parser.add_argument(
        "--reference-image",
        type=Path,
        help="Modern/reference lunar map image used to create a registration.",
    )
    parser.add_argument(
        "--reference-bounds",
        help="Reference bounds as lon_min,lon_max,lat_min,lat_max.",
    )
    parser.add_argument(
        "--create-registration",
        type=Path,
        help="Interactively create and save a registration YAML from matched control points.",
    )
    parser.add_argument(
        "--detect-craters",
        action="store_true",
        help="Overlay first-pass crater candidates before opening the click UI.",
    )
    parser.add_argument(
        "--raw-view",
        action="store_true",
        help="Show the original grayscale image instead of the contrast-enhanced view.",
    )
    parser.add_argument(
        "--crater-min-radius",
        type=int,
        default=8,
        help="Minimum crater candidate radius in pixels.",
    )
    parser.add_argument(
        "--crater-max-radius",
        type=int,
        default=90,
        help="Maximum crater candidate radius in pixels.",
    )
    parser.add_argument(
        "--crater-threshold",
        type=int,
        default=18,
        help="Higher values produce fewer, stricter crater candidates.",
    )
    parser.add_argument(
        "--crater-detector",
        choices=["auto", "combined", "rim", "shadow", "hough"],
        default="auto",
        help="Crater candidate detector to use.",
    )
    parser.add_argument(
        "--max-craters",
        type=int,
        default=80,
        help="Maximum crater candidates to draw.",
    )
    parser.add_argument(
        "--save-preview",
        type=Path,
        help="Write the crater overlay preview to this path.",
    )
    parser.add_argument(
        "--no-ui",
        action="store_true",
        help="Process the image and exit without opening the click viewer.",
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()

    raw = load_grayscale(args.image)
    processed = preprocess_for_edges(raw)
    display_image = raw if args.raw_view else processed

    if args.create_registration:
        if args.reference_image is None or args.reference_bounds is None:
            raise SystemExit("--create-registration requires --reference-image and --reference-bounds")
        reference = load_grayscale(args.reference_image)
        show_control_point_registration(
            old_image=display_image,
            reference_image=reference,
            reference_bounds=ReferenceBounds.parse(args.reference_bounds),
            output_path=args.create_registration,
        )
        return

    if args.detect_craters:
        craters = detect_crater_candidates(
            processed,
            min_radius=args.crater_min_radius,
            max_radius=args.crater_max_radius,
            accumulator_threshold=args.crater_threshold,
            max_candidates=args.max_craters,
            method=args.crater_detector,
        )
        display_image = draw_craters(display_image, craters)
        print(f"Detected {len(craters)} crater candidates")
        if args.save_preview:
            args.save_preview.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(args.save_preview), display_image)
            print(f"Saved preview: {args.save_preview}")

    registration = load_registration(args.registration)
    if registration is None and args.frame:
        registration = load_frame_registration(args.frame, display_image.shape)
        print(registration.describe())
        print("Metadata locator is approximate. Refine with crater control points for better coordinates.")
    if not args.no_ui:
        show_click_to_coordinate(display_image, registration=registration)


if __name__ == "__main__":
    main()
